# Issue #165 Dynamic Tiling Design

**Date:** 2026-09-14  
**Base:** `vllm_qwen3-6-27B_dev` at `15f5f92`  
**Status:** approved

## Goal

Replace the core-owned fixed `128 x 128` / `16 x 16 x 8 x 8` tiling ABI with two explicit layers:

- the SOP maps a runtime batch shape to worker jobs inside model-specific compile-time capacities;
- each WorkerOP maps its job rectangle to the CTA's compile-time thread, register, and shared-memory capacities.

The old directive/strategy path is removed rather than retained behind flags. WorkerOPs may keep multiple private static kernels and select one from the job rectangle.

## Confirmed decisions

1. For `L = kListGroupCap`, every row-tiled stage uses:

   ```text
   tile_rows  = ceil(rows / L)
   lists_used = ceil(rows / tile_rows)
   ```

   The discontinuity at `rows = L + 1` is accepted. For Qwen3.6-27B, `L = 80`.
2. Qwen3.6-27B has one model-wide `kColsPerTile = 256`. Per-op overrides are not part of this change.
3. `StageDirective::shape` is authoritative for SOP tiling. `KernelDescriptor` declares the shape it supports, and program loading rejects a mismatch.
4. `StageDependency::CrossStripe` is removed. In-tree callers and tests are migrated to the weakest correct value among `TileLocal`, `RowStripe`, and `FullBarrier`.
5. `RowReduce` always uses the full stage width. This change does not introduce cross-CTA reductions.
6. RMSNorm remains `RowReduce + RowStripe`: one list and one full-width job per D1 row tile. At small batches this is one row per CTA.
7. `config.cuh` directly includes the Qwen3.6-27B model configuration. Running another model is allowed when its realized dimensions fit those capacities; there is no runtime model-identity check.
8. The 10,240-row configuration initially keeps the existing terminal, scoreboard, work-slab, and reception-ring counts. GPU-node validation records the actual allocation and only changes counts if allocation fails.
9. The model configuration owns a compile-time worker shared-memory reservation. Every WorkerOP descriptor declares its need and registration/program validation rejects a need above the reservation.
10. Template IDs and graph offsets become 32-bit. `FrontierPop` scans every summary word.
11. Core legacy tiling code and feature flags are deleted. Body-private thin/tall static kernels remain valid.
12. Correctness means byte-identical candidate/dev output at 4, 32, 64, and 1,024 rows, with `rel_rms = 0`. The 4,096- and 10,240-row runs compare to the existing HF/reference path using the repository's established tolerance because the dev carrier cannot hold them.
13. The implementation covers Phases 1 through 3 without a phase-boundary approval pause. Each coherent step is committed and pushed. GPU work uses `gpu run`, one GPU job at a time, from an isolated worktree under `/data/ljy/worktrees/`.

## Model configuration

Create `include/models/qwen36_27b_config.cuh` and include it from `include/config.cuh`. The model header owns the capacity choices that size persistent storage or the launch:

```cpp
namespace tapid::model_config {
inline constexpr uint32_t kWorkersPerDevice = 80u;
inline constexpr uint32_t kThreadsPerWorker = 256u;
inline constexpr uint32_t kMaxTokens = 10240u;
inline constexpr uint32_t kListGroupCap = kWorkersPerDevice;
inline constexpr uint32_t kColsPerTile = 256u;
inline constexpr uint32_t kMaxStagesPerNode = 7u;
inline constexpr uint32_t kMaxJobsPerList =
    kListGroupCap * ((TOKEN_COL_CAP + kColsPerTile - 1u) / kColsPerTile);
inline constexpr uint32_t kMaxListsPerNode =
    kMaxStagesPerNode * kListGroupCap;
inline constexpr uint32_t kWorkerSmemBytes = 40960u;
}
```

Definitions that depend on `TOKEN_COL_CAP` are placed after that capacity is declared, or receive the width as a constexpr helper, so the include graph stays acyclic. Existing public names that describe non-tiling capacities may temporarily alias the model constants while callers are migrated. The removed geometry names do not receive compatibility aliases.

## SOP and WorkerOP contracts

Replace `DirectiveType` with:

```cpp
enum class StageShape : uint8_t {
    Uniform,
    RowReduce,
    Sequence,
};
```

`StageDirective` contains `func`, `shape`, `dep`, dtype, and parameters. The Python protocol uses the former directive byte for the shape value, preserving the 20-byte packed size while intentionally changing its meaning.

`KernelDescriptor` gains the exact supported `StageShape` and `smem_bytes`. Load-time validation requires:

- the descriptor exists;
- the stage shape equals the descriptor shape;
- the descriptor shared-memory need does not exceed `kWorkerSmemBytes`;
- every realized width and row count fits the configured carrier.

`TileCtx` retains the rectangle, strides, operands, dtypes, parameters, and thread layout. It does not contain core micro-tile dimensions, BK, or a kernel regime. The WorkerOP chooses private implementations from `row_end - row_beg` and `col_end - col_beg`.

## Runtime tiling

For `rows > 0`:

```text
uniform/row-reduce tile_rows = ceil(rows / kListGroupCap)
uniform/row-reduce rows_used = ceil(rows / tile_rows)
uniform tile_cols            = min(kColsPerTile, stage_width)
uniform jobs_per_row_tile    = ceil(stage_width / tile_cols)
row-reduce tile_cols         = stage_width
row-reduce jobs_per_row_tile = 1
sequence tile_rows           = rows
sequence tile_cols           = min(kColsPerTile, stage_width)
sequence jobs                = ceil(stage_width / tile_cols)
```

A zero-row batch is valid and completes without jobs.

The producer stage's `dep` selects its completion list layout:

- `FullBarrier`: one list for the group. A Uniform or RowReduce local job index decodes as `(row_tile, col_tile)`; a Sequence index decodes as `col_tile`.
- `RowStripe` and `TileLocal`: `lists_used` lists for Uniform/RowReduce, one list for Sequence. Each row-tiled list owns only its column jobs.

`TileLocal` and `RowStripe` have the same list-level row overlap when columns are not dependency units; they remain distinct declarations for semantic validation and profiling. A successor list is unlocked after all overlapping predecessor row ranges complete. A predecessor `FullBarrier` or `Sequence` group connects all-to-one or one-to-all as required. Because all row-tiled stages use D1, row boundaries are aligned within a batch.

## Graph representation

The immutable graph has one `ListGroupTemplate` per `(program node, stage)`. It contains the stage index, dependency declaration, shape, slab colors, operand metadata, and flags. Per-list templates and `succ_pool` are removed.

The mutable `GraphInstance` owns capacity-sized group/list state:

- at most `kMaxStagesPerNode` live groups;
- at most `kListGroupCap` list slots per group;
- per-group `lists_used`, `tile_rows`, `tile_cols`, `jobs_per_row_tile`, and stage width;
- per-list dependency, next-job, expected-job, and finished-job counters plus resolved operands;
- a ready frontier over `kMaxListsPerNode` list slots.

All template and list indices are `uint32_t`. The frontier is a two-level bitmap and its consumer iterates all `kFrontierSummaryWords`, rotating both summary-word and ready-word selection.

`InitBatch` computes the group shapes and list counts once, initializes only their live prefixes, derives dependency counts arithmetically from adjacent group forms, and publishes root lists after a release fence. `DeriveJob` computes a rectangle directly from group/list/local-job indices. It does not call a registered plan/decode function or enumerate all jobs for validation.

Retirement uses adjacent group metadata to find successor lists by arithmetic row overlap. Exactly one CTA observes a list's finished transition and releases its successor dependency counts. A one-list barrier group releases its successors only after every job in that group is finished.

## Kernel migration

The representative slice ports:

- `example_scale` as a Uniform elementwise body;
- `rmsnorm` as RowReduce;
- `dense_gemm`, `gate_up_swiglu`, and `down_accum` as Uniform.

Then all GDN, FA, final norm, generic GEMM/expert FFN, and SDK test bodies are migrated. GEMM-family bodies use the probe's direct-streaming kernels for eligible thin rectangles and a body-private staged tall kernel for larger rectangles. Each output cell accumulates `k` in ascending order from zero using the same fused operation as the baseline.

No `TAPID_THIN_*`, `REGISTER_TILE_STRATEGY`, `StageTilePlan`, `PlanRect2D`, `DecodeRect2D`, or old geometry macros remain after migration.

## Failure handling

Graph/program build returns explicit statuses for missing descriptors, shape mismatch, invalid dependency, stage/group/list/job capacity overflow, carrier overflow, and shared-memory overflow. Runtime decode returns false for an out-of-range list or job index. Zero-job groups are completed during initialization. Existing watchdog behavior remains diagnostic-only.

## Verification

Host and GPU gates cover:

- D1 boundaries: 0, 1, 4, 79, 80, 81, 1,024, 4,096, and 10,240 rows;
- partial final row and column tiles;
- Uniform, RowReduce, and Sequence decode;
- TileLocal, RowStripe, and FullBarrier chains;
- more than 1,024 frontier slots in a synthetic capacity configuration;
- 32-bit template IDs above 65,535 in host-side construction tests;
- capacity and shape mismatch rejection;
- every registered body at rows 1, 4, 13, 32, and 128 through `op_body_bench`;
- representative real-weight MLP correctness after Phase 2;
- full Qwen prefill correctness at 4, 32, 64, 1,024, 4,096, and 10,240 rows;
- interleaved production/profile A/B at 4, 32, 64, and 1,024 rows;
- the complete four-GPU `scripts/run_gates.sh --arch sm_89` suite.

Performance reports include job counts, per-op body time, UCC, acquisition/retirement gap, wall time, binary size, registers, stack, and shared memory. Correctness takes precedence over performance; body-specific register cliffs are investigated with all registered GEMM bodies rather than one representative.
