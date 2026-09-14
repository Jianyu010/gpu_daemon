# Issue #165 Dynamic Tiling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace TAPID's fixed core tiling with model-capacity-bounded runtime list groups and WorkerOP-owned thread mapping, port every in-tree kernel, and validate Qwen3.6-27B through 10,240 rows on GPU_node.

**Architecture:** An immutable program stores one group template per stage. `InitBatch` realizes D1 row tiling and model-wide column tiling into capacity-sized mutable list slots; job rectangles and successor dependencies are arithmetic. `StageDirective` declares the stage shape, `KernelDescriptor` validates body support and shared-memory demand, and each body privately selects a static thin or tall implementation.

**Tech Stack:** CUDA C++17, persistent CUDA kernels, C++ host graph builder, Python ctypes protocol and pytest, GNU Make, `gpu run` on L20X (`sm_89`).

---

## File map

- `include/models/qwen36_27b_config.cuh`: model-specific launch, carrier, graph, job, and smem capacities.
- `include/config.cuh`: generic constants plus the selected model configuration; no tiling geometry.
- `include/buffer_types.cuh`: `StageShape`, reduced dependency enum, new `StageDirective` byte meaning, and compact job ABI.
- `include/tapid/worker_op.cuh`: WorkerOP shape/smem declarations and the rectangle-only `TileCtx` contract.
- `include/tapid/sop.cuh`: SOP descriptors and shape arithmetic; registered tile strategy API removed.
- `include/sop_registry.cuh`, `src/registries.cu`: SOP/WorkerOP registries only.
- `include/graph_builder.cuh`: one immutable group template per stage, slab coloring, load-time validation.
- `include/graph_instance.cuh`: mutable group/list arenas and multi-summary frontier.
- `include/graph_orchestration.cuh`, `src/graph_orchestration.cu`: batch realization, arithmetic decode, acquisition, and retirement.
- `src/host_scheduler.cu`, `src/device_agent.cu`, `src/scheduler_daemons.cu`, `src/workers.cu`: upload, launch, issuer integration, diagnostics.
- `python/tapid/types.py`, `python/tapid/protocol.py`, `python/tapid/bench/*.py`: Python mirror of the new shape ABI and 10,240-row capacity.
- `include/tapid/thin_gemm.cuh`: body-private static thin kernels, ported from the probe branch without flags.
- `src/kernels/*.cu`, `include/kernels/*.cuh`, `tests/qwen27b_ops/*.cu`: generic and Qwen WorkerOP migration.
- `tests/qwen27b_sops/*.cu`, `src/sops_builtin.cu`, `tests/*sops*.cu`: explicit stage shapes and updated dependencies.
- `tests/graph_builder_test.cu`, `tests/graph_runtime_test.cu`, `tests/workerop_test.cu`, `tests/runtime_shape_test.cu`: focused TDD gates.
- `scripts/run_gates.sh`, source-contract scripts, SDK examples: removal contracts and full validation.
- `docs/results/issue165/`, `docs/superpowers/specs/2026-09-14-issue165-dynamic-tiling-results.md`: reproducible GPU evidence.

### Task 1: Establish the local and GPU-node baseline

**Files:**
- No source changes
- Verify: `scripts/run_gates.sh`, `tests/tools/qwen36_real_weights/qwen36_prefill_tapid.py`

- [ ] **Step 1: Confirm the isolated local base**

Run:

```bash
git status --short --branch
git merge-base --is-ancestor 15f5f92 HEAD
```

Expected: clean `codex/issue-165-dynamic-tiling`; the ancestry command exits 0.

- [ ] **Step 2: Create the remote worktree from the pushed branch**

Run on GPU_node:

```bash
cd /data/ljy/worktrees
git -C /data/ljy/worktrees/dynamic-tile-width fetch origin codex/issue-165-dynamic-tiling
git -C /data/ljy/worktrees/dynamic-tile-width worktree add /data/ljy/worktrees/issue-165-dynamic-tiling origin/codex/issue-165-dynamic-tiling
```

Expected: the new path is detached at the branch tip and the shared main checkout is untouched.

- [ ] **Step 3: Build the baseline without allocating a GPU**

Run on GPU_node:

```bash
cd /data/ljy/worktrees/issue-165-dynamic-tiling
PATH=/usr/local/cuda/bin:$PATH scripts/run_gates.sh --arch sm_89 --build-only
```

Expected: every gate target compiles.

- [ ] **Step 4: Run the baseline gate suite in one allocation**

Run on GPU_node:

```bash
cd /data/ljy/worktrees/issue-165-dynamic-tiling
gpu run --gpus 4 --wait 60m --timeout 120m -- \
  scripts/run_gates.sh --arch sm_89 --gpus "0 1 2 3" --no-build
```

Expected: the same 19/19 baseline result recorded for `15f5f92`; any environmental failure is rerun against an untouched `15f5f92` control before attribution. If four GPUs are queued, cancel immediately and defer this run to Task 13; the clean build is sufficient to start implementation.

### Task 2: Introduce model capacities and delete core geometry constants

**Files:**
- Create: `include/models/qwen36_27b_config.cuh`
- Modify: `include/config.cuh`
- Modify: `include/models/qwen27b_capacity.cuh`
- Test: `tests/graph_builder_test.cu`
- Test: `tests/datablock_test.cu`

- [ ] **Step 1: Write compile-time capacity assertions**

Add assertions covering:

```cpp
static_assert(tapid::model_config::kWorkersPerDevice == 80u);
static_assert(tapid::model_config::kThreadsPerWorker == 256u);
static_assert(tapid::model_config::kMaxTokens == 10240u);
static_assert(tapid::model_config::kListGroupCap == 80u);
static_assert(tapid::model_config::kColsPerTile == 256u);
static_assert(tapid::model_config::kMaxStagesPerNode == 7u);
static_assert(tapid::model_config::MaxJobsPerList(TOKEN_COL_CAP) == 5440u);
static_assert(sizeof(float) * (uint64_t)tapid::model_config::kMaxTokens *
              TOKEN_COL_CAP <= tapid::model_config::kMaxDataBlockBytes);
```

- [ ] **Step 2: Build the focused tests and observe failure**

Run:

```bash
make -j24 ARCH=sm_89 graph-builder-test datablock-test
```

Expected: compilation fails because the model configuration and new constants do not exist.

- [ ] **Step 3: Add the selected Qwen configuration without breaking the old runtime**

Implement this dependency-safe surface:

```cpp
namespace tapid::model_config {
inline constexpr uint32_t kWorkersPerDevice = 80u;
inline constexpr uint32_t kThreadsPerWorker = 256u;
inline constexpr uint32_t kMaxTokens = 10240u;
inline constexpr uint32_t kListGroupCap = kWorkersPerDevice;
inline constexpr uint32_t kColsPerTile = 256u;
inline constexpr uint32_t kMaxStagesPerNode = 7u;
inline constexpr uint32_t kWorkerSmemBytes = 40960u;
constexpr uint32_t MaxJobsPerList(uint32_t width) {
    return kListGroupCap * ((width + kColsPerTile - 1u) / kColsPerTile);
}
inline constexpr uint32_t kMaxListsPerNode = kMaxStagesPerNode * kListGroupCap;
}
```

Alias `N_WORKERS_PER_DEVICE` and `N_THREADS_PER_WORKER` to these values. Keep `N_ROWS_BUFFER=1024` and the old geometry constants temporarily so the live old graph remains green; Task 7 activates `kMaxTokens`, and Task 12 deletes the geometry names. No new code may use those old names.

- [ ] **Step 4: Build focused tests**

Run: `make -j24 ARCH=sm_89 graph-builder-test datablock-test`

Expected: both targets compile.

- [ ] **Step 5: Commit and push**

```bash
git add include/config.cuh include/models/qwen36_27b_config.cuh include/models/qwen27b_capacity.cuh tests/graph_builder_test.cu tests/datablock_test.cu
git commit -m "refactor(config): add qwen dynamic tiling capacities"
git push
```

### Task 3: Introduce stage-shape and WorkerOP capacity metadata

**Files:**
- Modify: `include/buffer_types.cuh`
- Modify: `include/tapid/worker_op.cuh`
- Modify: `include/tapid/sop.cuh`
- Modify: `include/sop_registry.cuh`
- Modify: `src/registries.cu`
- Modify: `python/tapid/types.py`
- Modify: `python/tapid/protocol.py`
- Test: `tests/workerop_test.cu`
- Test: `tests/sop_test.cu`
- Test: `python/tests/test_gdn_sop_source.py`

- [ ] **Step 1: Add failing shape and descriptor assertions**

Assert the new enum values and packed stage size:

```cpp
static_assert((uint8_t)StageShape::Uniform == 0u);
static_assert((uint8_t)StageShape::RowReduce == 1u);
static_assert((uint8_t)StageShape::Sequence == 2u);
static_assert(sizeof(StageDirective) == 20u);
```

Add tests that descriptors carry an exact stage shape and a shared-memory requirement. Keep `StageDirective::directive` and the tile-strategy registry live in this intermediate commit so the old graph still compiles.

- [ ] **Step 2: Compile to confirm the assertions fail**

Run: `make -j24 ARCH=sm_89 workerop-test sop-test`

Expected: compilation fails on missing `StageShape` and descriptor fields.

- [ ] **Step 3: Add the new metadata beside the live ABI**

Use:

```cpp
enum class StageShape : uint8_t { Uniform = 0, RowReduce = 1, Sequence = 2 };
```

Extend `KernelDescriptor` with `StageShape shape` and `uint32_t smem_bytes`. Migrate every descriptor initializer so the tree remains buildable. The strategy API, old directive byte, and `CrossStripe` remain live until the atomic graph cutover in Tasks 5-7.

- [ ] **Step 4: Add the Python shape vocabulary**

Add `StageShape` beside the live `DirectiveType` and keep the stage pack format byte-for-byte compatible:

```python
class StageShape(IntEnum):
    UNIFORM = 0
    ROW_REDUCE = 1
    SEQUENCE = 2

```

Do not change packing in this intermediate commit; Task 7 switches the former directive byte after the C++ runtime consumes shapes.

- [ ] **Step 5: Migrate all descriptor declarations mechanically**

Assign `Uniform` to elementwise/GEMM/query-row operations, `RowReduce` to RMSNorm/gate norm/QK norm, and `Sequence` to GDN scan. Give each descriptor its exact smem need.

- [ ] **Step 6: Run ABI tests**

Run:

```bash
make -j24 ARCH=sm_89 workerop-test sop-test sdk-test
PYTHONPATH=python pytest -q python/tests/test_gdn_sop_source.py python/tests/test_phase5b_qwen27b_dense.py
```

Expected: C++ targets compile and Python tests pass.

- [ ] **Step 7: Commit and push**

```bash
git add include python src tests examples scripts
git commit -m "refactor(abi): declare worker stage shapes and capacities"
git push
```

### Task 4: Add pure runtime shape arithmetic

**Files:**
- Create: `include/tapid/stage_tiling.cuh`
- Modify: `tests/runtime_shape_test.cu`
- Modify: `Makefile`

- [ ] **Step 1: Write table-driven failing tests**

Cover D1 with:

```cpp
struct Case { uint32_t rows, tile_rows, lists; };
constexpr Case cases[] = {
    {0u, 0u, 0u}, {1u, 1u, 1u}, {4u, 1u, 4u},
    {79u, 1u, 79u}, {80u, 1u, 80u}, {81u, 2u, 41u},
    {1024u, 13u, 79u}, {4096u, 52u, 79u}, {10240u, 128u, 80u},
};
```

Also assert Uniform width 17,408 produces 68 jobs at 256 columns, RowReduce produces one full-width job per row tile, and Sequence produces one row-spanning list with 68 jobs.

- [ ] **Step 2: Run the test and observe failure**

Run: `make -j24 ARCH=sm_89 runtime-shape-test && ./build/runtime_shape_test`

Expected: compile failure because `stage_tiling.cuh` is absent.

- [ ] **Step 3: Implement the pure shape API**

Define:

```cpp
struct RuntimeStageShape {
    uint32_t tile_rows;
    uint32_t lists_used;
    uint32_t tile_cols;
    uint32_t jobs_per_row_tile;
    uint32_t total_jobs;
};

__host__ __device__ constexpr RuntimeStageShape ResolveStageShape(
    StageShape shape, StageDependency dep, uint32_t rows, uint32_t cols);

__host__ __device__ constexpr bool DecodeStageJob(
    const RuntimeStageShape&, StageShape, StageDependency,
    uint32_t list_in_group, uint32_t job_in_list, Rect* out);
```

Use overflow-safe ceil division and reject values above model capacities.

- [ ] **Step 4: Run the focused test**

Run: `make -j24 ARCH=sm_89 runtime-shape-test && ./build/runtime_shape_test`

Expected: every boundary and decode case passes.

- [ ] **Step 5: Commit and push**

```bash
git add include/tapid/stage_tiling.cuh tests/runtime_shape_test.cu Makefile
git commit -m "feat(tiling): add runtime stage shape arithmetic"
git push
```

### Task 5: Build the new group graph alongside the live graph

**Files:**
- Modify: `include/graph_builder.cuh`
- Modify: `include/graph_orchestration.cuh`
- Modify: `src/host_scheduler.cu`
- Modify: `src/device_agent.cu`
- Test: `tests/graph_builder_test.cu`

- [ ] **Step 1: Rewrite builder tests around groups**

Assert through a new group-builder entry point that each node contains exactly `sop.n_stages` group templates, no CSR successors, 32-bit group IDs, unchanged slab colors, and explicit rejection statuses for shape mismatch, smem overflow, stage overflow, carrier overflow, and invalid dependency.

- [ ] **Step 2: Build and observe failure**

Run: `make -j24 ARCH=sm_89 graph-builder-test`

Expected: tests fail because the group builder and group program types do not exist.

- [ ] **Step 3: Implement the immutable group graph**

Define the central template as:

```cpp
struct ListGroupTemplate {
    uint32_t tmpl_id;
    uint32_t stage_idx;
    uint16_t input_slot;
    uint16_t output_slot;
    uint16_t residual_slot;
    uint16_t flags;
    StageDirective stage;
};

struct GraphNodeTemplate {
    uint32_t group_off;
    uint32_t group_count;
    uint16_t n_slabs;
    uint16_t n_fanout_slabs;
    uint16_t layer_idx;
    uint16_t node_kind;
    uint16_t flags;
};
```

Implement `BuildNodeGroupGraph` beside the old `BuildNodeGraph`. It validates descriptors and capacities once, preserves interval slab coloring, and emits one group per stage. The old builder remains the active upload path until Task 7.

- [ ] **Step 4: Add group-program ownership without switching upload**

Add host ownership containers for nodes and groups. Keep the live list/CSR allocations unchanged until the runtime cutover so this commit builds and existing gates run.

- [ ] **Step 5: Run the host builder test**

Run: `make -j24 ARCH=sm_89 graph-builder-test && ./build/graph_builder_test`

Expected: all group, coloring, capacity, and 32-bit-ID cases pass.

- [ ] **Step 6: Commit and push**

```bash
git add include/graph_builder.cuh include/graph_orchestration.cuh src/host_scheduler.cu src/device_agent.cu tests/graph_builder_test.cu
git commit -m "refactor(graph): add stage-level list group builder"
git push
```

### Task 6: Add mutable group realization beside the live runtime

**Files:**
- Modify: `include/graph_instance.cuh`
- Modify: `include/graph_orchestration.cuh`
- Modify: `src/graph_orchestration.cu`
- Test: `tests/graph_runtime_test.cu`

- [ ] **Step 1: Write runtime initialization and frontier failures**

Add cases for all D1 boundaries, all shape/dependency combinations, zero rows, partial final tiles, one-list barriers, and a synthetic frontier bit above index 1,024. Verify exact `n_lists`, per-list expected jobs/deps, root publication, and total jobs.

- [ ] **Step 2: Build and observe failure**

Run: `make -j24 ARCH=sm_89 graph-runtime-test`

Expected: compile failures because the new group-instance API is absent.

- [ ] **Step 3: Implement group/list mutable state**

Use:

```cpp
struct ListGroupState {
    RuntimeStageShape shape;
    uint32_t list_off;
    uint32_t lists_used;
};

struct DependencyList {
    cuda::atomic<uint32_t, cuda::thread_scope_device> deps;
    cuda::atomic<uint32_t, cuda::thread_scope_device> next_job;
    cuda::atomic<uint32_t, cuda::thread_scope_device> jobs_finished;
    uint32_t jobs_expected;
    uint32_t group_idx;
    uint32_t list_in_group;
    DataBlock* in[MAX_JOB_INPUTS];
    DataBlock* out;
};
```

Introduce `GroupGraphInstance` and its operations beside the live `GraphInstance`. Store groups and lists in stage-major contiguous prefixes and retain explicit `group_count`, `n_lists`, `rows`, and `input_cols`.

- [ ] **Step 4: Generalize the frontier**

Make publish, clear, settle, and pop use `uint32_t` indices. `FrontierPop` rotates over every summary word, loads each summary, then rotates over its covered ready words. It must never shift by 32 or read beyond the final partial word.

- [ ] **Step 5: Implement `InitBatch`**

Resolve each group's stage width, call `ResolveStageShape`, assign live list offsets, initialize counters and operands, compute dependency counts from adjacent group forms and row overlap, handle zero-job propagation, fence, then publish roots.

- [ ] **Step 6: Run runtime tests**

Run: `make -j24 ARCH=sm_89 graph-runtime-test && ./build/graph_runtime_test`

Expected: all initialization and frontier cases pass, including the >1,024 synthetic bit.

- [ ] **Step 7: Commit and push**

```bash
git add include/graph_instance.cuh include/graph_orchestration.cuh src/graph_orchestration.cu tests/graph_runtime_test.cu
git commit -m "refactor(graph): realize dynamic lists per batch"
git push
```

### Task 7: Atomically switch the ABI, upload, and runtime to groups

**Files:**
- Modify: `src/graph_orchestration.cu`
- Modify: `include/graph_orchestration.cuh`
- Modify: `src/scheduler_daemons.cu`
- Modify: `src/workers.cu`
- Modify: `src/device_agent.cu`
- Test: `tests/graph_runtime_test.cu`
- Test: `tests/graph_completion_order_contract.sh`

- [ ] **Step 1: Add failing acquisition/decode/retirement tests**

For Uniform RowStripe, Uniform FullBarrier, RowReduce RowStripe, and Sequence FullBarrier, acquire every job, assert each rectangle occurs exactly once, retire in shuffled order, and assert successors unlock only after the required predecessor lists finish.

- [ ] **Step 2: Run and observe failure**

Run: `make -j24 ARCH=sm_89 graph-runtime-test test-graph-completion-order`

Expected: failure while runtime still calls tile strategies and walks CSR successors.

- [ ] **Step 3: Implement arithmetic `DeriveJob`**

Map `list_idx -> group/list_in_group`, validate `job_in_list`, call `DecodeStageJob`, clone the per-stage prototype, and stamp rectangle plus stage index. Remove completion/dependency row/column keys that are no longer consumed.

- [ ] **Step 4: Implement arithmetic retirement**

The unique finishing CTA determines the adjacent successor group. A one-list successor receives one decrement from each predecessor list; a row-tiled successor receives decrements only from predecessor lists whose row ranges overlap. Publish a successor list when its dependency counter reaches zero.

- [ ] **Step 5: Remove runtime strategy planning**

Change `StageDirective` to store `StageShape` in the former directive byte, remove `CrossStripe`, and update Python packing. Switch graph upload and `ScoreBoard` to the group program/instance. Delete `StageRuntime::plan`, `prev_plan`, `strategy`, JobIssuer per-batch plan arrays, registered decode calls, and per-job validation. Keep one per-stage prototype and resolved group state. This is the single intentional broad cutover commit; it must be compiled and tested before commit.

- [ ] **Step 6: Run graph gates**

Run:

```bash
make -j24 ARCH=sm_89 graph-builder-test graph-runtime-test pipeline-test
./build/graph_builder_test
./build/graph_runtime_test
```

Expected: graph and pipeline tests pass with no strategy registry references.

- [ ] **Step 7: Commit and push**

```bash
git add include src tests
git commit -m "refactor(graph): derive jobs and dependencies arithmetically"
git push
```

### Task 8: Complete the rectangle-only worker wrapper and SDK migration

**Files:**
- Modify: `include/tapid/worker_op.cuh`
- Modify: `include/func_registry.cuh`
- Modify: `src/device_agent.cu`
- Modify: `src/sops_builtin.cu`
- Modify: `tests/workerop_test.cu`
- Modify: `tests/sop_test_sops.cu`
- Modify: `tests/phase5a_step6p5_kernels/*`
- Modify: `tests/wheel_e2e_sops.cu`
- Modify: `examples/qwen_moe_sdk_mock.cu`

- [ ] **Step 1: Add wrapper contract tests**

Verify `BuildTileCtx` copies only rectangle, strides, K/N, operands, dtypes, routes, params, and the linear 256-thread `ThreadLayout`; verify descriptor shape/smem mismatches fail before launch.

- [ ] **Step 2: Compile and observe failure**

Run: `make -j24 ARCH=sm_89 workerop-test sdk-test phase5a-step6p5-test wheel-e2e-test`

Expected: legacy worker geometry and declarations fail the new contracts.

- [ ] **Step 3: Make the launch one-dimensional**

Launch workers as `dim3(256, 1, 1)` using `kThreadsPerWorker`, retain `__launch_bounds__(256, 1)`, and set dynamic shared memory to `kWorkerSmemBytes`. Bodies that need a logical 2-D map derive it privately from `tl.linear_id`.

- [ ] **Step 4: Migrate SDK bodies and examples**

Convert generic test bodies to rectangle loops of the form:

```cpp
for (uint32_t i = ctx.tl.linear_id; i < rows * cols; i += ctx.tl.stride) {
    const uint32_t r = i / cols;
    const uint32_t c = i - r * cols;
    // read/write (ctx.row_beg + r, ctx.col_beg + c)
}
```

Keep reduction bodies responsible for their own warp/block subdivision.

- [ ] **Step 5: Run SDK gates**

Run:

```bash
make -j24 ARCH=sm_89 workerop-test sdk-test phase5a-step6p5-test wheel-e2e-test movement-e2e-test
```

Expected: every target compiles; GPU execution is deferred to the remote suite.

- [ ] **Step 6: Commit and push**

```bash
git add include src tests examples
git commit -m "refactor(worker): make job rectangles the core ABI"
git push
```

### Task 9: Port representative WorkerOPs with TDD

**Files:**
- Create: `include/tapid/thin_gemm.cuh`
- Modify: `tests/qwen27b_ops/example_workerop.cu`
- Modify: `tests/qwen27b_ops/rmsnorm_workerop.cu`
- Modify: `tests/qwen27b_ops/dense_gemm_workerop.cu`
- Modify: `src/kernels/expert_ffn.cu`
- Modify: `include/kernels/expert_ffn.cuh`
- Modify: `tests/qwen27b_ops/down_accum_workerop.cu`
- Modify: `tests/qwen27b_sops/mlp_sop.cu`
- Modify: `tests/qwen27b_kernel_test.cu`
- Import from probe: `tests/tile_dyn_bench/op_body_bench.cu`

- [ ] **Step 1: Add failing shape rows to the kernel gate**

Drive registered bodies at rows `{1, 4, 13, 32, 128}` and column tiles up to 256. Compare each output element to the existing reference accumulation in ascending `k` order and require exact equality.

- [ ] **Step 2: Run representative tests and observe failure**

Run: `make -j24 ARCH=sm_89 qwen27b-kernel-test workerop-test op-body-bench`

Expected: fixed-geometry bodies either fail compilation or fail new rectangle cases.

- [ ] **Step 3: Port the thin GEMM primitives**

Copy the measured static row-slot capacities `{1, 2, 4, 8, 16}` and load depths `{64, 32, 32, 32, 16}` from `exp/dynamic-tile-width`. Remove every `TAPID_THIN_*` conditional. Keep the helper force-inlined and select a capacity once before the K loop.

- [ ] **Step 4: Port representative bodies**

Implement:

- example scale as a Uniform rectangle loop;
- RMSNorm as one full-width row reduction per job with unrolled lane loads;
- DenseGemm, GateUpSwiGLU, and DownAccum with thin direct streaming for eligible rectangles and body-private staged tall kernels otherwise.

Preserve ascending K order and residual epilogues.

- [ ] **Step 5: Run kernel tests on GPU_node**

Run:

```bash
gpu run --gpus 1 --wait 60m --timeout 30m -- bash -lc '
  cd /data/ljy/worktrees/issue-165-dynamic-tiling &&
  ./build/qwen27b_kernel_test && ./build/workerop_test &&
  ./build/op_body_bench --rows 1,4,13,32,128'
```

Expected: all correctness cases pass; the report contains time, registers, stack, and smem for every representative body.

- [ ] **Step 6: Commit and push**

```bash
git add include src tests Makefile
git commit -m "feat(kernels): port representative ops to dynamic rectangles"
git push
```

### Task 10: Validate the Phase 2 real-weight MLP

**Files:**
- Modify: `tests/tools/qwen36_real_weights/qwen36_mlp_gate.py`
- Create: `docs/results/issue165/phase2-mlp.json`

- [ ] **Step 1: Add exact-output reporting**

Make the gate report output hashes, exact mismatch count, max absolute error, and `rel_rms` for rows 4, 32, 128, and 1,024 while retaining the current pass/fail tolerance field.

- [ ] **Step 2: Build the candidate library on GPU_node**

Run:

```bash
PATH=/usr/local/cuda/bin:$PATH make -j24 ARCH=sm_89 tapid-pyshim
```

Expected: `build/libtapid_py.so` is produced.

- [ ] **Step 3: Run the MLP real-weight gate**

Run under one `gpu run` allocation with checkpoint `/data/models/Qwen3.6-27B`, candidate rows `4 32 128 1024`, and baseline library built from `15f5f92` for rows it supports.

Expected: candidate/reference passes every row; candidate/dev raw outputs match exactly for rows through 1,024.

- [ ] **Step 4: Commit and push the reproducible report**

```bash
git add tests/tools/qwen36_real_weights/qwen36_mlp_gate.py docs/results/issue165/phase2-mlp.json
git commit -m "test(qwen): validate dynamic MLP on real weights"
git push
```

### Task 11: Port the remaining Qwen and generic kernels

**Files:**
- Modify: `tests/qwen27b_ops/gdn_input_proj.cu`
- Modify: `tests/qwen27b_ops/gdn_conv_silu.cu`
- Modify: `tests/qwen27b_ops/gdn_scan_prep.cu`
- Modify: `tests/qwen27b_ops/gdn_scan.cu`
- Modify: `tests/qwen27b_ops/gdn_gate_norm.cu`
- Modify: `tests/qwen27b_ops/gdn_out_proj_accum.cu`
- Modify: `tests/qwen27b_ops/qkv_proj.cu`
- Modify: `tests/qwen27b_ops/qk_norm_rope.cu`
- Modify: `tests/qwen27b_ops/full_attn_prefill.cu`
- Modify: `tests/qwen27b_ops/fa_out_proj_accum.cu`
- Modify: `tests/qwen27b_ops/attn_out_gate.cu`
- Modify: `src/kernels/gemm.cu`
- Modify: `src/kernels/activations.cu`
- Modify: `src/kernels/elem_mul.cu`
- Modify: `src/kernels/matrix_sum.cu`
- Modify: `src/kernels/softmax.cu`
- Test: `tests/qwen27b_kernel_test.cu`

- [ ] **Step 1: Extend the registered-body matrix**

Add rows `{1, 4, 13, 32, 128}` and valid partial columns for every remaining body. Add sequence cases where GDN scan receives the whole row range and reduction cases where norms receive the full width.

- [ ] **Step 2: Run and observe failures**

Run: `make -j24 ARCH=sm_89 qwen27b-kernel-test op-body-bench expert-ffn-test`

Expected: unported bodies fail compile or correctness.

- [ ] **Step 3: Port GDN bodies**

Use Uniform for projections/elementwise prep, RowReduce for gate norm, and Sequence for scan. Preserve recurrent row order inside GDN scan and do not split a sequence across lists.

- [ ] **Step 4: Port FA bodies**

Use Uniform for QKV, attention query rows, and output projection; RowReduce for QK norm/RoPE. Full attention reads complete K/V only after its declared predecessor barrier.

- [ ] **Step 5: Port generic Tier-1 bodies**

Convert generic GEMM, activation, multiplication, sum, and softmax to rectangle loops or body-owned reduction maps. Move them through the descriptor-validated WorkerOP path where necessary so no core geometry remains.

- [ ] **Step 6: Sweep every body on GPU_node**

Run `qwen27b_kernel_test`, `expert_ffn_test`, and `op_body_bench` in one one-GPU allocation. Compare resource usage body-by-body and investigate any stack allocation or 2x latency cliff before continuing.

Expected: exact correctness and zero unexpected local stack for GEMM hot bodies.

- [ ] **Step 7: Commit and push**

```bash
git add include src tests
git commit -m "feat(kernels): port all ops to worker-owned tiling"
git push
```

### Task 12: Remove the legacy architecture and update contracts

**Files:**
- Delete: `tests/tile_strategy_host_contract.sh`
- Modify: `Makefile`
- Modify: `scripts/run_gates.sh`
- Modify: source-contract scripts under `tests/`
- Modify: `README.md`
- Modify: `scripts/README.md`
- Modify: `docs/architecture.md`
- Modify: SDK examples and Python tests

- [ ] **Step 1: Add a negative source contract**

The contract fails if tracked source contains any of:

```text
DirectiveType
REGISTER_TILE_STRATEGY
TileStrategy
StageTilePlan
PlanRect2D
DecodeRect2D
ResolveRectDependencies
RectTopologyValidator
ROW_DIM_PER_BLOCK
COL_DIM_PER_BLOCK
ROW_DIM_PER_THREAD
COL_DIM_PER_THREAD
TAPID_THIN_
CrossStripe
```

Allow historical result/spec documents by restricting the scan to active code, tests, examples, and current architecture/API documentation.

- [ ] **Step 2: Run the contract and observe failure**

Run: `make test-dynamic-tiling-source-contracts`

Expected: every remaining legacy reference is printed.

- [ ] **Step 3: Remove all remaining references**

Delete dead strategy files/APIs, geometry macros, conditionals, old source tests, Python mirrors, and obsolete docs. Update SDK documentation to explain `StageShape`, model capacities, arithmetic group dependencies, and body-owned mapping.

- [ ] **Step 4: Run source and Python contracts**

Run:

```bash
make test-dynamic-tiling-source-contracts sdk-boundary-lint
PYTHONPATH=python pytest -q python/tests
```

Expected: no active legacy symbol remains and all Python tests pass.

- [ ] **Step 5: Commit and push**

```bash
git add -A
git commit -m "refactor(core): remove the legacy tiling architecture"
git push
```

### Task 13: Run the complete functional gate suite

**Files:**
- Create: `docs/results/issue165/full-gates.txt`

- [ ] **Step 1: Clean-build all gates on GPU_node**

Run:

```bash
cd /data/ljy/worktrees/issue-165-dynamic-tiling
make clean
PATH=/usr/local/cuda/bin:$PATH scripts/run_gates.sh --arch sm_89 --build-only
```

Expected: every target builds from a clean tree.

- [ ] **Step 2: Run all gates on four GPUs**

Run:

```bash
gpu run --gpus 4 --wait 60m --timeout 180m -- bash -lc '
  cd /data/ljy/worktrees/issue-165-dynamic-tiling &&
  scripts/run_gates.sh --arch sm_89 --gpus "0 1 2 3" --no-build | tee /data/ljy/issue165-full-gates.txt'
```

Expected: every listed gate passes. A failure is classified with an interleaved `15f5f92` control before changing code.

- [ ] **Step 3: Commit the gate record**

Copy the sanitized log to `docs/results/issue165/full-gates.txt`, remove node paths/hostnames, then:

```bash
git add docs/results/issue165/full-gates.txt
git commit -m "test(core): record issue 165 full gate results"
git push
```

### Task 14: Validate full Qwen correctness and performance

**Files:**
- Modify: `scripts/bench/ceilab.sh` only if 10,240-row argument plumbing is missing
- Modify: `scripts/bench/profall.sh` only if 10,240-row argument plumbing is missing
- Create: `docs/results/issue165/correctness.json`
- Create: `docs/results/issue165/ab-report.txt`
- Create: `docs/results/issue165/profile-report.txt`

- [ ] **Step 1: Build immutable baseline and candidate libraries**

Use `scripts/bench/buildlib.sh` in detached remote worktrees for `15f5f92` and the candidate tip. Record commit and SHA256 for each library.

- [ ] **Step 2: Run exact candidate/dev checks**

In one allocation, alternate baseline and candidate at 4, 32, 64, and 1,024 rows with identical BF16 weights and inputs. Retain raw outputs and compare bytes, not rounded metrics.

Expected: zero mismatched bytes and `rel_rms = 0` for every supported pair.

- [ ] **Step 3: Run long-reference checks**

Run the candidate at 4,096 and 10,240 rows against the repository HF/reference harness. Record maximum absolute error and rel-RMS using the existing pass threshold.

Expected: both rows pass; the process reports actual device allocation and peak memory without OOM.

- [ ] **Step 4: Run interleaved A/B and profiles**

Use `scripts/bench/ceilab.sh` for production timing and `scripts/bench/profall.sh` plus `profile_ops_report.py` for per-op evidence. Use one GPU job at a time and rotate arm order.

Expected report fields: wall time, speedup, job count, body CTA-s, UCC, acquire/retire gap, registers, stack, smem, and binary size at 4/32/64/1,024 rows.

- [ ] **Step 5: Commit sanitized evidence**

```bash
git add docs/results/issue165/correctness.json docs/results/issue165/ab-report.txt docs/results/issue165/profile-report.txt scripts/bench
git commit -m "perf(qwen): record dynamic tiling validation"
git push
```

### Task 15: Final audit and result handoff

**Files:**
- Create: `docs/superpowers/specs/2026-09-14-issue165-dynamic-tiling-results.md`

- [ ] **Step 1: Audit implementation against the design**

Run:

```bash
git diff --check 15f5f92...HEAD
git status --short
rg -n 'DirectiveType|REGISTER_TILE_STRATEGY|StageTilePlan|ROW_DIM_PER_BLOCK|TAPID_THIN_|CrossStripe' include src tests examples python scripts README.md docs/architecture.md
```

Expected: diff check passes, status is clean, and the legacy scan has no matches.

- [ ] **Step 2: Re-run the final targeted evidence**

Run the dynamic-tiling source contract, Python suite, graph builder/runtime tests, kernel test, full four-GPU gate suite, and one 4-row plus one 10,240-row real-weight prefill.

Expected: all pass at the exact final commit.

- [ ] **Step 3: Write the result document**

Record the final commit, architecture changes, removed APIs, tests, exactness, long-context reference metrics, performance deltas, memory allocation, known non-blocking observations, and exact reproduction commands. Do not claim an unrun gate.

- [ ] **Step 4: Commit and push**

```bash
git add docs/superpowers/specs/2026-09-14-issue165-dynamic-tiling-results.md
git commit -m "docs: report issue 165 implementation results"
git push
```

- [ ] **Step 5: Verify remote branch state**

Run:

```bash
git status --short --branch
git log --oneline --decorate 15f5f92..HEAD
git ls-remote --heads origin codex/issue-165-dynamic-tiling
```

Expected: local and origin tips match and the worktree is clean.
