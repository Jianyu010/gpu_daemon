# Runtime Shape and SOP-Owned Tiling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make compile-time dimensions capacity-only, propagate explicit active tensor shapes, and restore SOP-owned job tiling with WorkerOP-owned SIMT.

**Architecture:** Host boundaries validate explicit `{rows, cols}` before admission. Each SOP stage selects a registered compiled tile strategy that plans a bounded stage and decodes tile indices; JobIssuer only validates, claims, stamps common operands, and enqueues. Jobs carry the decoded bounds, tensor strides, and completion/dependency keys consumed by workers and scoreboards.

**Tech Stack:** CUDA C++17, device function registries, persistent kernels, Make, Compute Sanitizer.

---

## File structure

- `include/config.cuh`: capacity-only constants and independent scoreboard caps.
- `include/buffer_types.cuh`: active-shape/result/status ABI, Job layout, stage-plan and scoreboard storage.
- `include/tapid/sop.cuh`: public registered tile-strategy API.
- `include/tapid/registry.cuh`, `include/sop_registry.cuh`, `src/registries.cu`: strategy registration and device lookup.
- `src/scheduler_daemons.cu`: generic plan/decode driver; no tile arithmetic.
- `src/io_interface.cu`, `include/host_scheduler.cuh`, `include/tapid/runtime_api.cuh`, `src/tapid/tapid_runtime.cu`: explicit host shape and active result propagation.
- `include/ipc_protocol.h`, `src/ipc_server.cu`: explicit wire shapes.
- `src/kernels/*.cu`, `include/tapid/worker_op.cuh`, `src/workers.cu`: Job-stamped layout and WorkerOP-owned SIMT.
- `tests/runtime_shape_test.cu`: pure shape, plan, and decoder contract gate.
- Existing pipeline/SOP/WorkerOP/IPC/E2E tests: updated explicit shapes and regressions.

### Task 1: Capacity and explicit host-shape contract

- [ ] Add `runtime-shape-test` to `Makefile` and write failing host tests for zero extents, element mismatch, overflow, exact capacity, ragged shapes, and active result sizing.
- [ ] Run the new test on `gpu_node`; confirm the missing validation API fails the build.
- [ ] Add checked `TensorLayout`/validation status helpers and replace active descriptor defaults with zero.
- [ ] Change submission APIs and IPC frames to require rows and columns; return validation failure before queueing.
- [ ] Carry output rows/columns through ResultStore and copy only `rows * cols` elements.
- [ ] Update every caller to pass an explicit shape; remove all `n_rows == 0` behavior.
- [ ] Run `runtime-shape-test`, `ipc-e2e`, and runtime API tests.
- [ ] Commit: `fix: require explicit active tensor shapes`.

Core test shape:

```cpp
CHECK(ValidateTensorLayout(nullptr, 1, 1, 1, DType::F32) == ShapeStatus::NullData);
CHECK(ValidateTensorLayout(data, 15u * 8192u, 15u, 8192u, DType::F32) == ShapeStatus::Ok);
CHECK(ValidateTensorLayout(data, 15u * 8192u, 8192u, 15u, DType::F32) == ShapeStatus::RowCapacityExceeded);
```

### Task 2: Registered SOP tile strategies

- [ ] Extend `runtime-shape-test` with two strategies over the same `129x257` tensor (for example `128x128` and `64x256`) and assert different job counts and decoded bounds.
- [ ] Run it and confirm tile-strategy lookup/registration is missing.
- [ ] Add a `TileStrategy` registry plane keyed by `DirectiveType`, containing device-callable plan and decode hooks.
- [ ] Define public `StageTilePlan` and `DecodedTile` values; plans report bounded job/completion counts and decoders report bounds plus completion/dependency keys.
- [ ] Register the built-in Standard2D strategy outside JobIssuer; remove `SelectTileHook` and fetch/fanout-derived tiling.
- [ ] Update JobIssuer to call the per-stage strategy and reject plans beyond `MAX_JOBS_PER_STAGE` or completion-group caps before claims/enqueues.
- [ ] Update SDK SOP/source gates to prove a drop-in strategy changes tiling without editing core files.
- [ ] Run `runtime-shape-test`, `sop-test`, `sdk-test`, and source contracts.
- [ ] Commit: `refactor: restore SOP-owned tile strategies`.

Expected strategy contract:

```cpp
struct StageTilePlan {
    uint32_t job_count;
    uint16_t completion_rows;
    uint16_t completion_cols;
};

struct DecodedTile {
    uint32_t row_beg, row_end, col_beg, col_end;
    uint16_t completion_row, completion_col;
    uint32_t dependency_tile;
    uint16_t dependency_row, dependency_col;
};
```

### Task 3: Job-stamped layout and bounded completion

- [ ] Add failing tests for Job-stamped input/output/weight strides, inner dimension, ragged Tier-1 indexing, and dependency keys across differing stage plans.
- [ ] Run `workerop-test`/`sop-test` and confirm existing workers re-derive fixed dimensions.
- [ ] Add the four layout fields and compact completion/dependency keys to Job; remove the duplicate `input` alias and per-job epoch copy to preserve the 128-byte cap.
- [ ] Make BuildTileCtx copy Job layout without calling `ApplyDimRule` again.
- [ ] Size scoreboard storage from independent `MAX_JOBS_PER_STAGE`, `MAX_COMPLETION_ROW_GROUPS`, and `MAX_COMPLETION_COL_GROUPS`; use active counts from `StageTilePlan`.
- [ ] Make Tier-1 kernels index activations with Job strides/dimensions. Keep their current microtile implementation local to the built-in WorkerOP implementation.
- [ ] Make completion and readiness use decoder-stamped keys; remove division by global tile dimensions.
- [ ] Run worker, expert-FFN, SOP, pipeline, wheel, and movement gates.
- [ ] Commit: `fix: execute jobs with decoded runtime layouts`.

Required ABI checks:

```cpp
static_assert(sizeof(Job) <= 128);
static_assert(MAX_JOBS_PER_STAGE <= UINT32_MAX);
```

### Task 4: Issue #91 regression and full verification

- [ ] Add a repeated terminal-ring MatrixSum regression using explicit `15x8192` input and active-size output.
- [ ] Run all local source contracts and `git diff --check`.
- [ ] Sync the committed branch to `gpu_node`, clean-build for `sm_89`, and reserve only the GPUs required by each gate.
- [ ] Run the single-GPU shape/worker/datablock gates and three-GPU pipeline/SOP/wheel/movement gates.
- [ ] Run `tapid_test` normally for at least 30 seconds.
- [ ] Run `tapid_test` under Compute Sanitizer memcheck and require `ERROR SUMMARY: 0 errors`.
- [ ] Record exact reservation, build, test, and sanitizer results in the issue and the implementation summary.
- [ ] Commit any final test/docs updates: `test: cover dynamic runtime shapes end to end`.

Remote reservation pattern:

```bash
gpu_reservation=$(gpu reserve -g 3 -d 45m) || exit 1
gpu_list=$(printf '%s\n' "$gpu_reservation" | sed -n 's/^Reserved .*: \[\(.*\)\] for.*/\1/p')
test "$(printf '%s\n' "$gpu_list" | wc -w)" -eq 3 || exit 1
export CUDA_VISIBLE_DEVICES=$(printf '%s\n' "$gpu_list" | tr ' ' ',')
```
