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

### Task 1: Capacity and explicit host-shape contract — complete

- [x] Add `runtime-shape-test` to `Makefile` and write tests for zero extents, element mismatch, overflow, exact capacity, ragged shapes, and active result sizing.
- [x] Run the new test on `gpu_node`.
- [x] Add checked shape validation and replace active descriptor defaults with zero.
- [x] Change submission APIs and IPC frames to require rows and columns; return validation failure before queueing.
- [x] Carry output rows/columns through ResultStore and copy only the active rectangle.
- [x] Update every caller to pass an explicit shape; remove all `n_rows == 0` behavior.
- [x] Run `runtime-shape-test`, `ipc-e2e`, and runtime API tests.

Core test shape:

```cpp
CHECK(ValidateTensorLayout(nullptr, 1, 1, 1, DType::F32) == ShapeStatus::NullData);
CHECK(ValidateTensorLayout(data, 15u * 8192u, 15u, 8192u, DType::F32) == ShapeStatus::Ok);
CHECK(ValidateTensorLayout(data, 15u * 8192u, 8192u, 15u, DType::F32) == ShapeStatus::RowCapacityExceeded);
```

### Task 2: Registered SOP tile strategies — complete

- [x] Cover `128x128` and `64x256` strategies over the same `129x257` tensor.
- [x] Add a `TileStrategy` registry plane keyed by `DirectiveType`, containing device-callable plan and decode hooks.
- [x] Define public bounded `StageTilePlan` and `DecodedTile` contracts.
- [x] Register Standard2D outside JobIssuer; remove fetch/fanout-derived tiling.
- [x] Make JobIssuer plan, prevalidate every decode, validate dependency-mode keys, and reject over-cap plans before publication.
- [x] Execute a drop-in `64x256` strategy through JobIssuer in the SOP end-to-end gate.
- [x] Run `runtime-shape-test`, `sop-test`, SDK tests, and source contracts.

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

### Task 3: Job-stamped layout and bounded completion — complete

- [x] Cover Job-stamped strides/dimensions, ragged indexing, and cross-plan dependency keys.
- [x] Add compact layout/completion/dependency fields to Job and preserve the 128-byte cap.
- [x] Make BuildTileCtx copy Job layout without re-deriving dimensions.
- [x] Size scoreboard storage from independent caps and use active plan counts.
- [x] Make Tier-1 kernels use Job strides/dimensions; FFN and GEMM subdivide arbitrary Job rectangles into compiled SIMT micro-tiles.
- [x] Make completion/readiness use decoder-stamped keys.
- [x] Run worker, expert-FFN, SOP, pipeline, wheel, and movement gates.

Required ABI checks:

```cpp
static_assert(sizeof(Job) <= 128);
static_assert(MAX_JOBS_PER_STAGE <= UINT32_MAX);
```

### Task 4: Issue #91 regression and full verification — complete except unavailable sanitizer

- [x] Add a repeated terminal-ring MatrixSum regression using explicit `15x8192` input and active-size output.
- [x] Run all local source contracts and `git diff --check`.
- [x] Sync to `gpu_node`, build all affected variants with the project-default `sm_80`, and reserve GPUs per gate.
- [x] Run the single-GPU shape/worker/datablock gates and four-GPU pipeline/SOP/wheel/movement gates.
- [x] Run `tapid_test` normally for 30 seconds.
- [ ] Run Compute Sanitizer memcheck. Blocked: `compute-sanitizer` is not installed in the CUDA 13.0 environment on `gpu_node`.
- [x] Record build/test results in the implementation summary and issue update.

Remote reservation pattern:

```bash
gpu_reservation=$(gpu reserve -g 3 -d 45m) || exit 1
gpu_list=$(printf '%s\n' "$gpu_reservation" | sed -n 's/^Reserved .*: \[\(.*\)\] for.*/\1/p')
test "$(printf '%s\n' "$gpu_list" | wc -w)" -eq 3 || exit 1
export CUDA_VISIBLE_DEVICES=$(printf '%s\n' "$gpu_list" | tr ' ' ',')
```
