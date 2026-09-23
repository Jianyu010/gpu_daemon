# Issue #172: contract mirror (A2) + reduction_width dedup (B4)

Date: 2026-09-23

Branch: `work/ye` (worktree `~/wt/ye`), HEAD = `9c04f1a`

Base: `stack/issue172-final` `9c04f1a` = dev `1ede72f` + PR180/182/183 stack.
(Re-run on the correct base; the previous `work/xe` round on `41d2a92` was on the
wrong base and its conclusions/measurements are discarded here.)

## 0. Base and transfer verification

Base check (run first, output verbatim):

```text
$ git log --oneline -1
9c04f1a revert(gemm): keep the 2026-09-18 GEMM cost table, measured worse at 120 workers
$ git merge-base --is-ancestor 1ede72f HEAD && echo "dev 1ede72f: IN"
dev 1ede72f: IN
$ git merge-base --is-ancestor a349311 HEAD && echo "PR178 a349311: IN"
PR178 a349311: IN
```

Both `IN` lines printed, so the worktree sits on the correct base.

Code shipped to gpu_node (`/data/ljy/ye-1790131551/src`) via rsync + sha256 manifest.
Verification (run verbatim on the remote scratch):

```text
$ ssh gpu_node "cd /data/ljy/ye-1790131551/src && sha256sum -c --quiet .scratch/tree.sha256 && \
    echo TREE_MATCH && cat .scratch/HEAD_SHA && grep -c cp.async models/workerop/qwen3_6_27b_dense/qkv_proj.cu"
TREE_MATCH
9c04f1a49ba9232f2ed2133bb2d033a5ebac8fab

4
```

`TREE_MATCH` confirms the remote tree is byte-identical to the local worktree, the
HEAD SHA matches `9c04f1a`, and the `cp.async` marker count is 4 (> 0), i.e. PR #178
is present in the tree actually being compiled.

---

## First item (A2): `ring_capacity` hardcode mirror contract

### Current state

The two sides are, at present, equal:

```text
include/core/shared/buffer_types.cuh:416:  static const uint32_t N_TRACE = 4096;
scripts/benchmark/prefill_core_profile.py:205:  ring_capacity = 4096  # include/core/shared/buffer_types.cuh::N_TRACE
```

`N_TRACE` is the single authoritative C++ constant (half of the `IssueTraceRing`
layout and the `% N_TRACE` wrap index in `scheduler_daemons.cu`). The Python
`ring_capacity` is a hardcoded mirror used by `_trace_dict` to decide whether the
ring wrapped. Nothing keeps them together, so a future `N_TRACE` bump silently
makes the Python "no wrap" conclusion wrong.

### New contract

`tests/ut/source_contracts/ring_capacity_contract.sh` greps both values and fails
on any mismatch (or if either value cannot be parsed). Wired in via:

- `Makefile`: new target `test-ring-capacity-contract` (added to `.PHONY`).
- `scripts/run_gates.sh`: added `test-ring-capacity-contract` to the `CONTRACTS`
  array so the gate runner always executes it.

### Proof the contract actually bites (RED -> RED -> GREEN)

Break the Python side (`4096 -> 4095`):

```text
$ bash tests/ut/source_contracts/ring_capacity_contract.sh
  N_TRACE (include/core/shared/buffer_types.cuh)          = 4096
  ring_capacity (scripts/benchmark/prefill_core_profile.py) = 4095
ring_capacity_contract: FAIL: N_TRACE=4096 != ring_capacity=4095
exit=1
```

Break the C++ side (`4096 -> 4095`, Python restored):

```text
$ bash tests/ut/source_contracts/ring_capacity_contract.sh
  N_TRACE (include/core/shared/buffer_types.cuh)          = 4095
  ring_capacity (scripts/benchmark/prefill_core_profile.py) = 4096
ring_capacity_contract: FAIL: N_TRACE=4095 != ring_capacity=4096
exit=1
```

Restore both sides:

```text
$ bash tests/ut/source_contracts/ring_capacity_contract.sh
  N_TRACE (include/core/shared/buffer_types.cuh)          = 4096
  ring_capacity (scripts/benchmark/prefill_core_profile.py) = 4096
ring_capacity_contract: OK

$ make test-ring-capacity-contract
bash tests/ut/source_contracts/ring_capacity_contract.sh
  N_TRACE (include/core/shared/buffer_types.cuh)          = 4096
  ring_capacity (scripts/benchmark/prefill_core_profile.py) = 4096
ring_capacity_contract: OK
```

The contract turns red when EITHER side is changed and green only when both agree.

---

## Second item (B4): `reduction_width` rule written twice

The RowReduce `reduction_width` rule lives independently in two places:

1. `TileChoiceFitsWorker` — `include/tapid/worker_op.cuh` (worker side, device path).
2. `ResolveStageShape` — `include/tapid/stage_tiling.cuh` (host side).

### Line-by-line comparison

`ResolveStageShape` (before):

```cpp
if (choice.tile_rows == 0u || choice.tile_cols == 0u ||
    (shape == StageShape::RowReduce &&
     ((reduction_width == 0u && choice.tile_cols != cols) ||
      (reduction_width != 0u &&
       ((reduction_width > cols && choice.tile_cols != cols) ||
        (reduction_width <= cols && choice.tile_cols % reduction_width != 0u))))) ||
    (shape == StageShape::Sequence && choice.tile_rows != rows)) {
    return out;
}
```

`TileChoiceFitsWorker` (before):

```cpp
if (desc.shape == StageShape::RowReduce) {
    if (desc.reduction_width == 0u) {
        if (choice.tile_cols != cols) return false;
    } else if (desc.reduction_width > cols) {
        // Reduced-size test fixtures may have a whole row narrower than
        // the production reduction unit; a full-width tile is still legal.
        if (choice.tile_cols != cols) return false;
    } else if (choice.tile_cols % desc.reduction_width != 0u) {
        return false;
    }
}
```

Both are strictly guarded by `shape == StageShape::RowReduce`, and both encode the
same decision. Written as a "reject" predicate over `(reduction_width, cols,
tile_cols)`, the two are:

| case | `ResolveStageShape` reject condition | `TileChoiceFitsWorker` reject condition |
| ---- | ------------------------------------- | --------------------------------------- |
| `reduction_width == 0`                          | `tile_cols != cols`      | `tile_cols != cols`             |
| `0 < reduction_width <= cols`                   | `tile_cols % reduction_width != 0` | `tile_cols % reduction_width != 0` |
| `reduction_width > cols`                        | `tile_cols != cols`      | `tile_cols != cols`             |

Equivalence argument: for `uint32_t`, `reduction_width == 0` / `0 < rw <= cols` /
`rw > cols` is an exhaustive and disjoint partition. In the `ResolveStageShape`
form, the outer `reduction_width == 0u` / `reduction_width != 0u` split, combined
with the inner `reduction_width > cols` / `reduction_width <= cols` split, yields
exactly those three rows. In the `TileChoiceFitsWorker` form, the `if / else if /
else` chain yields the same three rows. So the two are semantically equivalent:
there is no boundary difference.

Conclusion: **equivalent**, not a latent bug. Dedup is safe.

### Extracted shared predicate

New `__host__ __device__ constexpr` helper in `include/tapid/stage_tiling.cuh`
(`worker_op.cuh` already includes `stage_tiling.cuh`, so both call sites see it):

```cpp
__host__ __device__ constexpr bool ReductionWidthFits(
    uint32_t reduction_width, uint32_t cols, uint32_t tile_cols)
{
    if (reduction_width == 0u) return tile_cols == cols;
    if (reduction_width > cols) return tile_cols == cols;
    return tile_cols % reduction_width == 0u;
}
```

Both call sites now delegate to it:

```cpp
// ResolveStageShape
if (choice.tile_rows == 0u || choice.tile_cols == 0u ||
    (shape == StageShape::RowReduce &&
     !ReductionWidthFits(reduction_width, cols, choice.tile_cols)) ||
    (shape == StageShape::Sequence && choice.tile_rows != rows)) {
    return out;
}
```

```cpp
// TileChoiceFitsWorker
if (desc.shape == StageShape::RowReduce &&
    !ReductionWidthFits(desc.reduction_width, cols, choice.tile_cols)) {
    return false;
}
```

### Verification

Full compile of the four touched test targets plus a GPU gate run, all under one
`gpu run` reservation (arch `sm_89`, CUDA on `/usr/local/cuda/bin`):

```text
>>> BUILD                  exit=0   (all four binaries up to date after clean build)
>>> runtime_shape_test     exit=0   runtime_shape_test: 0 failure(s)
>>> graph_builder_test     exit=0   graph ABI and qwen capacity contracts: PASS
>>> graph_runtime_test     exit=0   graph_runtime_test: 8 passed, 0 failed
>>> group_runtime_test     exit=0   dynamic group runtime: 3 passed, 0 failed
>>> sdk-boundary-lint      exit=0   sdk boundary lint: OK
>>> test-core-model-boundary exit=0 core_model_boundary: OK
GPU_RUN_RESULT: PASS
```

`graph_runtime_test` full case list (GPU):

```text
graph_runtime_test
  [ok] frontier: a publish racing the last retire in its word stays visible
  [ok] transactional build + device envelope + inherited-width marking
  [ok] published header is self-consistent (2 nodes)
  [ok] reset / roots-after-headers / zero-job cascade / accounting
  [ok] unpublished graph and out-of-range pc are refused cleanly
  [ok] RetireJob exactly-once: completion / deps / successors / retire
  [ok] AcquireJob: 88-CTA exactly-once / frontier / work-first / ctx safety
  [ok] watchdog: progress / stall / leak / heartbeat / bounded sweep
graph_runtime_test: 8 passed, 0 failed
```

The `runtime_shape_test` output is 60/60 `[PASS]` lines and `0 failure(s)`; key
reduction-width cases all pass:

```text
  [PASS] descriptor reduction width admits aligned partial RowReduce tiles
  [PASS] descriptor reduction width rejects a partial reduction unit
  [PASS] legacy RowReduce descriptors remain full width
  [PASS] RowReduce rejects a partial-width choice
```

## Deliverables

- `tests/ut/source_contracts/ring_capacity_contract.sh` (new) — A2 mirror contract.
- `Makefile` — `test-ring-capacity-contract` target + `.PHONY` entry.
- `scripts/run_gates.sh` — `CONTRACTS` array entry.
- `include/tapid/stage_tiling.cuh` — added `ReductionWidthFits`; `ResolveStageShape`
  now calls it.
- `include/tapid/worker_op.cuh` — `TileChoiceFitsWorker` now calls the same
  predicate, removing the duplicated branch.