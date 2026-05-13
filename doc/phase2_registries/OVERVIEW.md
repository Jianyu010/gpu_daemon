# Phase 2 — Function & Control Registries

## Goal

Replace every hardcoded kernel call site with a dispatch table keyed by metadata fields
on the `Job` struct. Workers call `WorkerDispatch(job.func_type, ...)` and the JobIssuer
calls `ControlDispatch(job.directive_type, ...)`. Adding a new kernel type requires only
extending the enum and adding a case — no changes to daemon or worker loop logic.

## Status: COMPLETE

---

## Delivered Components

### New Enums (in `buffer_types.cuh`)

```cpp
enum class FuncType : uint8_t {
    MatrixSum,  // element-wise A + B
    Gemm,       // tiled matrix multiply
    Softmax,    // row-wise softmax
    ReLU,       // element-wise max(0, x)
    GELU,       // GELU (tanh approx)
    SiLU,       // x * sigmoid(x)
};

enum class DirectiveType : uint8_t {
    Standard2D,  // current 2-D ROW×COL tiling
    SplitK,      // K-dimension tiling (reserved for Phase 3)
};
```

### `func_registry.cuh` — Worker Dispatch

```cpp
__device__ __forceinline__ bool WorkerDispatch(
    FuncType ft, Job* job, float* expert_head, const ThreadLayout& t)
{
    switch (ft) {
        case FuncType::MatrixSum: return MatrixSum(job, expert_head, t);
        case FuncType::Gemm:      return Gemm(job, expert_head, t);
        case FuncType::Softmax:   return Softmax(job, expert_head, t);
        case FuncType::ReLU:      return ReLU(job, expert_head, t);
        case FuncType::GELU:      return GELU(job, expert_head, t);
        case FuncType::SiLU:      return SiLU(job, expert_head, t);
        default:                  return false;
    }
}
#define REGISTER_WORKER(ft, fn)  // placeholder — expands to a case in WorkerDispatch
```

### `control_registry.cuh` — Issuer Dispatch

```cpp
__device__ __forceinline__ void ControlDispatch(
    DirectiveType dt, Tile& tile, Job& j) { /* switch on dt */ }

#define REGISTER_CONTROL(dt, fn)  // placeholder — expands to a case in ControlDispatch
```

### Struct Changes

`FuncType func_type` and `DirectiveType directive_type` added to:
- `TokenInBuffer` (set by host when feeding token; carries intent through to workers)
- `TokenOutBuffer` (copied from input by `InitOutBuffer` in JobIssuer)
- `Job` (copied from TokenOutBuffer by JobIssuer before enqueue)

---

## How to Add a New Kernel

1. Add enumerator to `FuncType` in `buffer_types.cuh`
2. Implement kernel in `src/kernels/my_kernel.cu`, declare in `include/kernels/my_kernel.cuh`
3. Add `#include "kernels/my_kernel.cuh"` to `func_registry.cuh`
4. Add `case FuncType::MyKernel: return MyKernel(job, expert_head, t);` to `WorkerDispatch`
5. Recompile

No changes needed to `workers.cu`, daemon blocks, or the host.

---

## Delta from Roadmap v0

Roadmap v0 specified FuncTypes: `Gemm, LayerNorm, Softmax, Copy, Rebalance`.
Actual implementation has: `MatrixSum, Gemm, Softmax, ReLU, GELU, SiLU`.

Rationale: `MatrixSum` replaces `Copy` as the simpler baseline test kernel.
`ReLU/GELU/SiLU` cover transformer activation functions more completely than `Rebalance`
(which is a coordination action, not a compute kernel, and belongs in Phase 4 events).
`LayerNorm` is deferred — it requires mean/variance reductions across the tile, adding
complexity best tackled when the pipeline stage model (Phase 3) is in place.

## Files

```
include/buffer_types.cuh      — FuncType, DirectiveType enums; fields on Job/TokenInBuffer/TokenOutBuffer
include/func_registry.cuh     — WorkerDispatch, REGISTER_WORKER
include/control_registry.cuh  — ControlDispatch, REGISTER_CONTROL
include/kernels/activations.cuh
src/kernels/activations.cu    — ReLU, GELU, SiLU
src/kernels/gemm.cu           — Gemm
src/kernels/softmax.cu        — Softmax
src/kernels/matrix_sum.cu     — MatrixSum
```
