# Phase 2 Progress

**Status: COMPLETE**

---

## Checklist

### Enums & Struct Changes
- [x] `FuncType` enum in `buffer_types.cuh` (MatrixSum, Gemm, Softmax, ReLU, GELU, SiLU)
- [x] `DirectiveType` enum in `buffer_types.cuh` (Standard2D, SplitK reserved)
- [x] `FuncType func_type` field on `TokenInBuffer`
- [x] `FuncType func_type` field on `TokenOutBuffer`
- [x] `DirectiveType directive_type` field on `TokenInBuffer`
- [x] `DirectiveType directive_type` field on `TokenOutBuffer`
- [x] `FuncType func_type` field on `Job`
- [x] `DirectiveType directive_type` field on `Job`

### func_registry.cuh
- [x] `WorkerDispatch(FuncType, Job*, float*, ThreadLayout)` with full switch
- [x] Cases: MatrixSum, Gemm, Softmax, ReLU, GELU, SiLU, default(false)
- [x] `REGISTER_WORKER` macro placeholder
- [x] Include chain: buffer_types → auxiliary → kernels/*

### control_registry.cuh
- [x] `ControlDispatch(DirectiveType, Tile&, Job&)` with Standard2D case
- [x] `REGISTER_CONTROL` macro placeholder

### Workers Integration
- [x] `workers.cu`: `WorkerDispatch(s_j.func_type, &s_j, expert_head, t)` — hardcoded `GEMMCompute` removed
- [x] `scheduler_daemons.cu`: `ControlDispatch(j.directive_type, tile, j)` in JobIssuer tile loop

### Metadata Propagation
- [x] `InitOutBuffer` copies `func_type` and `directive_type` from `TokenInBuffer` to `TokenOutBuffer`
- [x] JobIssuer sets `j.func_type` and `j.directive_type` from `this_buffer_out` before enqueue
- [x] Host `DataFeeder`/`MoveIn` sets `func_type` on `TokenInBuffer` when feeding

### Kernel Implementations
- [x] `MatrixSum` — element-wise A + B (was the original hardcoded kernel)
- [x] `Gemm` — tiled matrix multiply (existing, now dispatched)
- [x] `Softmax` — row-wise softmax (existing, now dispatched)
- [x] `ReLU` — element-wise activation (new)
- [x] `GELU` — element-wise activation (new)
- [x] `SiLU` — element-wise activation (new)

### Deferred
- [ ] `LayerNorm` — requires tile-level reduction; defer to Phase 3 (pipeline stage model)
- [ ] `Rebalance` as FuncType — coordination action; defer to Phase 4 (event system)
- [ ] `SplitK` directive — K-dimension tiling; defer to Phase 3
- [ ] `REGISTER_WORKER` / `REGISTER_CONTROL` real macro expansion — defer until kernel library is large
