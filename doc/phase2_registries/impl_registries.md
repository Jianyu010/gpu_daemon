# Phase 2 — Registry Design

## Why a Switch Table Instead of Function Pointers

On GPUs, `__device__` function pointers are legal but carry hidden costs:
- Each indirect call prevents the compiler from inlining the kernel body.
- Warp divergence when different threads call different function pointers in the same
  warp forces serialization — even if all threads call the same function.
- The switch-based dispatch lets the compiler analyze all branches statically and apply
  inlining, register allocation, and predication across them.

`__forceinline__` on `WorkerDispatch` ensures the entire switch is inlined into
`PersistentCore`. At runtime with uniform `func_type` across a warp (typical: one
token batch → one job type), the switch collapses to a direct jump.

---

## Metadata Propagation Path

```
Host (DataFeeder / MoveIn)
  sets TokenInBuffer.func_type = FuncType::Gemm
  sets TokenInBuffer.directive_type = DirectiveType::Standard2D
       │
       ▼
JobIssuer (Block 0)
  InitOutBuffer():
    to->func_type      = ti->func_type       ← copy from input
    to->directive_type = ti->directive_type
  for each tile:
    j.func_type      = this_buffer_out->func_type
    j.directive_type = this_buffer_out->directive_type
    ControlDispatch(j.directive_type, tile, j)   ← fills tile bounds
    try_enqueue(j, ...)
       │
       ▼
Worker (Block 6+k)
  job = dequeue()
  WorkerDispatch(job.func_type, &job, expert_head, t)   ← executes kernel
```

`FuncType` flows from host intent all the way to the executing kernel without any
intermediate translation. This makes per-token kernel selection transparent.

---

## ControlDispatch

The JobIssuer-side dispatch fills tile coordinate fields into the `Job` struct based
on the tiling strategy:

```cpp
__device__ __forceinline__ void ControlDispatch(
    DirectiveType dt, Tile& tile, Job& j)
{
    switch (dt) {
        case DirectiveType::Standard2D:
            j.output_row_beg = tile.row_start;
            j.output_col_beg = tile.col_start;
            j.output_row_end = tile.row_end;
            j.output_col_end = tile.col_end;
            break;
        case DirectiveType::SplitK:
            // Phase 3: K-dimension tiling will set K-stride fields here
            break;
    }
}
```

Adding a new directive type: add enumerator to `DirectiveType`, add case to
`ControlDispatch`, add corresponding tile decode logic to `JobDecoder` variant.

---

## REGISTER_WORKER / REGISTER_CONTROL Macros

Currently defined as no-ops:

```cpp
#define REGISTER_WORKER(ft, fn)   // expands to a case in WorkerDispatch
#define REGISTER_CONTROL(dt, fn)  // expands to a case in ControlDispatch
```

These are placeholders for a future macro-expansion approach where the switch cases
are generated from registration calls scattered across kernel implementation files.
For now, cases are added manually to `WorkerDispatch` / `ControlDispatch`.

The macro approach would look like (not yet implemented):

```cpp
// In src/kernels/gemm.cu:
REGISTER_WORKER(FuncType::Gemm, Gemm);

// Expands in func_registry.cuh via X-macro table to:
case FuncType::Gemm: return Gemm(job, expert_head, t);
```

This is deferred until the kernel library grows large enough to justify the complexity.

---

## WorkerDispatch Return Value

`WorkerDispatch` returns `bool` — `true` if the kernel completed normally, `false` for
unknown `FuncType`. Workers currently ignore the return value (the `default: return false`
path is a safety net). Future: on `false`, worker could write an error to a worker
status board (`wsb`) for host diagnosis.
