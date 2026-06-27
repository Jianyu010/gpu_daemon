# Phase 5a · Step 6 — TAPID SDK (developer registration)

**Depends on:** Steps 3 (SOP), 4 (WorkerOp), 5 (CoordOp) — the three registries this step turns from
**Tier-1 tables** into a **drop-in, macro-registered, header-isolated SDK**. **Status:** not started.

This is the deliverable that makes "**develop around TAPID, not inside it**" literally true: a
developer adds an op (compute, scheduling, or coordination) by authoring a `.cu` against published
SDK headers + one `REGISTER_*` line, then **recompiling** — and **never editing a TAPID core file**
(no daemon, no switch, no central manifest). The CUDA analogy: you write a kernel + a launch graph;
you never edit the driver.

## 1. Scope

Steps 3/4/5 each ship a **Tier-1 table** populated by hand behind the wrapper boundary. Step 6
replaces hand-population with a **Tier-2 registration mechanism** shared by all three planes, and
carves the **SDK header surface** that hides the cores.

### In scope
- **`REGISTER_*` macros** for all three registries, each expanding to (a) a `__device__` function-ptr
  symbol bound to the author's function, and (b) a **host-side static registrar** record
  `{id, symbol, descriptor}`.
- **`InitRegistries()`** — host, once, pre-launch: walks the registrars, fetches each device address
  via `cudaMemcpyFromSymbol`, fills the device tables (`g_worker_ops`, `g_sops`, `g_coord_ops`,
  `g_coord_triggers`), uploads. No central file lists the ops — each registrar lives in the author's
  own TU (RDC device-link already on, [Makefile:12](../../../../Makefile)).
- **SDK header carve-out** — the only headers a developer includes:

  | Header | Exposes |
  |---|---|
  | `tapid/worker_op.cuh` | `TileCtx`, `KernelDescriptor`, `WorkerBody` sig, `REGISTER_WORKER_OP` |
  | `tapid/sop.cuh` | `IssueCtx` (source block, sink claim, scoreboard-init, dep-declare, queue handles), `REGISTER_SOP` |
  | `tapid/coord_op.cuh` | `CoordOp`, `CoordTrigger`, `CoordRequest/Grant`, `RequesterCooldownState`, `REGISTER_COORD_OP`, `REGISTER_COORD_TRIGGER` |
  | `tapid/pipeline.cuh` | host-side Pipeline-graph builder (data, not code) |

- **Boundary discipline** — SDK headers expose **opaque Ctx accessors + descriptors + register
  macros** only. Cores (`scheduler_daemons.cuh`, `coordinate_daemons.cuh`, queues, scoreboard, pool)
  stay private. A developer TU that `#include`s a core header is a layering violation (lint/CI check).
- Convert the Step 3/4/5 Tier-1 tables to the macro path; the **in-tree ops re-register through the
  same macros** (dogfood — the SDK's first clients are TAPID's own ops).

### Out of scope
- New ops/models (those are *uses* of the SDK — 5b authors RMSNorm/Router/Attention against it).
- Hot-reload / runtime `.so` loading — **impossible on-device** (a `__device__` fn must be linked into
  the megakernel binary). Recompile is the floor; the SDK removes only the *core-edit*, not the rebuild.
- The Pipeline-graph *loader command* exists already (Step 2 host command); Step 6 only adds the
  builder ergonomics.

## 2. The registration mechanism

```cpp
// author's TU — includes ONLY tapid/worker_op.cuh
__device__ bool MyGemmBody(TileCtx& ctx) { /* pure compute */ ... }
REGISTER_WORKER_OP(MyGemm, MyGemmBody, MY_GEMM_DESC);   // ← one line, no core edit
```

`REGISTER_WORKER_OP(id, fn, desc)` expands to:
```cpp
__device__ WorkerFn _tapid_p_##id = fn;                  // device symbol holding fn's address
static TapidRegistrar _tapid_reg_##id{ OpId::id, "_tapid_p_" #id, &desc, Plane::Worker };
```
At startup:
```
InitRegistries():
  for r in registrars:                       // host static-init collected them across all TUs
     cudaMemcpyFromSymbol(&devfn, r.symbol)   // resolve the device fn-ptr
     table[r.plane][r.id] = { devfn, r.desc } // fill g_worker_ops / g_sops / g_coord_ops
  upload tables (device globals already in place)
```

Daemons then index `g_*[id]` — the **Tier-2 fn-ptr call** replaces the Tier-1 `switch`. Indirect-call
cost: negligible (GEMM bodies dwarf the call; coord callbacks are cold). `REGISTER_SOP`,
`REGISTER_COORD_OP`, `REGISTER_COORD_TRIGGER` follow the identical pattern, differing only in
`Plane` + signature.

## 3. The full developer surface (after Step 6)

| To add… | Author writes | Recompile? | Touches a core? |
|---|---|---|---|
| a compute op | `body(TileCtx)` + `REGISTER_WORKER_OP` | yes | **no** |
| a scheduling op | `issue(IssueCtx)` + `REGISTER_SOP` (paired by id) | yes | **no** |
| a coordination protocol | `CoordOp` bundle + `REGISTER_COORD_OP` (+ trigger) | yes | **no** |
| a model | a Pipeline program (`tapid/pipeline.cuh`) | **no** (data, host-loaded) | **no** |

**Three register macros + one data-loaded graph = the entire TAPID developer API. All cores frozen.**

## 4. Files touched

| File | Change |
|------|--------|
| `include/tapid/worker_op.cuh` (new) | carve `TileCtx`/`KernelDescriptor`/`REGISTER_WORKER_OP` out of the Step-4 header |
| `include/tapid/sop.cuh` (new) | `IssueCtx` + `REGISTER_SOP` |
| `include/tapid/coord_op.cuh` (new) | `CoordOp`/`CoordTrigger` + `REGISTER_COORD_OP`/`REGISTER_COORD_TRIGGER` |
| `include/tapid/pipeline.cuh` (new) | host Pipeline-graph builder |
| `include/tapid/registry.cuh` (new) | `TapidRegistrar`, `Plane`, `InitRegistries()`, the macro internals |
| `src/tapid/registry.cu` (new) | `InitRegistries` host impl (`cudaMemcpyFromSymbol` collect → upload) |
| `include/func_registry.cuh` | Tier-1 `switch` → Tier-2 table call (the data plane) |
| `src/coordinate_daemons.cu` | Step-5 tables populated via macros instead of by hand |
| in-tree op `.cu` files | re-register through the macros (dogfood) |
| CI/lint | reject developer-TU `#include` of core headers |

## 5. Test gate

- **Drop-in op (the headline test)** — add a new compute op in a **brand-new `.cu`** that includes
  **only** `tapid/worker_op.cuh` + one `REGISTER_WORKER_OP`; with **zero edits to any existing file**,
  it links and a Pipeline that references it runs and produces correct output.
- **Drop-in coordination** — same, a new `CoordType` via `tapid/coord_op.cuh` only: post→grant→
  finalize flows with no daemon edit.
- **Boundary lint** — a developer TU that includes a core header fails CI.
- **Dogfood regression** — the in-tree FFN (`GateUpSwiGLU`/`Down`) + `ExpertShare` re-registered
  through the macros pass their Step-4 / Step-5 gates unchanged.

`make sdk-test ARCH=sm_89 && ./build/sdk_test` → PASS.

## 6. Open questions

- **D6.1 — Tier-2 timing.** Mirrors D4.1: flip data plane to fn-ptr table here, or stay Tier-1 until
  ≥3 ops? *Lean: this step IS the flip — it's the point of the SDK; measure indirect-call cost on the
  node when it lands.*
- **D6.2 — descriptor linkage.** Host registrar needs the descriptor at host-init; descriptors are
  device-const. Copy host-side mirror, or `cudaMemcpyFromSymbol` the descriptor too? *Lean: keep a
  host-readable mirror in the registrar; upload alongside the fn-ptr.*
- **D6.3 — id allocation.** `OpId`/`CoordType` are still shared enums (the "syscall number" — a new
  op needs a new id). Central enum edit = the one unavoidable shared touch. Accept, or a string-hash
  id space? *Lean: accept the enum; it is vocabulary, not core logic.*
- **D6.4 — multi-GPU symbol resolution.** `cudaMemcpyFromSymbol` per device at init across the EP
  group. *Lean: per-device init loop; confirm on the 2-device node.*
