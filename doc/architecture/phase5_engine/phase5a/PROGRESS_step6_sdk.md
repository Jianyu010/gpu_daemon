# Phase 5a · Step 6 — TAPID SDK (progress)

**Status: NOT STARTED.** Design: [DESIGN_step6_sdk.md](DESIGN_step6_sdk.md).
**Blocked on:** Steps 3 (SOP), 4 (WorkerOp), 5 (CoordOp) — the three registries this turns drop-in.

## Task checklist

### A. SDK headers (carve-out — cores stay private)
- [ ] `include/tapid/worker_op.cuh` — `TileCtx`, `KernelDescriptor`, `WorkerBody`, `REGISTER_WORKER_OP`.
- [ ] `include/tapid/sop.cuh` — `IssueCtx`, dep enums, `REGISTER_SOP`.
- [ ] `include/tapid/coord_op.cuh` — `CoordOp`, `CoordTrigger`, request/grant types, `REGISTER_COORD_OP`/`REGISTER_COORD_TRIGGER`.
- [ ] `include/tapid/pipeline.cuh` — host Pipeline-graph builder.

### B. Registration mechanism
- [ ] `include/tapid/registry.cuh` — `TapidRegistrar`, `Plane`, macro internals (`__device__` fn-ptr symbol + host registrar).
- [ ] `src/tapid/registry.cu` — `InitRegistries()` host: walk registrars, `cudaMemcpyFromSymbol` each fn-ptr, fill `g_worker_ops`/`g_sops`/`g_coord_ops`/`g_coord_triggers`, upload.
- [ ] Descriptor host-mirror upload (D6.2).
- [ ] Multi-GPU: per-device symbol resolution across the EP group (D6.4).

### C. Tier-1 → Tier-2 conversion (dogfood)
- [ ] `include/func_registry.cuh`: data-plane `switch` → table call.
- [ ] `src/coordinate_daemons.cu`: Step-5 tables populated via macros.
- [ ] In-tree ops (FFN bodies, `ExpertShare`) re-register through the macros.

### D. Boundary discipline
- [ ] CI/lint: a developer TU that `#include`s a core header (`scheduler_daemons.cuh`/`coordinate_daemons.cuh`/...) fails.

### E. Tests
- [ ] `tests/sdk_test.cu` — **drop-in op** in a brand-new `.cu` (only SDK headers + one `REGISTER_*`), zero edits elsewhere, links + runs.
- [ ] Drop-in `CoordType` via `tapid/coord_op.cuh` only.
- [ ] Boundary-lint negative test (core-header include fails CI).
- [ ] Dogfood regression: FFN + `ExpertShare` via macros pass their Step-4 / Step-5 gates.
- [ ] `Makefile` target `sdk-test`.

### F. Verify on node
- [ ] `make sdk-test ARCH=sm_89 && ./build/sdk_test` → PASS.
- [ ] Measure Tier-2 indirect-call cost vs Tier-1 (D6.1); record commit + node result.

## Decisions log
- (pending) D6.1 (Tier-2 timing — this step IS the flip), D6.2 (descriptor linkage — host mirror),
  D6.3 (id allocation — accept the shared enum), D6.4 (multi-GPU symbol resolution).

## Notes
- This is the "develop around TAPID" payoff: 3 register macros + 1 host-loaded Pipeline program = the
  whole developer API; recompile is the floor (on-device `__device__` fns must link in — no runtime `.so`).
- Cores frozen behind opaque Ctx accessors; the boundary-lint test is what *enforces* "no core edits."
