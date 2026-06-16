# Phase 5a · Step 3 — SOP (per-class procedure) (progress)

**Status: NOT STARTED.** Design: [DESIGN_step3_sop.md](DESIGN_step3_sop.md).
**Blocked on:** Steps 1, 2.

## Task checklist

### A. Types + registry
- [ ] `SOP` struct + `WeightBindKind` in `buffer_types.cuh`.
- [ ] SOP registry table + `__device__ SopFor(BlockClass)` in `func_registry.cuh`.
- [ ] Migrate today's global `PipelineDescriptor` into the `Legacy`-class SOP.
- [ ] Decide D3.1 (static vs host-loadable registry).

### B. JobIssuer
- [ ] Replace global snapshot read with `SopFor(class)`.
- [ ] `InitScoreboard` driven by the selected SOP's per-stage stages/tiling.
- [ ] Confirm scratch stays in `ibuf` (no pool block for intermediates).

### C. Host load path
- [ ] Command to register/load SOPs (if host-loadable per D3.1).

### D. Tests
- [ ] `tests/sop_test.cu` — SOP_A (1-stage) + SOP_B (2-stage RowStripe); class→SOP selection; both correct.
- [ ] Scratch-isolation assertion (intermediate never claims a pool block).
- [ ] Regression: Legacy SOP green.
- [ ] `Makefile` target `sop-test`.

### E. Verify on node
- [ ] `make sop-test ARCH=sm_89 && ./build/sop_test` → PASS.
- [ ] Record commit + node result.

## Decisions log
- (pending) D3.1, D3.2 (→Step4), D3.3 (→Step4).

## Notes
- Stages still name a bare `FuncType` here; Step 4 upgrades that to a registered WorkerOp with a
  declared `dim_rule`/`n_weights`. Don't hardcode dims in the SOP beyond batch shape.
