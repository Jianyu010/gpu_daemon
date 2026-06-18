# Phase 5a · Step 3 — SOP (per-class procedure) (progress)

**Status: NOT STARTED.** Design: [DESIGN_step3_sop.md](DESIGN_step3_sop.md).
**Blocked on:** Steps 1, 2.

## Task checklist

### A. Types + registry
- [ ] `SOP` struct (§2): stage list, `n_pingpong`, `n_pinned`, `FetchRule`, `FanoutRule`, `WeightSource`.
- [ ] `FetchRule {Single, GatherByExpertWindow}` + `FanoutRule {SingleSink, BulkByDevice, LocalScatter}` (selects wrapper out_mode, Step 4) + `WeightSource {None, RoutedExpert, SharedExpert}` enums.
- [ ] **Remove `WeightBindKind`** — replaced by `WeightSource` (SOP) + op `n_weights` (Step 4). (resolves D3.2)
- [ ] SOP registry table (size `MAX_BLOCK_CLASS`) + `__device__ SopFor(BlockClass)` in `func_registry.cuh`.
- [ ] Migrate today's global `PipelineDescriptor` into the `Legacy`-class SOP.
- [ ] Decide D3.1 (static vs host-loadable registry).

### B. JobIssuer — uniform path
- [ ] Replace global snapshot read with `SopFor(class)`.
- [ ] **All-or-nothing block-set claim** at issue: `n_pingpong` scratch + `n_pinned` + sink(s); release+retry on partial.
- [ ] Ping-pong = modulo over **claimed scratch** (`claimed_scratch[stage % n_pingpong]`, replaces `ibuf[stage%3]`).
- [ ] PINNED = held source (residual); recycle only after consuming stage.
- [ ] `fetch(SOP.fetch)` hook — `Single` impl now; `GatherByExpertWindow` stub → Step 8.
- [ ] `fanout(SOP.fanout)` → stamps job `out_mode` — `SingleSink`/`WriteLocal` impl now; `BulkByDevice`/`LocalScatter` stub → Steps 4/8.
- [ ] `InitScoreboard` driven by the selected SOP.

### C. Host load path
- [ ] Command to register/load SOPs (if host-loadable per D3.1).

### D. Tests
- [ ] `tests/sop_test.cu` — SOP_A (1-stage, Single/SingleSink) + SOP_B (2-stage RowStripe, 1 ping-pong); class→SOP selection; both correct.
- [ ] Scratch isolation: SOP_B intermediate is a **claimed** scratch block; two concurrent SOP_B batches don't collide.
- [ ] PINNED: source held across stages (mini-residual), recycled only after consumer.
- [ ] Regression: Legacy SOP green.
- [ ] `Makefile` target `sop-test`.

### E. Verify on node
- [ ] `make sop-test ARCH=sm_89 && ./build/sop_test` → PASS.
- [ ] Record commit + node result.

## Decisions log
- **D3.2 resolved** — `WeightSource` (SOP, whose weights) vs op `n_weights` (how many/where); `WeightBindKind` removed.
- D3.1 (registry static vs host-loadable) — lean host-loadable.
- D3.3 (tiling split SOP vs `dim_rule`) — finalize with Step 4.
- D3.4 (fetch/fanout enums vs fn-ptr) — enums for 5a.
- D3.5 (Gather window owner) — JobIssuer fetch step; body lands Step 8.

## Notes
- **`n_in`/`n_out` are NOT fixed integers** (decided 2026-06-16): gather fan-in / dispatch fan-out are
  data-dependent. Declared as `FetchRule`/`FanoutRule` strategies; counts come from batch metadata
  (pool scan / histogram) at issue. Dispatch fan-out is wrapper-side `BulkByDevice`: normal issued
  tiles, then ≤ `N_DEVICES` bulk `WriteRemote` sends at output time; it is not SOP-level N-job fan-out.
- **Scratch merged into the pool** (Step 1): the old "scratch stays in `ibuf`" task is gone — scratch
  is a claimed DataBlock role. Stages still name a bare `FuncType`; Step 4 attaches a descriptor to
  the same value (no field change). Don't hardcode dims in the SOP beyond batch shape.
