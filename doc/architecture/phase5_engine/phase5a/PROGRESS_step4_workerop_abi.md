# Phase 5a · Step 4 — WorkerOp ABI (progress)

**Status: NOT STARTED.** Design: [DESIGN_step4_workerop_abi.md](DESIGN_step4_workerop_abi.md).
**Blocked on:** Steps 1, 3. **First client:** `ExpertFFN` (cores already verified).

## Task checklist

### A. ABI header
- [ ] `include/kernels/tapid_kernel.cuh`: `TileCtx`, `KernelDescriptor`, `WorkerBody` sig, `REGISTER_TAPID_KERNEL`.
- [ ] Decide D4.2 (weight-offset rule), D4.3 (TileCtx representation).

### B. FFN as first client
- [ ] `GateUpSwiGLUBody` + `GATEUP_DESC` (n_inputs=1, n_weights=2, produces RowStripe).
- [ ] `DownBody` + `DOWN_DESC` (n_inputs=1, n_weights=1 at offset 2*K*N).
- [ ] Bodies wrap existing `GateUpSwiGLUTile`/`DownTile` cores.

### C. Scheduler reads descriptor
- [ ] `InitScoreboard` sizes per-stage dims via `dim_rule` (drop hardcoded `EXPERT_DIM`).
- [ ] Scoreboard col arrays sized from runtime dims (`buffer_types.cuh`).
- [ ] `BuildTileCtx(job, sb)` resolves in/weight ptrs + K/N + points `ctx.out()` per `out_mode`.
- [ ] Per-stage weight offset via `n_weights` + stride convention.
- [ ] Tier-1 dispatch `switch` behind the ABI.

### C2. Wrapper I/O split (D2)
- [ ] Remove output-write from the compute bodies (cores write `ctx.out()`, not a fixed `job->output`).
- [ ] `resolve_in` modes (`None | RoutedExpert | RoutingTable`) generalizing `FindExpertById`.
- [ ] `route_out`: `WriteLocal` (this step); `WriteRemote`/`scatter_rows` stubs deferred to Steps 7/8.
- [ ] Confirm static local/remote = body's direct write (no extra copy); only `LocalScatter` (local-regroup) scratch+scatter. (D4.4)

### D. Tests
- [ ] `tests/workerop_test.cu` — FFN-via-ABI vs `ffn_reference.py` (F32 tol).
- [ ] Non-square shape 2048→1408→2048 end-to-end.
- [ ] Weight-selection assertions (2-weight gate/up, 1-weight down @ offset).
- [ ] Regression: single-weight `Gemm` via ABI.
- [ ] `Makefile` target `workerop-test`.

### E. Verify on node
- [ ] `make workerop-test ARCH=sm_89 && ./build/workerop_test` → PASS.
- [ ] Record commit + node result.

## Decisions log
- (pending) D4.1 (Tier-2 timing — defer), D4.2, D4.3.

## Notes
- This step is the payoff for the `expert_ffn` cores: they slot in as bodies. If the ABI forces a
  core rewrite, the ctx/descriptor is wrong — fix the ABI, not the core.
- Keep bodies free of scheduler headers (the boundary is the point).
