# Phase 5a · Step 4 — WorkerOp ABI (progress)

**Status (2026-07-03): NOT STARTED.** Design: [DESIGN_step4_workerop_abi.md](DESIGN_step4_workerop_abi.md).
Implementation notes: [IMPLEMENT_step4_workerop_abi.md](IMPLEMENT_step4_workerop_abi.md).
**Blocked on:** Steps 1, 3. **First client:** `ExpertFFN` (cores already verified).

## Current code audit (2026-07-03)

- [x] Worker loop and completion accounting exist in `src/workers.cu`.
- [x] Per-stage completion counters are already updated in `MarkJobFinished`.
- [ ] Worker still performs semantic expert lookup through `FindExpertById`; Step 3/4 must move that to
      `JobDecoder` + pre-stamped operands.
- [ ] `WorkerDispatch` is still a direct legacy switch in `include/func_registry.cuh`; no descriptor table
      or unavailable WorkerOP sentinel exists.
- [ ] No `TileCtx`, `KernelDescriptor`, `BuildTileCtx`, or `REGISTER_WORKER_OP` code exists.
- [ ] Kernel bodies still write through legacy job/output pointers, not `ctx.out()` / TileCtx helpers.

## Task checklist

### A. ABI header
- [ ] `include/kernels/worker_op.cuh`: `TileCtx`, `KernelDescriptor`, `WorkerBody` sig, `REGISTER_WORKER_OP`.
- [ ] Missing descriptor/body lookup is explicit; unavailable WorkerOP is distinguishable from a valid fallback.
- [ ] Implement resolved descriptor/`TileCtx` conventions from DESIGN §4.

### B. FFN as first client
- [ ] `GateUpSwiGLUBody` + `GATEUP_DESC` (n_inputs=1, n_weights=2, produces RowStripe).
- [ ] `DownBody` + `DOWN_DESC` (n_inputs=1, n_weights=1 at offset 2*K*N).
- [ ] Bodies wrap existing `GateUpSwiGLUTile`/`DownTile` cores.

### C. Scheduler reads descriptor
- [ ] `InitScoreboard` sizes per-stage dims via `dim_rule` (drop hardcoded `EXPERT_DIM`).
- [ ] Scoreboard col arrays sized from runtime dims (`buffer_types.cuh`).
- [ ] `BuildTileCtx(job, sb)` reads JobDecoder-stamped input/weight pointers + output target, sets K/N,
      and materializes `ctx.out()`; it decodes no addresses and claims no blocks.
- [ ] Per-stage weight offset via `n_weights` + stride convention.
- [ ] Tier-1 dispatch `switch` behind the ABI.

### C2. Wrapper I/O split (D2)
- [ ] Remove output-write from the compute bodies (cores write `ctx.out()`, not a fixed `job->output`).
- [ ] Workers report WorkerOP-not-available as an error and do not mark the tile complete as successful.
- [ ] **Remove worker-side `resolve_in` entirely:** input/weight resolution and output-target selection are
      Step-3 `JobDecoder` work; `FindExpertById` moves there.
- [ ] `out_mode` writer port: `WriteLocal` (this step); `WriteRemote`/`LocalScatter` transport stubs
      deferred to Step-5 channel + 5b dispatch work.
- [ ] Wrapper is same-CTA ABI code, not a post-body copy phase: `BuildTileCtx` resolves pre-stamped refs
      before body; body performs all payload stores through TileCtx pointers/helpers; worker only records
      completion afterward.
- [ ] Add TileCtx helpers: `ctx.out()`, `ctx.emit_row(dst_ref,row,DestRoute)`,
      `ctx.out_ref_for_device(dev)`, `ctx.set_route(row,DestRoute)`, and `ctx.route(in_idx,row)`.
- [ ] Keep reservation strategy out of WorkerOP: SOP/JobIssuer/JobDecoder own destination block claims
      (MoE `BulkByDevice` = one reception block per **used** destination device today; future SOPs may
      declare finer strategies).
- [ ] Confirm static local/remote = body's direct write (no extra copy); local re-batch/regroup uses
      explicit output target descriptors and writes directly into reserved local sink rows via TileCtx
      emission helpers. (D4.4)
- [ ] SMEM may be used inside a kernel body for epilogue/coalescing, but never as a body-to-wrapper handoff
      medium; genuine handoff to host/message fabric uses HBM staging or `JobHandlerMode::HOST`.

### D. Tests
- [ ] `tests/workerop_test.cu` — FFN-via-ABI vs `ffn_reference.py` (F32 tol).
- [ ] Non-square shape 2048→1408→2048 end-to-end.
- [ ] Weight-selection assertions (2-weight gate/up, 1-weight down @ offset).
- [ ] Unavailable-WorkerOP test: unregistered `FuncType` reports the error and is not counted as successful.
- [ ] Regression: single-weight `Gemm` via ABI.
- [ ] `Makefile` target `workerop-test`.

### E. Verify on node
- [ ] `make workerop-test ARCH=sm_89 && ./build/workerop_test` → PASS.
- [ ] Record commit + node result.

## Decisions log
- D4.1 (Tier-2 timing) deferred as an optimization timing decision.
- D4.2 resolved: weight offsets are SOP/JobDecoder realization choices behind descriptor counts.
- D4.3 resolved: start with a plain inlined `TileCtx` struct of pre-resolved pointers/targets.
- D4.4 resolved: no generic scratch+scatter path; re-batch/regroup writes to explicit reserved sinks.

## Notes
- This step is the payoff for the `expert_ffn` cores: they slot in as bodies. If the ABI forces a
  core rewrite, the ctx/descriptor is wrong — fix the ABI, not the core.
- Keep bodies free of scheduler headers (the boundary is the point).
