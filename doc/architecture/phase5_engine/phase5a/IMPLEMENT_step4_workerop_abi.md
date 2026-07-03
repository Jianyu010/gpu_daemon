# Phase 5a · Step 4 — WorkerOp ABI implementation notes

**Design:** [DESIGN_step4_workerop_abi.md](DESIGN_step4_workerop_abi.md).
**Progress:** [PROGRESS_step4_workerop_abi.md](PROGRESS_step4_workerop_abi.md).

This file is the mutable implementation guide for Step 4. Keep architectural decisions in the design
doc; keep codebase cross-checks, file-level edits, implementation-only failure behavior, and test
commands here. Short architectural correspondence is included so an implementer can verify each code
change against the design.

**OVERVIEW.md is the architectural source of truth.** Naming/structure changes forced by implementation
reality update *these step docs*; reconciling OVERVIEW itself is a separate later doc-sync pass.

> **Status (2026-07-03): Step-4 ABI skeleton source-landed during Step 3; full Step 4 not started.** The
> landed slice is deliberately small: public `include/tapid/worker_op.cuh`, `TileCtx`, `KernelDescriptor`,
> `BuildTileCtx`, `REGISTER_WORKER_OP`, a Tier-2 fallback table, and descriptor-guarded skip of
> worker-side expert lookup for `n_weights == 0` bodies. The first full Step-4 client is still the fused
> 2-stage `ExpertFFN` path (`GateUpSwiGLU` then `Down`) driven through real descriptor dim rules and
> pre-stamped weights.

## 0. Current code audit (2026-07-03)

- `src/workers.cu` still calls `FindExpertById` inside `PersistentCore` for legacy/weighted ops, then calls
  `WorkerDispatch(s_j.func_type, &s_j, expert_head, t)`. The Step-3 slice only skips that lookup when the
  registered `KernelDescriptor` exists and declares `n_weights == 0`; full Step 4 must remove semantic
  weight lookup from the worker.
- `include/func_registry.cuh` keeps the direct Tier-1 `switch(FuncType)` over legacy kernel signatures, but
  now has a Tier-2 fallback through `WorkerBodyFor(ft)` and `BuildTileCtx`. This is an ABI skeleton, not the
  full WorkerOP conversion of existing kernels.
- `Job` now carries Step-4 ABI skeleton fields (`in[]`, `wt[]`, arity, out-mode/locality, target index,
  `transpose_b`) while retaining legacy `input` / `output` aliases. Full Step 4 must make these fields the
  authoritative inputs for all WorkerOP bodies.
- Completion accounting is already centralized enough to preserve: worker success calls `MarkJobFinished`,
  which bumps per-stage row/col/tile and flat counters; SBW still owns final `B_READY` publication.
- Existing kernels still write through `job->output`-style pointers. Step 4 must make `ctx.out()` and the
  emission helpers the only body-visible output paths.

## Architectural Correspondence

Step 4 turns an SOP stage's `FuncType` into a tile compute body plus descriptor:
- `KernelDescriptor` tells the scheduler how many inputs/weights the op needs and how to derive runtime
  stage extents from `KernelParams`;
- `TileCtx` is built by the worker wrapper immediately before the body call;
- the WorkerOp body writes only through `ctx.out()` and does not know whether the destination is local,
  peer-mapped, or a later local-regroup scratch target;
- Tier 1 keeps the switch dispatch but moves all op-specific compute behind the ABI.

Failure boundary:
- A job whose `FuncType` has no available WorkerOp body or descriptor is an implementation error. The
  worker must report "WorkerOP not available" through the worker/status error surface, avoid marking the
  job complete as successful, and leave recovery/recycle behavior to the existing scheduler error path.

## Existing Code Facts To Preserve

- `FuncType` and `StageDirective.func` already exist in
  [buffer_types.cuh](../../../../include/buffer_types.cuh); Step 4 keeps the field type and attaches a
  descriptor table keyed by the same enum.
- `ThreadLayout` already exists in [auxiliary.cuh](../../../../include/auxiliary.cuh), and the existing
  tile cores already accept explicit pointers and runtime dimensions.
- `workers.cu` currently resolves expert input and invokes the compute function; Step 4 keeps
  `BuildTileCtx` in the worker wrapper (not JobIssuer), **but the expert-input resolution (`FindExpertById`)
  itself moves UP to the Step-3 `JobDecoder`** (decided 2026-06-25, DESIGN_step3 §5) — the worker now reads
  pre-stamped input/weight pointers plus a pre-stamped output target, materializes `ctx.out()`, and decodes
  no semantic addresses.
- ScoreBoard arrays remain upper-bound-sized; Step 4 computes used extents from `dim_rule`.

## File-Level Edit Plan

| File | Change |
|------|--------|
| `include/kernels/worker_op.cuh` (new) | Add `TileCtx`, `KernelDescriptor`, WorkerOp body signature, and `REGISTER_WORKER_OP` helpers. (Step 6 carves this into the public `include/tapid/worker_op.cuh`.) |
| `include/func_registry.cuh` | Add descriptor lookup and Tier-1 WorkerOp dispatch behind the ABI; expose unavailable-WorkerOp detection. |
| `src/kernels/expert_ffn.cu` | Add `GateUpSwiGLUBody` / `DownBody` wrappers around existing tile cores plus descriptors. |
| `src/scheduler_daemons.cu` | Compute per-stage used extents from `dim_rule` during ScoreBoard initialization. |
| `src/workers.cu` | Build `TileCtx` from JobDecoder-stamped pointers/target (no input/weight/output-target resolution in the worker), report unavailable WorkerOp, call the body, route output through `WriteLocal`; leave `WriteRemote` / `LocalScatter` transport stubs for Step-5 channel + 5b dispatch work. |
| `include/buffer_types.cuh` | Keep ScoreBoard arrays upper-bound-sized; add only fields required to carry out-mode / descriptor-derived extents if not already present. |
| `tests/workerop_test.cu` (new) | FFN-via-ABI, dim-agnostic shape, weight selection, unavailable-WorkerOp error path, and single-weight regression. |
| `Makefile` | Add `workerop-test` target, single-call nvcc style like the existing phase test targets. |

## Implementation Tasks

### A0. Test debts inherited from the Step-3 scrutiny pass (2026-07-03) — owed HERE

The Step-3 gate audit (PROGRESS_step3 §"Scrutiny pass") left three signals that could not be made
falsifiable with the slice's elementwise test bodies; each unlocks with a Step-4 deliverable:

- [ ] **FullBarrier strictness oracle.** sop_test C1 proves the FullBarrier SOP completes (no deadlock,
  no stale read of the tile's own region), but an elementwise body cannot distinguish FullBarrier from
  TileLocal gating — stage-1 tile *i* reads exactly what stage-0 tile *i* wrote. When the first
  cross-tile-reading body lands (softmax/RMSNorm row reduction, the M4 FullBarrier representatives),
  add a value oracle that FAILS under premature promotion (reduction reads a region another tile owns).
- [ ] **Descriptor-guarded weight-skip falsifier.** PersistentCore's `n_weights == 0` guard is inert in
  the Step-3 harness (the expert exists, so a broken guard changes nothing observable). When weight
  resolve moves into `JobDecoder` (§D below), assert a `n_weights==0` job completes with NO expert-map
  access on a block whose `expert_id` is invalid — that submission would hang today.
- [ ] **TokenId label landing (D2.16, carried from Step 2 → Step 3 → here).** Requires `MoveRow`/sidecar
  propagation in the worker data path — a Step-4 wrapper deliverable. Once rows travel with sidecars,
  assert `seq_id`/`pos` land at the right terminal output slot (sop_test Gate C is the natural home).

### A. ABI header
- [ ] Add `include/kernels/worker_op.cuh` with `TileCtx`, `KernelDescriptor`, WorkerOp body signature,
  and registration helpers.
- [ ] Add descriptor lookup keyed by `FuncType`.
- [ ] Define unavailable descriptor/body behavior. A missing `FuncType` must be distinguishable from a
  valid no-op or `MatrixSum` fallback.
- [ ] Decide D4.2 (weight-offset rule) and D4.3 (`TileCtx` representation) before the FFN port spreads.

### B. FFN as first client
- [ ] Add `GateUpSwiGLUBody` + `GATEUP_DESC` (`n_inputs=1`, `n_weights=2`, produces RowStripe).
- [ ] Add `DownBody` + `DOWN_DESC` (`n_inputs=1`, `n_weights=1`, offset `2*K*N`).
- [ ] Wrap existing `GateUpSwiGLUTile` / `DownTile` cores without forcing a core rewrite.

### C. Scheduler reads descriptor
- [ ] `InitScoreboard` sizes per-stage used extent through `dim_rule` instead of hardcoded expert dims.
- [ ] Keep upper-bound ScoreBoard storage but compute active row/col/tile bounds from runtime dims.
- [ ] Preserve data-dependent `stage_jobs_expected` ownership from Step 3 DESIGN §8 M3.
- [ ] Apply per-stage weight offsets from descriptor convention.

### D. Worker wrapper I/O split
- [ ] Add `BuildTileCtx(job, sb)` in `src/workers.cu`; it **reads the JobDecoder-stamped input/weight
  pointers + output target ref** (decodes NO addresses, claims no blocks, chooses no destinations — decided
  2026-06-25) and sets tile bounds, runtime `K/N` from `dim_rule`, params, and `ThreadLayout`. The only
  execute-time residuals are `LocalScatter`'s per-row slot (atomic `count`) + transport-primitive invocation
  from the stamped locality/target.
- [ ] Treat the wrapper as same-CTA ABI code, not a post-body copy phase. `BuildTileCtx` resolves
  pre-stamped refs before the body; after the body, the wrapper only does completion accounting. SBW keeps
  the system-scope fence + `B_READY` flip.
- [ ] Add named `TileCtx` helper methods from DESIGN §3: `ctx.out()`, `ctx.emit_row(dst_ref,row,DestRoute)`,
  `ctx.out_ref_for_device(dev)`, `ctx.set_route(row,DestRoute)`, and `ctx.route(in_idx,row)`. Under the
  P2P branch these inline to pointer arithmetic, a store, `valid[offset]=1`, and sidecar copy.
- [ ] If descriptor/body lookup fails, report WorkerOP-not-available through worker status/error handling
  and do not mark the job as successfully done.
- [ ] Remove fixed-output writes from compute bodies; bodies write `ctx.out()`.
- [ ] **(Removed — input resolution moved to Step-3 `JobDecoder`, 2026-06-25.)** The old worker-side
  `resolve_in` / `FindExpertById` resolution is gone; `JobDecoder` stamps pre-resolved input/weight pointers
  and output targets. The worker only reads/materializes them and invokes the writer/transport.
- [ ] Route `WriteLocal` through the wrapper in Step 4; leave `WriteRemote` and `LocalScatter` stubs for
  Step-5 channel + 5b dispatch work.
- [ ] Confirm static local/remote writes are direct body writes; `LocalScatter`/`BulkByDevice` row fanouts
  call the in-body TileCtx emission helpers. There is no "body writes SMEM, wrapper copies HBM later" phase.
- [ ] Keep reservation strategy out of WorkerOp: SOP/JobIssuer/JobDecoder own destination block claims
  (MoE `BulkByDevice` = one reception block per **used** destination device today; future SOPs may declare
  finer bucket/window/host-staged strategies).
- [ ] For future message-fabric transports, make `ctx.out()` resolve to either the final peer address
  (load/store fabric, zero-copy) or a local send-staging block plus post-body send descriptor
  (message fabric). The body remains unchanged.

### E. Tests
- [ ] FFN-via-ABI: drive `GateUpSwiGLU` then `Down` through ctx + descriptor + Tier-1 dispatch on a small
  expert; compare against `scripts/eplb_sim/ffn_reference.py` to F32 tolerance.
- [ ] Dim-agnostic shape: run non-square `K != N`, both different from `EXPERT_DIM_0`, end to end.
- [ ] Weight-selection assertions: GateUp reads Wg/Wu and Down reads Wd at offset `2*K*N`.
- [ ] Unavailable-WorkerOp test: a job stamped with an unregistered `FuncType` reports the error and is not
  counted as a successful tile completion.
- [ ] Regression: an existing single-weight op, for example `Gemm`, still runs via the ABI.
- [ ] `Makefile` target `workerop-test`.

### F. Verify on node
- [ ] `make workerop-test ARCH=sm_89 && ./build/workerop_test` -> PASS.
- [ ] Record GPU model/topology, node name, commit, and command output in
  [PROGRESS_step4_workerop_abi.md](PROGRESS_step4_workerop_abi.md).
