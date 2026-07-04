# Phase 5a · Step 4 — WorkerOp ABI implementation notes

**Design:** [DESIGN_step4_workerop_abi.md](DESIGN_step4_workerop_abi.md).
**Progress:** [PROGRESS_step4_workerop_abi.md](PROGRESS_step4_workerop_abi.md).

This file is the mutable implementation guide for Step 4. Keep architectural decisions in the design
doc; keep codebase cross-checks, file-level edits, implementation-only failure behavior, and test
commands here. Short architectural correspondence is included so an implementer can verify each code
change against the design.

**OVERVIEW.md is the architectural source of truth.** Naming/structure changes forced by implementation
reality update *these step docs*; reconciling OVERVIEW itself is a separate later doc-sync pass.

> **Status (2026-07-04): Step-4 WorkerOP ABI + FFN Computation SDK slice source-landed and L20X-4
> verified.** The landed slice now includes public `include/tapid/worker_op.cuh`,
> runtime descriptor shape rules, runtime `TileCtx` K/N/stride fields, the `ctx.emit_row` / route helper
> front doors, `GateUpSwiGLU` + `Down` WorkerOP bodies registered through `REGISTER_WORKER_OP`, per-stage
> descriptor extents in `InitScoreboard`, and worker-side semantic weight lookup removal. Remaining Step-4
> debt is explicitly below: full non-FFN legacy-kernel migration, dedicated WorkerOP-not-available status
> code, and Step-4.5 movement/sequence-identity gates.

> **Scope split (decided 2026-07-04): Step 4.5 follows this step.** A new Step 4.5
> ([DESIGN_step4p5_two_wheel_e2e.md](DESIGN_step4p5_two_wheel_e2e.md)) owns the two-wheel E2E harness
> (multi-sequence variable-size batches, per-row-unique-payload + TokenId sequence-identity oracle),
> the SBW WaitList stress SOPs, and the **5b gate-zero movement slice** (cross-device
> dispatch→regroup→combine with trivial WorkerOPs — first real exerciser of `WriteRemote` /
> `LocalScatter` / the emission helpers). Step 4 therefore stays scoped to the WorkerOP ABI itself +
> the local `WriteLocal` client: the tests in §E prove the ABI, not the boundaries. Test items below
> that re-home to Step 4.5 are marked.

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
| `include/tapid/worker_op.cuh` | Extend the landed public WorkerOP SDK header: add descriptor `dim_rule`, runtime K/N/stride fields, and the `TileCtx` emission/sidecar helper family. Keep kernel-author TUs on this public header, not private worker/scheduler headers. |
| `include/func_registry.cuh` | Keep the existing Tier-1 switch as a coexistence branch, but route the Step-4 client path through `TileCtx`/WorkerOP bodies and keep unavailable-WorkerOP detection explicit. |
| `src/kernels/expert_ffn.cu` | Add `GateUpSwiGLUBody` / `DownBody` wrappers around existing tile cores plus descriptors. |
| `src/scheduler_daemons.cu` | Compute per-stage used extents from `dim_rule` during ScoreBoard initialization. |
| `src/workers.cu` | Build `TileCtx` from JobDecoder-stamped pointers/target (no input/weight/output-target resolution in the worker), report unavailable WorkerOp, call the body, route output through `WriteLocal`; leave `WriteRemote` / `LocalScatter` transport stubs for Step-5 channel + 5b dispatch work. |
| `include/buffer_types.cuh` | Keep ScoreBoard arrays upper-bound-sized; add only fields required to carry out-mode / descriptor-derived extents if not already present. |
| `tests/workerop_test.cu` (new) | FFN-via-ABI, dim-agnostic shape, weight selection, unavailable-WorkerOp error path, and single-weight regression. |
| `tests/phase5a_step4_source_contracts.sh` (new) | Source gate for the Step-4/Step-6 Computation SDK boundary: WorkerOP author TUs include only public `tapid/worker_op.cuh`, FFN bodies register via `REGISTER_WORKER_OP`, worker-side `FindExpertById` is no longer on the full Step-4 path, and dedicated `workerop-test` exists. |
| `Makefile` | Add `workerop-test` target, single-call nvcc style like the existing phase test targets. |

## Implementation Tasks

### A0. Test debts inherited from the Step-3 scrutiny pass (2026-07-03) — owed HERE

The Step-3 gate audit (PROGRESS_step3 §"Scrutiny pass") left three signals that could not be made
falsifiable with the slice's elementwise test bodies; each unlocks with a Step-4 deliverable:

- [ ] **FullBarrier strictness oracle** *(re-homed to Step 4.5 §2.3, 2026-07-04 — needs the
  cross-tile-reading stress SOP)*. sop_test C1 proves the FullBarrier SOP completes (no deadlock,
  no stale read of the tile's own region), but an elementwise body cannot distinguish FullBarrier from
  TileLocal gating — stage-1 tile *i* reads exactly what stage-0 tile *i* wrote. When the first
  cross-tile-reading body lands (softmax/RMSNorm row reduction, the M4 FullBarrier representatives —
  the Step-4.5 multi-stage stress SOP's FullBarrier stage is the designated client),
  add a value oracle that FAILS under premature promotion (reduction reads a region another tile owns).
- [ ] **Descriptor-guarded weight-skip falsifier.** PersistentCore's `n_weights == 0` guard is inert in
  the Step-3 harness (the expert exists, so a broken guard changes nothing observable). When weight
  resolve moves into `JobDecoder` (§D below), assert a `n_weights==0` job completes with NO expert-map
  access on a block whose `expert_id` is invalid — that submission would hang today.
- [ ] **TokenId label landing (D2.16, carried from Step 2 → Step 3 → here).** Requires `MoveRow`/sidecar
  propagation in the worker data path — a Step-4 wrapper deliverable. Once rows travel with sidecars,
  assert `seq_id`/`pos` land at the right terminal output slot (sop_test Gate C is the natural home).
  The *basic* landing assert stays HERE; the full sequence-identity oracle (per-row-unique payloads,
  interleaved multi-sequence batches, misroute/loss/dup/reorder discrimination) is Step 4.5 §2.2.

### A. ABI header
- [x] Land public `include/tapid/worker_op.cuh` with `TileCtx`, `KernelDescriptor`, Worker body signature, and
  `REGISTER_WORKER_OP` registration helpers.
- [x] Add descriptor lookup keyed by `FuncType` (`WorkerDescFor`) and Tier-2 body lookup (`WorkerBodyFor`).
- [x] Define skeleton unavailable descriptor/body behavior: missing Tier-2 body returns `false` and the worker
  does not mark the job complete. Dedicated "WorkerOP not available" status remains below.
- [x] Resolve D4.2/D4.3 before FFN porting: weight offsets are SOP/JobDecoder realization choices behind
  descriptor counts, and `TileCtx` starts as a plain inlined struct of pre-resolved pointers/targets.
- [x] Extend `KernelDescriptor` with `dim_rule(params, M, K_in) -> (rows, cols, inner_K)` and any runtime shape
  fields needed by `BuildTileCtx`.
- [x] Extend `TileCtx` beyond the skeleton fixed-stride shape: runtime `K/N`, physical strides, target refs, and
  the emission/sidecar helpers from DESIGN §3.

### B. FFN as first client
- [x] Add `GateUpSwiGLUBody` + `GATEUP_DESC` (`n_inputs=1`, `n_weights=2`, produces RowStripe).
- [x] Add `DownBody` + `DOWN_DESC` (`n_inputs=1`, `n_weights=1`, offset `2*K*N`).
- [x] Wrap existing `GateUpSwiGLUTile` / `DownTile` cores without forcing a core rewrite.

### C. Scheduler reads descriptor
- [x] `InitScoreboard` sizes per-stage used extent through `dim_rule` instead of hardcoded expert dims.
- [x] Keep upper-bound ScoreBoard storage but compute active row/col/tile bounds from runtime dims.
- [x] Preserve data-dependent `stage_jobs_expected` ownership from Step 3 DESIGN §8 M3: Step 4 computes
  descriptor extents for static WorkerOP stages; data-dependent Gather/Dispatch expected counts stay with
  the later `BatchContext` hook path.
- [x] Apply per-stage weight offsets from descriptor convention for the FFN first client (`GateUp`: Wg/Wu,
  `Down`: `2*K*N`).

### D. Worker wrapper I/O split
- [x] Add `BuildTileCtx(job, sb)` in `src/workers.cu`; it **reads the JobDecoder-stamped input/weight
  pointers + output target ref** (decodes NO addresses, claims no blocks, chooses no destinations — decided
  2026-06-25) and sets tile bounds, runtime `K/N` from `dim_rule`, params, and `ThreadLayout`. The only
  execute-time residuals are `LocalScatter`'s per-row slot (atomic `count`) + transport-primitive invocation
  from the stamped locality/target.
- [x] Treat the wrapper as same-CTA ABI code, not a post-body copy phase. `BuildTileCtx` resolves
  pre-stamped refs before the body; after the body, the wrapper only does completion accounting. SBW keeps
  the system-scope fence + `B_READY` flip.
- [x] Add named `TileCtx` helper methods from DESIGN §3: `ctx.out()`, `ctx.emit_row(dst_ref,row,DestRoute)`,
  `ctx.out_ref_for_device(dev)`, `ctx.set_route(row,DestRoute)`, and `ctx.route(in_idx,row)`. Under the
  P2P branch these inline to pointer arithmetic, a store, `valid[offset]=1`, and sidecar copy.
- [~] If descriptor/body lookup fails, report WorkerOP-not-available through worker status/error handling
  and do not mark the job as successfully done. Current code returns worker failure through
  `W_FAILED_TO_FINISH_A_JOB`; a dedicated WorkerOP-not-available status code remains.
- [~] Remove fixed-output writes from compute bodies; bodies write `ctx.out()`. Done for FFN WorkerOP bodies;
  legacy Tier-1 bodies (`MatrixSum`, `Gemm`, activations, softmax) still use their legacy signatures.
- [x] **(Removed — input resolution moved to Step-3 `JobDecoder`, 2026-06-25.)** The old worker-side
  `resolve_in` / `FindExpertById` resolution is gone; `JobDecoder` stamps pre-resolved input/weight pointers
  and output targets. The worker only reads/materializes them and invokes the writer/transport.
- [x] Route `WriteLocal` through the wrapper in Step 4; leave `WriteRemote` and `LocalScatter` as stubs.
  Their first real exerciser is now the **Step-4.5 movement slice** (P2P branch, `recv_blocks[]`
  pre-claim, sender-local flip — 2026-07-04); RDMA/message-fabric transports remain Step-5 channel +
  5b work.
- [x] Confirm static local/remote writes are direct body writes; `LocalScatter`/`BulkByDevice` row fanouts
  call the in-body TileCtx emission helpers. There is no "body writes SMEM, wrapper copies HBM later" phase.
- [x] Keep reservation strategy out of WorkerOp: SOP/JobIssuer/JobDecoder own destination block claims
  (MoE `BulkByDevice` = one reception block per **used** destination device today; future SOPs may declare
  finer bucket/window/host-staged strategies).
- [ ] For future message-fabric transports, make `ctx.out()` resolve to either the final peer address
  (load/store fabric, zero-copy) or a local send-staging block plus post-body send descriptor
  (message fabric). The body remains unchanged.

### E. Tests
- [x] FFN-via-ABI: drive `GateUpSwiGLU` then `Down` through ctx + descriptor + Tier-1 dispatch on a small
  expert; compare against `scripts/eplb_sim/ffn_reference.py` to F32 tolerance.
- [x] Dim-agnostic shape: run non-square `K != N`, both different from `EXPERT_DIM_0`, end to end
  (`workerop_test`: M=130, d_model=80, d_ffn=140).
- [x] Weight-selection assertions: GateUp reads Wg/Wu and Down reads Wd at offset `2*K*N`. Body-level
  selection: `workerop_test`. **Daemon-level issuer stamping: sop_test Gate F (2026-07-04 scrutiny)** —
  a kind-6 FFN SOP (GateUpSwiGLU→Down, RowStripe, per-stage GemmLike params 130/80/140) runs through the
  real daemons with the expert's `[Wg|Wu|Wd]` regions overwritten by three DISTINCT constants; the
  closed-form Y oracle falsifies swapped weights, wrong offsets/strides, wrong per-stage extents, and
  premature RowStripe promotion (stage grids differ: 2x2 vs 2x1 tiles).
- [~] Unavailable-WorkerOp test: a job stamped with an unregistered `FuncType` reports the error and is not
  counted as a successful tile completion. `workerop_test` checks missing body table; daemon status-specific
  assertion remains with the dedicated WorkerOP-not-available code.
- [ ] Regression: an existing single-weight op, for example `Gemm`, still runs via the ABI.
- [x] `Makefile` target `workerop-test`.
- [x] `tests/phase5a_step4_source_contracts.sh`: assert the Step-4 Computation SDK slice stays public-header
  only and does not depend on private scheduler/scoreboard/pool headers.

### E2. Scrutiny pass (2026-07-04) — test-to-DESIGN gap closure

Mapping every §E test point back to DESIGN §2/§3 exposed four coverage gaps and one real bug; all closed:

- [x] **BUG + fix — LegacySquare grid regression.** `ComputeStageExtent` let a registered
  `LegacySquare` descriptor (all legacy ops via `LEGACY_UNARY_DESC`) reshape the issue grid to
  `EXPERT_DIM_1` cols instead of the block's `token_col_n` — 64x the tile count on any legacy path
  whose used cols differ from `EXPERT_DIM_1`. Invisible to sop_test (does not link `sops_builtin.cu`)
  and phase3/4 e2e had not been rerun. Fix: `LegacySquare` never reshapes the grid (grid = token
  extent, pre-Step-4 `ComputeTotalTile` behavior); only `Identity`/`GemmLike` may. Source-gated
  (`LegacySquare` grep) and regression-run via phase3/4 e2e `--all` on L20X-4.
- [x] **Daemon-level differing per-stage extents** (DESIGN §3's core claim — B2/B3/B4 dissolve): Gate C
  runs equal extents only, so per-stage plumbing bugs were unfalsifiable. Closed by sop_test Gate F
  (kind-6 FFN SOP above): stage grids 2x2 vs 2x1, cross-extent RowStripe promotion
  (`stage_tile_cols[prev_stage]`), issuer Wg/Wu/Wd offset stamping, production `BuildTileCtx` K/N path.
- [x] **`BuildTileCtx` wrapper-half unit** (DESIGN §3 "wrapper = resolve + publish"): `workerop_test`
  hand-built its TileCtx, so the core wrapper was untested. Added `WrapperBuildProbe`: descriptor-driven
  K/N/stride derivation from the stage snapshot, legacy single-input alias, descriptor `n_weights`
  fallback, route/valid sidecar wiring, null-descriptor LegacySquare fallback.
- [x] **Emission/sidecar ABI unit** (DESIGN §3 named TileCtx emission ABI): added `EmitHelperProbe` —
  `set_route` writes without a valid flip, `emit_row` writes sidecar + `valid[row]=1`, `route()`
  round-trip + OOB `in_idx` guard, `out_ref_for_device` OOB guard, null-sidecar no-fault.
- [x] **`KernelDimRule` table asserts**: host-side `run_dim_rule_table` pins each rule's documented
  output shape and zero-param fallbacks (only GemmLike was previously asserted).
- [x] **Dead code**: worker-side `FindExpertById` deleted from `src/workers.cu`/`include/workers.cuh`
  (moved-up resolve lives in `ResolveExpertWeightById`); source contract now rejects the symbol
  outright and requires `ResolveExpertWeightById` in the scheduler.

**Deliberately NOT here (Step 4.5, decided 2026-07-04):** sequence-identity E2E oracle
(per-row-unique payloads + TokenId asserts over multi-sequence variable-size batches), interleaved /
out-of-order-fetch / soak tests, SBW WaitList stress SOPs + FullBarrier strictness oracle, the
cross-device movement slice (`RouteByRule`/`RegroupLocal`/`DeviceTag`/`SumCombineBySeq`), and the
Mode-T drain-order / scratch-collision deferred-debt closures — see
[DESIGN_step4p5_two_wheel_e2e.md](DESIGN_step4p5_two_wheel_e2e.md). The §E tests above prove the ABI
with the FFN client; Step 4.5 proves the two wheels at their boundaries.

### F. Verify on node
- [x] L20X-4 command:
  `ssh L20X-4 'cd /home/jylong/GPU_Daemon_publish_verify_20260704_144444 && export PATH=/usr/local/cuda/bin:/tmp/rtp_cuda_wrap/bin:$PATH && make clean && make ARCH=sm_89 all sop-test workerop-test expert-ffn-test test-phase5a-step3-source-contracts test-phase5a-step4-source-contracts && ./build/workerop_test && ./build/expert_ffn_test && timeout 180s ./build/sop_test 0 1 2'`
  -> PASS on `dedicated-developjob-hsliu-vllm-cu130-dtz6a-f7b68b59f-qn2vm`, four NVIDIA L20X GPUs,
  CUDA 13.0, branch `tapid_core_abstraction`, source base `b5c5c0a` plus this uncommitted Step-4 worktree.
- [x] `make workerop-test ARCH=sm_89 && ./build/workerop_test` -> PASS (`4 passed, 0 failed`).
- [x] `./build/expert_ffn_test` -> PASS (`M=130 d_model=80 d_ffn=140`).
- [x] `./build/sop_test 0 1 2` -> PASS (`27 passed, 0 failed`; Gate F max error `1.205e-06`).
- [x] `./build/sop_test 0 1 2 --unsupported` -> PASS (`27 passed, 0 failed`).
- [x] `./build/phase4_e2e_runner 0 1 2 --all` -> PASS.
- [~] `./build/phase3_e2e_runner 0 1 2 --all` -> expected current status: `descriptor-stress` fails
  (`sample=nan`, `PHASE3_RC=1`), all other cases pass; tracked as pre-existing latency/debt in the
  scrutiny-pass note below.
- [x] Docker compile-only: `make clean && make ARCH=sm_80 all sop-test workerop-test expert-ffn-test
  test-phase5a-step3-source-contracts test-phase5a-step4-source-contracts` -> PASS (CUDA 12.3.1 container;
  no GPU runtime).
- [x] `make test-phase5a-step4-source-contracts` -> PASS in Docker and local shell.
- [x] Record GPU model/topology, node name, commit, and command output in
  [PROGRESS_step4_workerop_abi.md](PROGRESS_step4_workerop_abi.md).
- [x] Scrutiny-pass rerun (2026-07-04, `/home/jylong/GPU_Daemon_step4_scrutiny_20260704`): Docker CUDA
  12.3.1 compile (all + sop/workerop/expert-ffn + phase3/4 e2e binaries) PASS; L20X-4 CUDA 13.0 sm_89:
      `workerop_test` 4/4, `expert_ffn_test` PASS, `sop_test 0 1 2` 27/27 both modes,
  `phase4_e2e_runner --all` PASS, `phase3_e2e_runner --all` 8/9 — `descriptor-stress` fails identically
  on a clean `b5c5c0a` baseline (pre-existing debt, not a Step-4 regression; runner exit masked by `tail`
  piping — check `RESULT` lines).
