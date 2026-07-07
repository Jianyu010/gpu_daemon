# Phase 5a · Step 4 — WorkerOp ABI (progress)

**Status (2026-07-04): WORKEROP ABI + FFN COMPUTATION SDK SLICE SOURCE-LANDED AND L20X-4 VERIFIED.**
Design: [DESIGN_step4_workerop_abi.md](DESIGN_step4_workerop_abi.md).
Implementation notes: [IMPLEMENT_step4_workerop_abi.md](IMPLEMENT_step4_workerop_abi.md).
**Depends on:** completed Step-1/Step-3 substrate. **First client:** `ExpertFFN` (cores verified through the WorkerOP ABI).

## Current code audit (2026-07-03)

- [x] Worker loop and completion accounting exist in `src/workers.cu`.
- [x] Per-stage completion counters are already updated in `MarkJobFinished`.
- [x] Worker no longer performs semantic expert lookup through `FindExpertById`; `JobIssuer` stamps
      descriptor-derived `Job.wt[]` pointers and carries `weight_swap_slot` for active-swap decrement.
- [x] `WorkerDispatch` is still the Tier-1 legacy switch for existing ops, but a Tier-2 fallback table now
      exists for `REGISTER_WORKER_OP` bodies not in the switch.
- [x] `TileCtx`, `KernelDescriptor`, `BuildTileCtx`, and `REGISTER_WORKER_OP` code exists in
      `include/tapid/worker_op.cuh`.
- [x] `KernelDescriptor` has runtime `dim_rule`; `TileCtx` has runtime K/N, descriptor-derived strides,
      target refs, and the `emit_row` / `out_ref_for_device` / route-sidecar helper family.
- [~] Kernel bodies still write through legacy job/output pointers for Tier-1 legacy ops; FFN first-client
      bodies now write through `ctx.out()` / TileCtx helpers.

## Task checklist

### A. ABI header
- [x] `include/tapid/worker_op.cuh`: `TileCtx`, `KernelDescriptor`, `WorkerBody` sig, `REGISTER_WORKER_OP`.
- [x] Missing descriptor/body lookup is explicit at the Tier-2 dispatch boundary; missing body returns
      `false` and the worker reports existing job-failure status. A dedicated WorkerOP-not-available code is
      still full Step 4.
- [x] D4.2/D4.3 are implementation-ready: weight offsets belong to SOP/JobDecoder realization behind
      descriptor counts, and `TileCtx` starts as a plain inlined pre-resolved struct.
- [x] Implement resolved descriptor/`TileCtx` conventions from DESIGN §3/§4: descriptor `dim_rule`, runtime
      shape/stride fields, and emission/sidecar helpers.

### B. FFN as first client
- [x] `GateUpSwiGLUBody` + `GATEUP_DESC` (n_inputs=1, n_weights=2, produces RowStripe).
- [x] `DownBody` + `DOWN_DESC` (n_inputs=1, n_weights=1 at offset 2*K*N).
- [x] Bodies wrap existing `GateUpSwiGLUTile`/`DownTile` cores.

### C. Scheduler reads descriptor
- [x] `InitScoreboard` sizes per-stage dims via `dim_rule` (drop hardcoded `EXPERT_DIM`).
- [x] Scoreboard storage remains upper-bound-sized; active row/col/tile extents come from runtime dims.
- [x] Full `BuildTileCtx(job, sb)` reads JobDecoder-stamped input/weight pointers + output target, sets K/N,
      and materializes `ctx.out()`; it decodes no addresses and claims no blocks.
- [x] Per-stage weight offset via `n_weights` + stride convention for the FFN first client.
- [~] Tier-1 dispatch `switch` behind the ABI: FFN uses registered WorkerOP fallback; legacy Tier-1 switch
      remains for pre-existing ops until the non-FFN migration.

### C2. Wrapper I/O split (D2)
- [~] Remove output-write from the compute bodies (cores write `ctx.out()`, not a fixed `job->output`).
      Done for FFN first-client bodies; legacy Tier-1 bodies remain.
- [x] Workers do not mark an unavailable Tier-2 body as successful: `WorkerDispatch` returns `false`, and
      `PersistentCore` reports `W_FAILED_TO_FINISH_A_JOB`. A dedicated WorkerOP-not-available status remains.
- [x] **Remove worker-side `resolve_in` entirely:** input/weight resolution and output-target selection are
      Step-3 `JobDecoder` work; `FindExpertById` moves there.
- [x] `out_mode` writer port: `WriteLocal` landed in Step 4; Step 4.5/5a pull-forward exercises
      `WriteRemote` and `Single`/`LocalScatter` with store+fence discipline. RDMA/message-fabric transports
      and full cross-device destination-claim protocol remain Step 5/5b.
- [x] Wrapper skeleton is same-CTA ABI code, not a post-body copy phase: `BuildTileCtx` resolves pre-stamped refs
      before body; body performs all payload stores through TileCtx pointers/helpers; worker only records
      completion afterward.
- [x] Add TileCtx helpers: `ctx.out()`, `ctx.emit_row(dst_ref,row,DestRoute)`,
      `ctx.out_ref_for_device(dev)`, `ctx.set_route(row,DestRoute)`, and `ctx.route(in_idx,row)`.
- [x] Keep reservation strategy out of WorkerOP: SOP/JobIssuer/JobDecoder own destination block claims
      (MoE `BulkByDevice` = one reception block per **used** destination device today; future SOPs may
      declare finer strategies).
- [x] Confirm static local/remote = body's direct write (no extra copy); local re-batch/regroup uses
      explicit output target descriptors and writes directly into reserved local sink rows via TileCtx
      emission helpers. (D4.4)
- [x] SMEM may be used inside a kernel body for epilogue/coalescing, but never as a body-to-wrapper handoff
      medium; genuine handoff to host/message fabric uses HBM staging or `JobHandlerMode::HOST`.

### D. Tests
- [x] `tests/workerop_test.cu` — FFN-via-ABI vs CPU reference (F32 tol).
- [x] Non-square shape 130→140→80 end-to-end; all dims differ from `EXPERT_DIM_0`.
- [x] Weight-selection assertions (2-weight gate/up, 1-weight down @ offset): body-level Wg/Wu/Wd selection
      covered by `workerop_test`; **daemon-level issuer offset path covered by sop_test Gate F**
      (2026-07-04 scrutiny — kind-6 FFN SOP with distinct-constant `[Wg|Wu|Wd]` regions and a closed-form
      Y oracle; falsifies swapped weights, wrong offsets/strides, wrong per-stage extents, premature
      cross-extent RowStripe promotion).
- [~] Unavailable-WorkerOP test: unregistered `FuncType` missing-body lookup covered; dedicated worker status
      code remains.
- [ ] Regression: single-weight `Gemm` via ABI.
- [x] `Makefile` target `workerop-test`.
- [x] `tests/phase5a_step4_source_contracts.sh` + `make test-phase5a-step4-source-contracts` — source gate for
      public `tapid/worker_op.cuh` authoring, `REGISTER_WORKER_OP` dogfood, and no private core-header leakage.
- [x] **Scrutiny additions (2026-07-04, IMPLEMENT §E2):** `WrapperBuildProbe` (BuildTileCtx descriptor-driven
      K/N/strides, legacy input alias, desc `n_weights` fallback, sidecar wiring, null-desc LegacySquare
      fallback), `EmitHelperProbe` (emission/sidecar ABI semantics + OOB/null guards),
      `run_dim_rule_table` (all three `KernelDimRule`s + zero-param fallbacks), and the
      **LegacySquare grid-regression fix** in `ComputeStageExtent` (LegacySquare never reshapes the issue
      grid; guarded by source contract + phase3/4 e2e rerun). Dead `FindExpertById` deleted from
      `src/workers.cu`/`include/workers.cuh`; source contract rejects the symbol.

### E. Verify on node
- [x] Skeleton verification via Step-3 gate on L20X-4:
      `./build/sop_test 0 1 2` → `19 passed, 0 failed`. Covered `TileCtx`, `KernelDescriptor`,
      descriptor-guarded `n_weights == 0`, and Tier-2 `REGISTER_WORKER_OP` dispatch through the StageTag
      body. Full FFN WorkerOP ABI tests still remain below.
- [x] Full Step-4 L20X-4 verification command:
      `ssh L20X-4 'cd /home/jylong/GPU_Daemon_publish_verify_20260704_144444 && export PATH=/usr/local/cuda/bin:/tmp/rtp_cuda_wrap/bin:$PATH && make clean && make ARCH=sm_89 all sop-test workerop-test expert-ffn-test test-phase5a-step3-source-contracts test-phase5a-step4-source-contracts && ./build/workerop_test && ./build/expert_ffn_test && timeout 180s ./build/sop_test 0 1 2'`
      → PASS on `dedicated-developjob-hsliu-vllm-cu130-dtz6a-f7b68b59f-qn2vm`, CUDA 13.0,
      four NVIDIA L20X GPUs, branch `tapid_core_abstraction`, source base `b5c5c0a` plus this uncommitted
      Step-4 worktree.
- [x] `make workerop-test ARCH=sm_89 && ./build/workerop_test` → PASS (`4 passed, 0 failed`).
- [x] `./build/expert_ffn_test` → PASS (`M=130 d_model=80 d_ffn=140`).
- [x] `./build/sop_test 0 1 2` → PASS (`27 passed, 0 failed`; Gate F max error `1.205e-06`).
- [x] `./build/sop_test 0 1 2 --unsupported` → PASS (`27 passed, 0 failed`).
- [x] `./build/phase4_e2e_runner 0 1 2 --all` → PASS.
- [~] `./build/phase3_e2e_runner 0 1 2 --all` → expected current status: `descriptor-stress` fails
      (`sample=nan`, `PHASE3_RC=1`), all other cases pass; tracked as pre-existing latency/debt below.
- [x] Docker compile-only: `make clean && make ARCH=sm_80 all sop-test workerop-test expert-ffn-test
      test-phase5a-step3-source-contracts test-phase5a-step4-source-contracts` → PASS in CUDA 12.3.1
      container (no GPU runtime).
- [x] `make test-phase5a-step4-source-contracts` → PASS locally and in Docker.
- [x] Record commit + node result.
- [x] **Scrutiny-pass verification (2026-07-04, L20X-4 `/home/jylong/GPU_Daemon_step4_scrutiny_20260704`,
      CUDA 13.0, ARCH=sm_89; Docker CUDA 12.3.1 compile ARCH=sm_80 incl. phase3/4 e2e binaries → PASS):**
      `./build/workerop_test` → `4 passed, 0 failed` (adds dim-rule table, BuildTileCtx + emission-ABI
      probes); `./build/expert_ffn_test` → PASS; `./build/sop_test 0 1 2` → `27 passed, 0 failed`
      (adds Gate F, `ffn oracle max|err| = 1.205e-06`); `./build/sop_test 0 1 2 --unsupported` →
      `27 passed, 0 failed`; `./build/phase4_e2e_runner 0 1 2 --all` → all cases PASS;
      `./build/phase3_e2e_runner 0 1 2 --all` → 8/9 cases PASS. **Known pre-existing failure:**
      `descriptor-stress` (`MultistageG6 sample=nan`, the 5s FetchResult window misses) fails identically
      3/3 on a clean `git archive b5c5c0a` baseline build — NOT introduced by the Step-4 slice; tracked as
      separate debt. Follow-up diagnosis (same day): the result is **late, not lost** — with the fetch
      window raised to 60s the baseline case PASSES with the correct value (`sample=1.76159`, case
      wall-clock ~25s), so the legacy path neither wedges nor drops the batch; open work is the
      post-`update_directive`-barrage latency itself. Caveat: the runner's non-zero exit is masked when
      piped through `tail`; check the `RESULT` lines.

## Decisions log
- D4.1 (Tier-2 timing) deferred as an optimization timing decision.
- D4.2 resolved: weight offsets are SOP/JobDecoder realization choices behind descriptor counts.
- D4.3 resolved: start with a plain inlined `TileCtx` struct of pre-resolved pointers/targets.
- D4.4 resolved: no generic scratch+scatter path; re-batch/regroup writes to explicit reserved sinks.

## Notes
- This step is the payoff for the `expert_ffn` cores: they slot in as bodies. If the ABI forces a
  core rewrite, the ctx/descriptor is wrong — fix the ABI, not the core.
- Keep bodies free of scheduler headers (the boundary is the point).
