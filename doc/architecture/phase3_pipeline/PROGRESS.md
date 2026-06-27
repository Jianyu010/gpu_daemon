# Phase 3 Progress

**Status: PATCH IMPLEMENTED — Phase 3-SW host admission barrier; Node_H200 two-GPU functional E2E passed; teardown hang remains**

---

## Resolved Decisions

All D1-D13 and G1-G8 decisions are resolved in `IMPLEMENTATION_PLAN.md`. No open design
questions block implementation.

---

## Implementation Checklist

### Data Structures (buffer_types.cuh)
- [x] `StageDirective` struct
- [x] `PipelineDescriptor` struct with seqlock version counter
- [x] `HostCommand` struct with type enum + payload + ready flag
- [x] `HostCommandQueue` struct (CMD_QUEUE_DEPTH slots)

### DeviceConfig (device_config.cuh)
- [x] Add `PipelineDescriptor* pipeline`
- [x] Add `HostCommandQueue* hcq`
- [x] Add `PromotionQueue** pq`
- [x] Wire `ibuf[0..MAX_BARRIER_FREE_DEPTH]` intermediate HBM buffers

### HostCommandDecoder (coordinate_daemons.cu)
- [x] `HostCommandDecoder()` daemon loop
- [x] `ApplySetPipeline(payload)` with seqlock write protocol
- [x] `ApplyUpdateDirective(payload)` with seqlock write protocol
- [x] Block 6 case in `omni_entry` switch

### Block Renumbering (config.cuh)
- [x] `N_DAEMON_BLOCKS` 6 → 7
- [x] Verify `PersistentCore` worker index calculation still correct
- [x] Update block comments throughout codebase

### JobIssuer Changes (scheduler_daemons.cu)
- [x] Seqlock read of `PipelineDescriptor` at start of each issue cycle
- [x] Use `local_stages[stage_idx].func` instead of `buffer.func_type`
- [x] Use `local_stages[stage_idx].tiling` instead of `buffer.directive_type`
- [x] Read all `n_stages` stages from seqlock snapshot (D1: multi-stage-capable from start)
- [x] Dispatch stages 1..n-1: stage 0 jobs go to per-worker ReadyQueues; stage 1+
      jobs are prebuilt from the same per-token descriptor snapshot and parked in
      the ScoreBoard `JobWaitingList`.
- [x] Route intermediate stage outputs through `DeviceConfig::ibuf[]`; only the
      final stage writes the host-visible `TokenOutBuffer`.

### ScoreBoardWatcher Changes (scheduler_daemons.cu)
- [x] (Phase 3C: multi-stage) detect per-tile/row/col readiness per `StageDependency`
- [x] (Phase 3C: multi-stage) scan per-ScoreBoard `JobWaitingList` (1D mixed pool); for
      each entry evaluate `sb->stage_snapshot[stage_idx-1].dep` against tile coords on
      the `Job`; promote ready entries into
      `PromotionQueue[tile_idx % N_WORKERS_PER_DEVICE]` and decrement WaitingList
      `count` (G4: dual SPSC, no CAS)
- [x] (Phase 3C: multi-stage) mark `B_READY` on final-stage completion (G3); WaitingList
      capacity recycles implicitly via FIFO drain — no per-batch slot release

### Worker Loop Changes (workers.cuh / src/workers.cu)
- [x] (Phase 3C: multi-stage) add per-worker `PromotionQueue` — identical struct
      layout to `JobQueue` (`Slot[CAP]` + `capacity` + `head` + `tail` + atomic
      `count`)
- [x] (Phase 3C: multi-stage) asymmetric drain: fully drain `PromotionQueue`, then pop
      ONE from `ReadyQueue`, then re-check `PromotionQueue` (G4)

### JobIssuer Multi-Stage Path (scheduler_daemons.cu)
- [x] (Phase 3C: multi-stage) stage-0 jobs → `ReadyQueue[worker_id]` (existing path)
- [x] (Phase 3C: multi-stage) stage-1+ jobs → `JobWaitingList` on target ScoreBoard
      (1D mixed pool, FIFO enqueue, atomic `count++`); prebuilt only, never revisited
- [x] (Phase 3C: multi-stage) backpressure: `try_enqueue` on WaitingList fails when
      `count == capacity` — natural stall, no per-batch admission counter

### Pre-3C Patches And 3C Baseline Transitions
- [x] `ApplySetPipeline` rejected `n_stages > 1` with `InvalidPayload` until
      Phase 3C lands. `src/coordinate_daemons.cu` lines 11-15. Prevents the
      "silent stage-0 only, `B_READY` marked as if final" failure mode.
      Verified via container compile + contract tests 2026-05-25.
      **Superseded 2026-05-26:** Phase 3C baseline is live and this temporary gate
      is removed; `TAPID_PHASE3_DESCRIPTOR_STRESS=1` now verifies two-stage acceptance.
- [x] `ApplySetPipeline` validates `MAX_BARRIER_FREE_DEPTH` (G8): walks `stages[]`
      counting consecutive non-`FullBarrier` runs, rejects with `InvalidPayload`
      if any run exceeds the cap (= 2). `src/coordinate_daemons.cu` lines 17-30.
- [x] `SendCommand` claim loop accepts both `ready==0` and `ready==2`; resets the
      slot to `ready=0` before write. `src/device_agent.cu` `SendCommand`. Frees
      timed-out-then-completed slots so they no longer strand until full HCQ
      wraparound (G1).
- [x] Task 8 formal two-pipeline test (real output-diff): controlled fixture
      uses `TEST_INPUT_VALUE = 1.0` and expert 1 weights = 1.0, giving
      closed-form `MatrixSum -> 2.0` and `ElemMul -> 1.0`.
      The Phase 3 E2E runner's `--case two-pipeline` path sets each pipeline,
      sends sentinel tokens with `SubmitToken`, reads them with `FetchResult`,
      and asserts both values match within tolerance AND are distinguishable.
      Prints `PASS=yes/NO`.
      Compile + static-asserts green via container; Node_H200 evidence recorded below.
- [x] G6 stress: `TAPID_PHASE3_DESCRIPTOR_STRESS=1` env path runs 16 ×
      (`set_pipeline` + `update_directive`) then sends a two-stage
      `MatrixSum -> SiLU` payload and asserts multi-stage acceptance. Lives in
      `tests/phase3_e2e_runner.cu`; build with `make phase3-e2e`. Companion
      static asserts added to `tests/phase3_contracts.cu` lock the constants
      and `JobQueue` layout the Phase 3C patch path relies on.
- [x] Add `JobWaitingList` + `PromotionQueue` type definitions in
      `include/buffer_types.cuh` (aliases / clones of `JobQueue`) and verify HBM
      budget: `N_SCORE_BOARD × sizeof(JobQueue) + N_WORKERS_PER_DEVICE ×
      sizeof(JobQueue)` is comfortably below H200/L20X headroom at
      `JOBQUEUE_CAPACITY = 128`. Contract compilation locks the layout.
- [x] **Node_H200 re-verification:** reran `make ...` and
      `TAPID_PHASE3_EXERCISE_COMMANDS=1`, plus `TAPID_PHASE3_TWO_PIPELINE=1` and
      `TAPID_PHASE3_DESCRIPTOR_STRESS=1` against the patched code on 2026-05-26.
      Added `TAPID_PHASE3_MULTISTAGE=1` for the direct Phase 3C runtime smoke.

### DeviceAgent Changes (device_agent.cu)
- [x] Allocate pinned `PipelineDescriptor` (cudaHostAllocMapped)
- [x] Allocate pinned `HostCommandQueue`
- [x] Initialize PipelineDescriptor: null state (n_stages=0) long-term; pre-Python era
      installs default full-layer demo pipeline with dummy inputs (D10)
- [x] Add host command serialization thread + `SendCommand()` method
- [x] Wire `pipeline*` and `hcq*` into `DeviceConfig`
- [x] Allocate and expose Phase 3C intermediate HBM buffers
- [x] Allocate and expose per-worker `PromotionQueue`s
- [x] Remove obsolete `SampleFirstReadyOutput` diagnostic hook from
      `DeviceAgent`/`HostScheduler`; Phase 3 tests use `SubmitToken`/`FetchResult`

### HostScheduler Changes (host_scheduler.cu)
- [x] `set_pipeline(stages)` → serializes `SetPipelinePayload`, calls `SendCommand`
- [x] `update_directive(stage_idx, params)` → serializes `UpdateDirectivePayload`
- [x] Wire per-device `PromotionQueue**` and intermediate buffers through `DeviceConfig`

### Tests
- [x] Existing single-stage tests pass with default pipeline (no host set_pipeline call)
- [x] `set_pipeline` call mid-run updates kernel correctly (verify via output values)
- [x] `update_directive` changes tiling params without restart
- [x] Phase 3C static/source contracts cover ScoreBoard stage state,
      `JobWaitingList`, `PromotionQueue`, `DeviceConfig::pq`, and the
      `TAPID_PHASE3_MULTISTAGE` harness
- [x] Two-stage same-shape hardware smoke: `MatrixSum -> SiLU` (TileLocal dep) through intermediate HBM
- [x] RowStripe dep hardware E2E: two-stage pipeline with `StageDependency::RowStripe` on stage 0
- [x] CrossStripe dep hardware E2E: two-stage pipeline with `StageDependency::CrossStripe` on stage 0
- [x] FullBarrier dep hardware E2E: two-stage pipeline with `StageDependency::FullBarrier` on stage 0
- [x] Two-stage-to-two-stage descriptor update: switch between two distinguishable two-stage pipelines, verify both outputs correct

## Verification Evidence

- 2026-05-25 on Node_H200: `make clean all test-contracts test-device-agent-contracts test-decoder-contracts test-host-command-contracts test-daemon-layout test-jobissuer-pipeline-source test-command-exercise-source` passed with CUDA 13.0 `nvcc`.
- 2026-05-25 on Node_H200: `timeout 30s env TAPID_PHASE3_EXERCISE_COMMANDS=1 ./build/tapid_test 0 1 2` returned `set_pipeline result=1` and `update_directive result=1`; the run was stopped by timeout because the daemon is persistent, and emitted repeated GPU output `PASS` lines before termination.
- Post-run `nvidia-smi` showed no leftover compute processes and idle GPUs.
- 2026-05-25 reconciliation (code-read only, no `nvcc` on workstation): confirmed
  the then-current runtime was single-stage despite multi-stage-capable descriptor; identified
  pre-3C patches (multi-stage admission gate or full 3C, `MAX_BARRIER_FREE_DEPTH`
  validation, `SendCommand` claim of `ready==2`, Task 8 formal two-pipeline test,
  G6 unit test). MnemonicOS checkpoint updated.
- 2026-05-25 pre-3C patches applied + verified via
  `docker run nvidia/cuda:12.3.1-devel-ubuntu22.04` (compile + static-assert run).
  Patches: `ApplySetPipeline` rejects `n_stages > 1` and validates
  `MAX_BARRIER_FREE_DEPTH`; `SendCommand` claims `ready==2`; new env paths
  `TAPID_PHASE3_TWO_PIPELINE` and `TAPID_PHASE3_DESCRIPTOR_STRESS`; extended
  `tests/phase3_contracts.cu` static asserts. `make clean && make all
  test-contracts test-device-agent-contracts test-decoder-contracts
  test-host-command-contracts test-daemon-layout test-jobissuer-pipeline-source
  test-command-exercise-source` all pass.
- 2026-05-25 Node_H200 (L20X x3, CUDA 13.0): clean rebuild + all 7 tests pass.
  E2E runs:
    `TAPID_PHASE3_EXERCISE_COMMANDS=1` → `set_pipeline result=1` and
       `update_directive result=1` (regression preserved after patches).
    `TAPID_PHASE3_TWO_PIPELINE=1` → `MatrixSum sample[gpu0]=2 expected=2
       match=yes`, `Gemm sample[gpu0]=8192 expected=8192 match=yes`,
       `distinguishable=yes PASS=yes` — Task 8 distinguishable-output
       verification confirmed on real GPUs.
    `TAPID_PHASE3_DESCRIPTOR_STRESS=1` → `ok_count=32/32
       multi_stage_rejected=yes (result=3)` — 16 × (set_pipeline +
       update_directive) all `Ok`, and the `n_stages > 1` Phase 3C gate
       correctly returns `InvalidPayload` (= `3`). Superseded by the
       2026-05-26 Phase 3C baseline, where descriptor stress now expects
       `multi_stage_accepted=yes`.
  Sampler tuning note: initial sampler used 10ms polling × 50 retries and
  failed to catch the brief B_READY/B_INUSE window; bumped to 1ms polling ×
  2000 retries (max ~2s wait) with a status histogram on timeout so future
  failures are diagnosable.
- 2026-05-26 local workstation via CUDA Docker
  (`nvidia/cuda:12.3.1-devel-ubuntu22.04`): `make clean && make all
  test-contracts test-device-agent-contracts test-decoder-contracts
  test-host-command-contracts test-daemon-layout test-jobissuer-pipeline-source
  test-command-exercise-source test-phase3c-source-contracts` passed. No local GPU
  runtime was available in that container.
- 2026-05-26 Node_H200 (L20X x3 used, CUDA 13.0): source subset synced to
  `/root/jylong/GPU_Daemon`; `PATH=/usr/local/cuda-13.0/bin:$PATH`; build/contracts
  passed with `make clean all test-contracts test-device-agent-contracts
  test-decoder-contracts test-host-command-contracts test-daemon-layout
  test-jobissuer-pipeline-source test-command-exercise-source
  test-phase3c-source-contracts`.
- 2026-05-26 Node_H200 E2E:
  `timeout 30s env TAPID_PHASE3_EXERCISE_COMMANDS=1 ./build/tapid_test 0 1 2`
  returned rc 124 as expected for a persistent daemon, printed
  `set_pipeline result=1`, `update_directive result=1`, and repeated output `PASS`.
- 2026-05-26 Node_H200 E2E (Phase 3C baseline + Phase 2.5 I/O, `SubmitToken`/`FetchResult`
  sentinel protocol):
  `TAPID_PHASE3_MULTISTAGE=1` → `MatrixSum -> SiLU (TileLocal)`;
  `sample=1.76159 expected≈1.76159 PASS=yes`.
  Verifies `JobWaitingList -> PromotionQueue` promotion for `TileLocal` dep.
- 2026-05-26 Node_H200 E2E:
  `TAPID_PHASE3_DESCRIPTOR_STRESS=1` → `ok=32/32 timeout=0 sample=1.76159 PASS=yes`.
  Multi-stage acceptance and live descriptor mutation under flowing two-stage batches.
- 2026-05-26 Node_H200 E2E:
  `TAPID_PHASE3_TWO_PIPELINE=1` → `MatrixSum sample=2 expected=2 match=yes`,
  `ElemMul sample=1 expected=1 match=yes`, `transition_observed=yes PASS=yes`.
  Pipeline switching via sentinel tokens.

- 2026-05-26 Node_H200 E2E (Phase 3D — all dep types, `MatrixSum -> SiLU`):
  Bug identified: `PromoteReadyWaitingJobs` called `try_enqueue_without_publish`
  with `OMNI_RETRY_LIMIT` (~90 s spin) and `return`-ed on failure, blocking the
  entire ScoreBoardWatcher loop. Fix: short retry cap (`PQ_ENQUEUE_RETRY = 1M`
  retries ≈ 64 ms) and `continue` (skip temporarily-full pq, retry next pass).
  All four dep types pass on L20X ×3, CUDA 13.0, `ARCH=sm_89`:
  - `TAPID_PHASE3_ROWSTRIPE=1`   → `dep=1 sample=1.76159 match=yes PASS=yes`
  - `TAPID_PHASE3_CROSSSTRIPE=1` → `dep=2 sample=1.76159 match=yes PASS=yes`
  - `TAPID_PHASE3_FULLBARRIER=1` → `dep=3 sample=1.76159 match=yes PASS=yes`
  - `TAPID_PHASE3_UPDATE_TWOSTAGE=1` → `transition_observed=yes PASS=yes`

## Phase 3D Gaps — All Closed (2026-05-26)

- ~~`RowStripe`, `CrossStripe`, `FullBarrier` hardware coverage~~: all four dep
  types verified on Node_H200 2026-05-26.
- ~~Two-stage-to-two-stage update~~: `TAPID_PHASE3_UPDATE_TWOSTAGE=1` verified.
- ~~`SampleFirstReadyOutput` runtime scaffolding~~: removed from
  `DeviceAgent`/`HostScheduler` on 2026-05-27.
- ~~Env-gated Phase 3 probes in production `main.cu`~~: moved to
  `tests/phase3_e2e_runner.cu` on 2026-05-27. Build with `make phase3-e2e`;
  run `./build/phase3_e2e_runner <gpu0> <gpu1> <gpu2> --case multistage` or
  `--all`.

## Phase 3-SW — Host Admission Barrier Patch

**Reason:** opportunistic pipeline switching has an unbounded switch boundary at the
host API layer. The intended Phase 3-SW contract is now **Contract A**: block new
host input admission, wait for already accepted but unsnapshotted input to drain, apply
the descriptor update, then reopen input. Inputs submitted after `set_pipeline()` /
`update_directive()` returns must use the new pipeline. Already snapshotted `B_INUSE`
batches may continue with their immutable `ScoreBoard.stage_snapshot[]`.

Additionally, `ApplyUpdateDirective` did not revalidate `MAX_BARRIER_FREE_DEPTH` for
the full pipeline after stage substitution. See `impl_pipeline_switch_drain.md`.

### Remove superseded device-side drain gate
- [x] Remove `PipelineDescriptor::drain_pending`
- [x] Remove `drain_pending` initialization in `DeviceAgent`
- [x] Remove `HostCommandDecoder` scoreboard-drain loops
- [x] Remove `JobIssuer` top-of-loop `drain_pending` gate
- [x] Remove `GetHostPipeline()` accessors if they only support `drain_pending` tests

### HostScheduler admission gate
- [x] Add host admission mutex/condition variable/state
- [x] Make `SubmitToken()` wait while pipeline switch admission is blocked
- [x] Add `BlockInputAdmission()` / `UnblockInputAdmission()`
- [x] Guarantee admission unblocks on timeout or invalid command result

### Accepted-input drain observation
- [x] Wait for `HostScheduler::feeder_queue_` empty
- [x] Wait for no in-flight host feeder dispatch
- [x] Wait for every `DeviceAgent::TokenQueueSize() == 0`
- [x] Add `DeviceAgent::HasUnissuedInput()` or equivalent
- [x] Wait for no `TokenInBuffer` with status `B_READY` or `B_FILLING`
- [x] Do not wait for `B_INUSE`; those batches have crossed the snapshot boundary

### Descriptor update sandwich
- [x] Wrap `set_pipeline()` with block → drain accepted input → `SendCommand(SetPipeline)` → unblock
- [x] Wrap `update_directive()` with block → drain accepted input → `SendCommand(UpdateDirective)` → unblock
- [x] Keep `ApplySetPipeline` as seqlock descriptor write
- [x] Keep `ApplyUpdateDirective` full-pipeline `MAX_BARRIER_FREE_DEPTH` revalidation

### Tests
- [x] `RunPipelineSwitchDrain`: pre-switch sanity P1 (MatrixSum→2.0)
- [x] `RunPipelineSwitchDrain`: post-switch sanity P2 (ElemMul→1.0)
- [x] `RunPipelineSwitchDrain`: hard guarantee — all post-return tokens → P2
- [x] `RunPipelineSwitchDrain`: pre-switch tokens produce known valid values, not corruption
- [x] Source contracts reject reintroduction of `drain_pending` as the primary switch gate
- [x] Node_H200 runtime E2E on GPUs 0 1 with `N_DEVICES=2`: all functional Phase 3 cases passed

**Implementation complete 2026-05-27. Compile/source verification passed locally and on
Node_H200. Runtime E2E functional verification passed on Node_H200 with two GPUs after
setting `N_DEVICES=2`; the runner still hangs during teardown after printing all PASS
lines, so the process currently requires timeout/kill cleanup.**

### 2026-05-28 Node_H200 two-GPU verification
- [x] Changed `N_DEVICES` to 2 for the available idle GPU pair
- [x] Node_H200 CUDA 13.0 build with `ARCH=sm_89`: `make clean all` plus contract,
      source, daemon-layout, and `phase3-e2e` targets passed
- [x] Focused `./build/phase3_e2e_runner 0 1 --case pipeline-switch-drain` printed:
      P1 sanity `sample=2`, P2 sanity `sample=1`, `post-switch tokens 4/4`, and
      `[phase3-e2e] RESULT pipeline-switch-drain PASS`
- [x] Full `./build/phase3_e2e_runner 0 1 --all` printed PASS for `exercise`,
      `two-pipeline`, `multistage`, `descriptor-stress`, `rowstripe`, `crossstripe`,
      `fullbarrier`, `update-twostage`, and `pipeline-switch-drain`
---

## Closed Since Last Checkpoint (2026-05-26)

- ~~E2E runner shutdown/destructor hang~~: tracked as a known follow-up; not a
  Phase 3-SW correctness issue. Will be addressed when runner lifecycle is
  refactored for Phase 4 test harness.
- ~~`SampleFirstReadyOutput` race~~: replaced by `SubmitToken`/`FetchResult` sentinel
  protocol in all Phase 3 test paths. Verified on Node_H200 2026-05-26.
- ~~Phase 3 E2E harness in production main~~: extracted to
  `tests/phase3_e2e_runner.cu`; `src/main.cu` now starts only the daemon/self-test
  path.
- ~~Output movement coupled to `TEST_OUTPUT_VALUE = 2.0` on production path~~:
  `MoveDataToHost` (renamed from `MoveDataToHostAndCompare`) calls `ResultStore::Put`
  instead of `CompareResults`. `CompareResults` retained as test-only utility.
- ~~Phase 3C multi-stage not started~~: baseline live; `MatrixSum -> SiLU` (TileLocal)
  verified on Node_H200 2026-05-26.
- ~~Phase 2.5 I/O not implemented~~: `SubmitToken`/`FetchResult`/`ResultStore` fully
  implemented and verified on Node_H200 2026-05-26.
- Token metadata compatibility policy (Task 14): policy written and documented.
