# Phase 3 Progress

**Status: IN PROGRESS**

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
- [ ] Actually dispatch stages 1..n-1 — currently only `stages[0]` is used to set
      `func_type`/`directive_type`; runtime silently runs single-stage even when the
      descriptor carries `n_stages > 1`. Owned by Phase 3C (Tasks 9 + 11).

### ScoreBoardWatcher Changes (scheduler_daemons.cu)
- [ ] (Phase 3C: multi-stage) detect per-tile/row/col readiness per `StageDependency`
- [ ] (Phase 3C: multi-stage) scan per-ScoreBoard `JobWaitingList` (1D mixed pool); for
      each entry evaluate `sb->stage_snapshot[stage_idx-1].dep` against tile coords on
      the `Job`; promote ready entries into
      `PromotionQueue[tile_idx % N_WORKERS_PER_DEVICE]` and decrement WaitingList
      `count` (G4: dual SPSC, no CAS)
- [ ] (Phase 3C: multi-stage) mark `B_READY` on final-stage completion (G3); WaitingList
      capacity recycles implicitly via FIFO drain — no per-batch slot release

### Worker Loop Changes (workers.cuh / src/workers.cu)
- [ ] (Phase 3C: multi-stage) add per-worker `PromotionQueue` — identical struct
      layout to `JobQueue` (`Slot[CAP]` + `capacity` + `head` + `tail` + atomic
      `count`)
- [ ] (Phase 3C: multi-stage) asymmetric drain: fully drain `PromotionQueue`, then pop
      ONE from `ReadyQueue`, then re-check `PromotionQueue` (G4)

### JobIssuer Multi-Stage Path (scheduler_daemons.cu)
- [ ] (Phase 3C: multi-stage) stage-0 jobs → `ReadyQueue[worker_id]` (existing path)
- [ ] (Phase 3C: multi-stage) stage-1+ jobs → `JobWaitingList` on target ScoreBoard
      (1D mixed pool, FIFO enqueue, atomic `count++`); prebuilt only, never revisited
- [ ] (Phase 3C: multi-stage) backpressure: `try_enqueue` on WaitingList fails when
      `count == capacity` — natural stall, no per-batch admission counter

### Pre-3C Patches (close before Task 9)
- [x] `ApplySetPipeline` rejects `n_stages > 1` with `InvalidPayload` until
      Phase 3C lands. `src/coordinate_daemons.cu` lines 11-15. Prevents the
      "silent stage-0 only, `B_READY` marked as if final" failure mode.
      Verified via container compile + contract tests 2026-05-25.
- [x] `ApplySetPipeline` validates `MAX_BARRIER_FREE_DEPTH` (G8): walks `stages[]`
      counting consecutive non-`FullBarrier` runs, rejects with `InvalidPayload`
      if any run exceeds the cap (= 2). `src/coordinate_daemons.cu` lines 17-30.
- [x] `SendCommand` claim loop accepts both `ready==0` and `ready==2`; resets the
      slot to `ready=0` before write. `src/device_agent.cu` `SendCommand`. Frees
      timed-out-then-completed slots so they no longer strand until full HCQ
      wraparound (G1).
- [x] Task 8 formal two-pipeline test (real output-diff): controlled fixture
      uses `TEST_INPUT_VALUE = 1.0` and expert 1 weights = 1.0, giving
      closed-form `MatrixSum -> 2.0` and `Gemm -> EXPERT_DIM_0 = 8192`.
      `TAPID_PHASE3_TWO_PIPELINE=1` sets each pipeline, waits for in-flight
      drain, DtoH-samples `output[0]` from the first `B_READY`
      `TokenOutBuffer` via new `DeviceAgent::SampleFirstReadyOutput` +
      `HostScheduler::SampleFirstReadyOutput`, asserts both values match
      within tolerance AND are distinguishable. Prints `PASS=yes/NO`.
      Compile + static-asserts green via container; Node_H200 run owed for
      the actual PASS evidence.
- [x] G6 stress: `TAPID_PHASE3_DESCRIPTOR_STRESS=1` env path runs 16 ×
      (`set_pipeline` + `update_directive`) then sends an `n_stages > 1` payload
      and asserts the Phase 3C gate returns `InvalidPayload`. Lives in
      `src/main.cu`. Companion static asserts added to `tests/phase3_contracts.cu`
      lock the constants and `JobQueue` layout the Phase 3C patch path relies on.
- [ ] Add `JobWaitingList` + `PromotionQueue` type definitions in
      `include/buffer_types.cuh` (aliases / clones of `JobQueue`) and verify HBM
      budget: `N_SCORE_BOARD × sizeof(JobQueue) + N_WORKERS_PER_DEVICE ×
      sizeof(JobQueue)` fits H200 headroom at `JOBQUEUE_CAPACITY = 128`. Owned by
      Task 9.
- [ ] **Node_H200 re-verification owed:** rerun `make ...` and
      `TAPID_PHASE3_EXERCISE_COMMANDS=1`, plus `TAPID_PHASE3_TWO_PIPELINE=1` and
      `TAPID_PHASE3_DESCRIPTOR_STRESS=1` against the patched code. Workstation
      verification used `docker run nvidia/cuda:12.3.1-devel-ubuntu22.04`
      (compile + static-assert run only — no GPU available locally).

### DeviceAgent Changes (device_agent.cu)
- [x] Allocate pinned `PipelineDescriptor` (cudaHostAllocMapped)
- [x] Allocate pinned `HostCommandQueue`
- [x] Initialize PipelineDescriptor: null state (n_stages=0) long-term; pre-Python era
      installs default full-layer demo pipeline with dummy inputs (D10)
- [x] Add host command serialization thread + `SendCommand()` method
- [x] Wire `pipeline*` and `hcq*` into `DeviceConfig`

### HostScheduler Changes (host_scheduler.cu)
- [x] `set_pipeline(stages)` → serializes `SetPipelinePayload`, calls `SendCommand`
- [x] `update_directive(stage_idx, params)` → serializes `UpdateDirectivePayload`

### Tests
- [x] Existing single-stage tests pass with default pipeline (no host set_pipeline call)
- [x] `set_pipeline` call mid-run updates kernel correctly (verify via output values)
- [x] `update_directive` changes tiling params without restart

## Verification Evidence

- 2026-05-25 on Node_H200: `make clean all test-contracts test-device-agent-contracts test-decoder-contracts test-host-command-contracts test-daemon-layout test-jobissuer-pipeline-source test-command-exercise-source` passed with CUDA 13.0 `nvcc`.
- 2026-05-25 on Node_H200: `timeout 30s env TAPID_PHASE3_EXERCISE_COMMANDS=1 ./build/tapid_test 0 1 2` returned `set_pipeline result=1` and `update_directive result=1`; the run was stopped by timeout because the daemon is persistent, and emitted repeated GPU output `PASS` lines before termination.
- Post-run `nvidia-smi` showed no leftover compute processes and idle GPUs.
- 2026-05-25 reconciliation (code-read only, no `nvcc` on workstation): confirmed
  runtime remains single-stage despite multi-stage-capable descriptor; identified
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
       correctly returns `InvalidPayload` (= `3`).
  Sampler tuning note: initial sampler used 10ms polling × 50 retries and
  failed to catch the brief B_READY/B_INUSE window; bumped to 1ms polling ×
  2000 retries (max ~2s wait) with a status histogram on timeout so future
  failures are diagnosable.
