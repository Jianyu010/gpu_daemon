# Phase 3-SW — Host-Side Pipeline Switch Admission Barrier

## Why This Patch Exists

### Problem: opportunistic-switch semantics

Before this patch, `SET_PIPELINE` and `UPDATE_DIRECTIVE` commands update the
`PipelineDescriptor` immediately under a seqlock. `JobIssuer` reads the descriptor
once per batch at `ReadPipelineSnapshot`. The switch boundary is therefore an
internal scheduling boundary, not a host-visible input boundary:

- A token already sitting in a `B_READY` `TokenInBuffer` slot when `set_pipeline()`
  is called will use whichever pipeline `JobIssuer` snapshots next.
- A token still in a host queue may also use the new pipeline if the command reaches
  `HostCommandDecoder` before that token reaches `ReadPipelineSnapshot`.
- The host cannot currently say: "all tokens accepted after this call use the new
  pipeline, and no pre-existing ready input will be admitted after the descriptor
  changes."

The intended Phase 3-SW behavior is **Contract A: post-barrier inputs use the new
pipeline**. This is weaker than full global drain, but sufficient for Phase 3 because
already-issued batches carry immutable per-batch snapshots in `ScoreBoard.stage_snapshot[]`.

---

## Contract A: Host-Side Input Admission Barrier

`set_pipeline()` and `update_directive()` should run this host-side sequence:

1. Block new host input admission.
2. Wait for host-side accepted input queues to drain.
3. Wait until no `TokenInBuffer` is `B_READY` or `B_FILLING`.
4. Submit the pipeline command to the GPU.
5. Wait for GPU acknowledgement that the descriptor update completed.
6. Unblock host input admission.

After the call returns:

- Any token accepted after the call returns must use the new pipeline.
- Tokens already snapshotted before the barrier may continue with the old pipeline.
- `B_INUSE` input buffers are allowed during the switch because their batch has already
  crossed the `JobIssuer` snapshot boundary; all stage jobs use either queued job fields
  or the immutable `ScoreBoard.stage_snapshot[]`.

This deliberately does **not** wait for all scoreboards to become idle. Full scoreboard
drain is Contract B and is not required for Phase 3-SW.

### Boundary Semantics

| Token/input state while host switch barrier is active | Which pipeline |
|---|---|
| Not yet accepted by host admission | New pipeline after barrier opens |
| Waiting in `HostScheduler::feeder_queue_` | Old/previous accepted work; must drain before descriptor update |
| Waiting in `DeviceAgent::token_queue_` | Old/previous accepted work; must drain before descriptor update |
| `TokenInBuffer.status == B_FILLING` | Host feeder is still copying accepted input; wait |
| `TokenInBuffer.status == B_READY` | Not snapshotted yet; wait until JobIssuer consumes it |
| `TokenInBuffer.status == B_INUSE` | Already snapshotted/issued; do not wait |
| ScoreBoard `in_use == 1` | Already snapshotted/issued; do not wait |
| Submitted after `set_pipeline()` returns | New pipeline, guaranteed |

---

## Host Barrier State

The switch should be represented by host-owned admission state, not by a device-side
scoreboard drain flag.

Recommended minimal shape:

```cpp
// HostScheduler
std::mutex admission_mutex_;
std::condition_variable admission_cv_;
bool input_admission_blocked_{false};

// Optional monotonically increasing counter for tests and logging.
uint64_t pipeline_switch_epoch_{0};
```

`SubmitToken()` should take the admission mutex and wait while
`input_admission_blocked_ == true` before enqueueing into `feeder_queue_`.

The switch path should set `input_admission_blocked_ = true`, wait for the already
accepted input path to drain, submit the GPU command, then set
`input_admission_blocked_ = false` and notify waiters.

---

## Required Drain Observations

The host switch path must observe all input queues and input-buffer rings that can
contain accepted-but-unsnapshotted work.

### HostScheduler feeder queue

Wait until `feeder_queue_.empty()`.

This covers requests accepted by `SubmitToken()` but not yet routed to a `DeviceAgent`.

### DeviceAgent token queue

Wait until every `DeviceAgent::TokenQueueSize() == 0`.

This covers requests already routed to a device but not yet copied into a
`TokenInBuffer`.

### TokenInBuffer ring

Wait until every input buffer on every device has status other than `B_READY` and
`B_FILLING`.

This covers:

- `B_FILLING`: `DrainTokenQueue` is copying accepted input into HBM.
- `B_READY`: input is present in HBM but has not crossed `ReadPipelineSnapshot()` yet.

Do **not** wait on `B_INUSE`. `B_INUSE` means `JobIssuer` claimed the input. In the
current Phase 3 design, that batch will snapshot once and enqueue all stage jobs; a
later descriptor update cannot mutate its queued jobs or `ScoreBoard.stage_snapshot[]`.

---

## GPU Descriptor Acknowledgement

The existing `DeviceAgent::SendCommand()` / `HostCommandResult::Ok` path can be the
first acknowledgement mechanism:

```text
Host set_pipeline()
  -> block input admission
  -> wait input path drained to no B_READY/B_FILLING
  -> SendCommand(SetPipeline)
  -> HostCommandDecoder applies seqlock update
  -> command ready == 2 and result == Ok
  -> unblock input admission
```

If runtime observability needs to be stronger later, add a pinned-mapped event record:

```cpp
struct PipelineSwitchAck {
    cuda::atomic<uint32_t, cuda::thread_scope_system> sequence;
    cuda::atomic<uint32_t, cuda::thread_scope_system> descriptor_version;
    cuda::atomic<uint32_t, cuda::thread_scope_system> result;
};
```

That is optional for Phase 3-SW. The command result is enough to prove that the
descriptor write completed before host input admission reopens.

---

## `ApplyUpdateDirective` Barrier-Free Depth Revalidation

This part remains device-side and should stay in the patch.

Before Phase 3-SW, `ApplyUpdateDirective` changes `stages[stage_idx]` without
revalidating `MAX_BARRIER_FREE_DEPTH` for the full pipeline. An `update_directive`
call can introduce a new `StageDependency` value that creates a contiguous
non-`FullBarrier` run longer than the cap even if the original `set_pipeline` passed.

`ApplyUpdateDirective` should rebuild the effective stage array with the substituted
directive and walk it for barrier-free depth before applying the seqlock update.

---

## Files To Change

| File | Change |
|------|--------|
| `include/host_scheduler.cuh` | Add host admission barrier state and public/private drain helpers |
| `include/device_agent.cuh` | Add input-buffer status observation helper for host barrier |
| `src/host_scheduler.cu` | Block `SubmitToken`; implement switch barrier around `set_pipeline()` / `update_directive()` |
| `src/device_agent.cu` | Implement per-device token queue and input-ring drain observations |
| `src/coordinate_daemons.cu` | Keep seqlock update; add `update_directive` barrier-free-depth revalidation |
| `tests/phase3_e2e_runner.cu` | Replace device `drain_pending` test with host admission-barrier test |

Files that should **not** carry the main switch gate:

| File | Reason |
|------|--------|
| `include/buffer_types.cuh` | `PipelineDescriptor` should not need `drain_pending` for Contract A |
| `src/scheduler_daemons.cu` | `JobIssuer` already spins naturally when no `B_READY` input exists |
| `src/coordinate_daemons.cu` | `HostCommandDecoder` should not wait for scoreboards for Contract A |

---

## Implementation Steps

### Step 1: Replace Device-Side Drain With Host Admission Block

- Remove `PipelineDescriptor::drain_pending`.
- Remove the `JobIssuer` top-of-loop drain gate.
- Remove `HostCommandDecoder` scoreboard-drain loops from `ApplySetPipeline` and
  `ApplyUpdateDirective`.
- Keep the existing seqlock descriptor write path.

### Step 2: Add Host Admission Gate

- Add `input_admission_blocked_` guarded by `admission_mutex_`.
- `SubmitToken()` waits until `input_admission_blocked_ == false` before pushing into
  `feeder_queue_`.
- `set_pipeline()` and `update_directive()` set the flag before observing queue drain.

### Step 3: Add Drain Observation Helpers

HostScheduler should wait for:

```text
feeder_queue_.empty()
all DeviceAgent::TokenQueueSize() == 0
all DeviceAgent input buffers have status != B_READY and status != B_FILLING
```

Add a `DeviceAgent` helper such as:

```cpp
bool DeviceAgent::HasUnissuedInput() const;
```

It should scan `h_tib_[]` and return true if any status is `B_READY` or `B_FILLING`.

### Step 4: Sandwich Descriptor Update

Wrap both `set_pipeline()` and `update_directive()`:

```text
BlockInputAdmission()
WaitAcceptedInputDrained()
SendCommand(...)
UnblockInputAdmission()
```

Use RAII or a single cleanup path so admission is unblocked if `SendCommand()` returns
`Timeout` or `InvalidPayload`.

### Step 5: Test Contract A

The test should verify:

1. P1 sanity: MatrixSum gives 2.0.
2. Block starts while pre-switch tokens are already accepted.
3. `set_pipeline(P2)` waits until no `B_READY` / `B_FILLING` inputs remain.
4. Tokens submitted after `set_pipeline(P2)` returns all use P2.
5. Pre-switch tokens are valid P1 or P2 values, but not corruption.

The hard guarantee is post-return behavior. The observation of no `B_READY` /
`B_FILLING` is the implementation-specific drain check.

