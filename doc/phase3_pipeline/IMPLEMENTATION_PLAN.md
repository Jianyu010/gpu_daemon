# Phase 3 Pipeline Implementation Plan

> **Planning-only document:** this file describes implementation work. `ROADMAP.md` is
> the source of truth for architectural decisions; this plan mirrors those decisions and
> calls out remaining implementation-time checks.

## Goal

Turn the current single-stage, token-carried `FuncType` execution path into a runtime
pipeline control layer. The host should be able to update pipeline stages and per-stage
directives through a shared command queue, while device daemons apply those updates
without relaunching the persistent kernel.

## Current Baseline

The repository currently has:

- Persistent mega-kernel dispatch in `omni_entry`.
- Six daemon blocks: `JobIssuer`, `ScoreBoardWatcher`, `HelpRequester`,
  `HelpRequestTracker`, `HelpProvider`, `HelpGrantTracker`.
- Worker blocks starting at block offset `6`.
- Worker-side `WorkerDispatch(FuncType, ...)`.
- Issuer-side `ControlDispatch(DirectiveType, ...)`.
- `FuncType` and `DirectiveType` carried on `TokenInBuffer`, copied to
  `TokenOutBuffer`, and copied again into each `Job`.

The repository does not yet have:

- `StageDirective`.
- `PipelineDescriptor`.
- `HostCommand` or `HostCommandQueue`.
- `HostCommandDecoder`.
- `pipeline` or `hcq` pointers in `DeviceConfig`.
- Host-facing `SendCommand`, `set_pipeline`, or `update_directive`.
- Multi-stage buffer chaining.

## Non-Goals For Phase 3

- Do not implement the Phase 4 event system.
- Do not implement Python bindings.
- Do not implement cross-node transport.
- Do not implement collective communication (AllReduce, AllToAll, AllScatter) — these
  are eliminated by design (see OVERVIEW.md § Cross-GPU Communication Model).
- Do not wire `peer_sb` pointer arrays or `BatchContext` for live cross-GPU routing —
  that is Phase 4. Do add `peer_sb` and `BatchContext` struct definitions to
  `buffer_types.cuh` and `device_config.cuh` so Phase 4 does not require rework.
- Do not add new compute kernels unless a later decision explicitly requires one for
  verification. D13 is resolved by `Job.accumulate`, not by a new `FuncType::PartialAdd`
  kernel.
- Do not remove token-carried `func_type`/`directive_type` until the compatibility
  policy is decided.

## Decision Gates

The ROADMAP is the source of truth for decisions. This table mirrors the currently
resolved gates so implementation tasks do not need to re-derive them.

| ID | Decision | Why It Matters | Blocks |
| --- | --- | --- | --- |
| D1 | Is Phase 3A allowed to be single-stage only? | **RESOLVED: multi-stage-capable path immediately (Option B).** `JobIssuer`, `ScoreBoard`, buffers, and command handling shaped for `n_stages > 1` from the start. | — |
| D2 | Stage chaining model. | **RESOLVED: non-strict sequential enqueue by batch with smart blocking.** `JobIssuer` enqueues all stages/tiles per batch upfront; blocked jobs skipped by workers; `ScoreBoardWatcher` lifts block flags on readiness. "Always-working workers" design. | — |
| D3 | Intermediate buffer strategy. | **RESOLVED: three-tier (IntermediateBuffer HBM pool).** | — |
| D4 | Pipeline descriptor ownership. | **RESOLVED: per-device `PipelineDescriptor`; `HostScheduler` fans out.** Each `DeviceAgent` owns its descriptor. `SET_PIPELINE`/`UPDATE_DIRECTIVE` iterate all agents. | — |
| D5 | Host command producer location. | **RESOLVED: HostScheduler global API; DeviceAgent per-device queue.** | — |
| D6 | Command queue shape. | **RESOLVED: scan-all fixed slots, SPSC.** | — |
| D7 | Command acknowledgement semantics. | **RESOLVED: status-bearing blocking completion (Option C).** Host waits for `ready==2` with configurable timeout; result code distinguishes success, validation failure, and unknown command type. | — |
| D8 | `CMD_PAYLOAD_BYTES` and max stage count. | **RESOLVED: MAX_PIPELINE_STAGES=16, CMD_PAYLOAD_BYTES=328.** Shape arrays removed from static payload (G2); `sizeof(SetPipelinePayload)` = 4 + 16×20 = 324 → 328. | — |
| D9 | Consistency protocol. | **RESOLVED: seqlock.** | — |
| D10 | Startup pipeline policy. | **RESOLVED: long-term null stage; pre-Python compatibility installs a default full-layer demo pipeline and dummy inputs.** Token metadata remains compatibility/debug only until Task 14. | — |
| D11 | Verification strategy. | **RESOLVED: comprehensive output-value, trace, invalid-command, blocked-job, and buffer-reuse checks.** | — |
| D12 | Doc update timing. | **RESOLVED: continuous.** | — |
| D13 | AllReduce partial accumulation mechanism. | **RESOLVED: atomicAdd via `Job.accumulate` flag — no new `FuncType`.** Workers use `atomicAdd` when flag set; plain store otherwise. Communication implicit in `job.output` P2P address. | Task 1 (add `accumulate` field to `Job`) |

## Phase 3A - Descriptor And Command Foundations

Purpose: add the data model and memory wiring needed for runtime pipeline control, while
preserving a compatibility startup path until the default full-layer demo pipeline is in
place.

### Task 1: Define Pipeline And Command Data Contracts

**Files:**
- Modify: `include/config.cuh`
- Modify: `include/buffer_types.cuh`
- Review: `doc/phase3_pipeline/impl_pipeline_descriptor.md`
- Review: `doc/phase3_pipeline/impl_host_command_decoder.md`

**Work:**
- Add constants for maximum pipeline stages, command queue depth, and command payload
  size only after D8 is resolved.
- Add `KernelParams` union (GemmParams, NormParams, ActParams, CommParams branches),
  `StageDirective` (with `StageDependency dep` field and `KernelParams params` union),
  `PipelineDescriptor`, payload structs, `HostCommand`, and `HostCommandQueue`.
- Add `BatchContext` struct (seq_len, batch_size, n_tokens_per_expert[], seqlock version)
  to `buffer_types.cuh`. Wire pointer into `DeviceConfig` — no live data written yet.
- Add `ScoreBoard** peer_sb[N_DEVICES]` to `DeviceConfig` struct — null-initialized,
  populated in Phase 4. Defining it now prevents Phase 4 struct layout changes.
- Add `uint8_t accumulate` to `Job` for D13 (`0 = plain store`, `1 = atomicAdd`).
- Preserve existing `FuncType` and `DirectiveType` enum values unless a compatibility
  decision explicitly says otherwise.
- Do not add `FuncType::PartialAdd`; D13 uses `Job.accumulate`.
- Ensure any host/device shared atomic uses `cuda::thread_scope_system`.

**Decision gates:** D8, D9, D13.

**Validation:**
- Build with `make`.
- Confirm `sizeof(SetPipelinePayload) <= CMD_PAYLOAD_BYTES` if the command format uses
  fixed payload bytes.
- Confirm the plan does not silently reduce the effective max stage count.

### Task 2: Wire Descriptor And Command Queue Into DeviceConfig

**Files:**
- Modify: `include/device_config.cuh`
- Modify: `include/device_agent.cuh`
- Modify: `src/device_agent.cu`
- Modify: `src/host_scheduler.cu`

**Work:**
- Add `PipelineDescriptor* pipeline`.
- Add `HostCommandQueue* hcq`.
- Allocate host-pinned mapped storage for the descriptor and command queue.
- Obtain device-visible pointers with the same pinned-mapped pattern used by
  `HostMemcpyQueue` and `HostDrainSignal`.
- Initialize all command slots to empty/consumed according to D7.
- Initialize the descriptor according to D10: null state when no default demo pipeline is
  installed; otherwise a compatibility default full-layer demo pipeline.
- Upload pointers through `DeviceConfig`.

**Decision gates:** D4, D7, D10.

**Validation:**
- Build with `make`.
- Add a host-side debug print or existing status check extension for D11 trace evidence.
- Confirm each logical device receives its own per-device descriptor pointer, and that
  `HostScheduler` fans out global pipeline commands to all relevant agents.

### Task 3: Normalize Daemon Block Numbering

**Files:**
- Modify: `include/config.cuh`
- Modify: `include/device_agent.cuh`
- Modify: `src/device_agent.cu`
- Review: comments in `doc/architecture.md`

**Work:**
- Introduce a named daemon-block count constant if one is not present.
- Replace hardcoded worker offset `6` with the named constant.
- Add a placeholder block case for `HostCommandDecoder` only after Task 4 defines the
  function boundary.
- Keep old `daemon_kernel` comments from misleading future work, or mark it as legacy
  if it is still unused.

**Decision gates:** none; `HostCommandDecoder` is part of Phase 3.

**Validation:**
- Build with `make`.
- Confirm launch block count is `N_DAEMON_BLOCKS + N_WORKERS_PER_DEVICE`.
- Confirm worker id calculation is `role - N_DAEMON_BLOCKS`.

### Task 4: Define HostCommandDecoder Boundary

**Files:**
- Modify: `include/coordinate_daemons.cuh`
- Modify: `src/coordinate_daemons.cu`
- Modify: `src/device_agent.cu`

**Work:**
- Add `HostCommandDecoder()` as a daemon function.
- Add command apply helpers for `SET_PIPELINE` and `UPDATE_DIRECTIVE`.
- Leave `UPDATE_EVENT` and `REGISTER_EVENT` as rejected/unsupported Phase 4 commands,
  returning `ERR_INVALID_TYPE`.
- Add block dispatch from `omni_entry`.
- Bad commands set the D7 command result code; they do not mutate descriptor state or
  stop the daemon.

**Decision gates:** D5, D6, D7, D9.

**Validation:**
- Build with `make`.
- Verify no worker block is lost after adding the decoder block.
- Verify unsupported command types cannot silently mutate descriptor state.

## Phase 3B - Runtime Pipeline Foundation

Purpose: prove `JobIssuer` can read a stable runtime descriptor snapshot and enqueue
jobs using descriptor-provided function/directive metadata. The path is multi-stage
capable from the start, even if the first smoke test uses a small compatibility pipeline.

### Task 5: Add Descriptor Snapshot Read In JobIssuer

**Files:**
- Modify: `src/scheduler_daemons.cu`
- Optionally modify: `include/scheduler_daemons.cuh`

**Work:**
- Add a small device helper to read a stable `PipelineDescriptor` snapshot via seqlock
  (acquire v1, read all `n_stages` entries, fence, acquire v2; retry if odd or changed).
- Read all `n_stages` stages from the snapshot — multi-stage from the start (D1 resolved).
- Replace `j.func_type = this_buffer_out->func_type` with descriptor-derived
  `j.func_type` once the descriptor is non-null (startup compatibility protected by the
  D10 default demo pipeline).
- Replace `j.directive_type = this_buffer_out->directive_type` with descriptor-derived
  `j.directive_type` and `j.dep` from `StageDirective.dep`.
- Continue using existing `ControlDispatch` for tile bounds.

**Decision gates:** D9, D10.

**Validation:**
- Build with `make`.
- Run the existing hardware smoke command if available.
- Confirm output behavior still matches the selected default pipeline.

### Task 6: Implement Host Command Write Path

**Files:**
- Modify: `include/device_agent.cuh`
- Modify: `src/device_agent.cu`
- Modify: `include/host_scheduler.cuh`
- Modify: `src/host_scheduler.cu`

**Work:**
- Add a host method that serializes a command into `HostCommandQueue`.
- Expose `set_pipeline(...)` and `update_directive(...)` through `HostScheduler`, with
  per-device sends delegated to `DeviceAgent`.
- Block for status-bearing completion with a configurable timeout.
- Treat a full queue as retry-until-timeout, then return a timeout result.
- Fan out commands to all relevant `DeviceAgent` instances according to D4.

**Decision gates:** D4, D5, D6, D7, D8.

**Validation:**
- Build with `make`.
- Add a minimal host-only serialization check if the build/test framework permits it.
- Verify a command transitions through the expected ready states and returns the expected
  status/result code during a running kernel.

### Task 7: Add A Developer-Facing Command Exercise Path

**Files:**
- Modify: `src/main.cu`, or create a dedicated test/demo entry point if preferred.
- Modify: `README.md` only if D12 says docs should be updated with each task.

**Work:**
- Provide a way to issue `set_pipeline` and `update_directive` while the daemon is
  running.
- Keep this path narrow: it should exercise Phase 3 command transport, not become the
  Python API.
- Use D7 status-bearing completion to make command timing deterministic enough for tests.

**Decision gates:** D5, D7, D11.

**Validation:**
- Build with `make`.
- Run the demo on the CUDA environment.
- Confirm the daemon remains alive after the command is consumed.

### Task 8: Verify Runtime Pipeline Switching

**Files:**
- Modify or create test/demo files according to D11's comprehensive validation strategy.
- Review: `src/kernels/matrix_sum.cu`, `src/kernels/activations.cu`,
  `src/kernels/gemm.cu`, `src/kernels/softmax.cu`

**Work:**
- Choose two already-compiled pipeline definitions whose outputs can be distinguished
  reliably. A single-stage compatibility pipeline is acceptable for the first smoke test
  only if the implementation path remains multi-stage capable.
- Issue a pipeline update from one definition to the other during runtime.
- Confirm newly issued batches use the new descriptor and older in-flight work remains
  valid.
- Document whether descriptor updates apply per new input buffer, per scoreboard, or
  immediately for all future job enqueue attempts.

**Decision gates:** D10, D11.

**Validation:**
- Hardware smoke test on at least one supported CUDA setup.
- Record command ack and output evidence in `doc/phase3_pipeline/PROGRESS.md` if D12
  chooses continuous docs.

## Phase 3C - Multi-Stage Pipeline Execution

Purpose: support `n_stages > 1`. This phase must not start until the chaining and
intermediate buffer decisions are explicit.

### Task 9: Implement Stage Execution State

**Files:**
- Modify: `include/buffer_types.cuh`
- Modify: `doc/phase3_pipeline/OVERVIEW.md` if D12 chooses continuous docs.

**Work:**
- Add `current_stage` and `n_stages` to `ScoreBoard`.
- Add per-stage records for runtime shape, tile-grid dimensions, intermediate-buffer
  offsets, and an epoch-like identifier for stage/batch observation tracking.
- Keep one scoreboard tracking the token batch through the stage chain, extended with
  exact tile completion and derived row/column readiness state.
- Treat `n_jobs_finished` as an aggregate only; dependent issue/unblocking uses the exact
  tile/stripe readiness state from G8.

**Decision gates:** D2, D3.

**Validation:**
- Static review against ScoreBoardWatcher and HelpRequester assumptions.
- Confirm hotspot detection remains meaningful when multiple stages may occupy
  scoreboards for the same token.

### Task 10: Implement Intermediate Buffer Policy

**Files:**
- Modify: `include/buffer_types.cuh`
- Modify: `include/device_agent.cuh`
- Modify: `src/device_agent.cu`
- Modify: `src/scheduler_daemons.cu`

**Work:**
- Implement the D3/G8 buffer model: `IntermediateBuffer` is device-only HBM allocated
  with `cudaMalloc`.
- Allocate `MAX_BARRIER_FREE_DEPTH + 1` buffers per relevant in-flight context. With
  `MAX_BARRIER_FREE_DEPTH = 2`, the Phase 3 target is three intermediate buffers.
- Ensure `TokenInBuffer` and `TokenOutBuffer` remain host-boundary structures only; no
  intermediate stage should expose host-visible completion metadata.
- Define lifecycle and reuse rules so repeated batches cannot read stale intermediate
  tiles.

**Decision gates:** D2, D3.

**Validation:**
- Build with `make`.
- Add lifecycle tracing or assertions if D11 includes status tracing.
- Confirm host `MoveOut` cannot consume non-final stage outputs.

### Task 11: Rework Stage Advancement

**Files:**
- Modify: `src/scheduler_daemons.cu`
- Optionally modify: `include/scheduler_daemons.cuh`

**Work:**
- Implement `ScoreBoardWatcher` tile-readiness tracking for all `StageDependency` types:
  per-tile completion bits (`TileLocal`), per-row counters (`RowStripe`), per-row + per-column
  counters (`CrossStripe`), aggregate count (`FullBarrier`).
- When a dependency condition is satisfied, clear the `blocked` flag on the corresponding
  stage-k jobs already enqueued in `JobQueue`. `ScoreBoardWatcher` lifts blocks;
  `JobIssuer` is the sole job creator (D2/G4 resolved — no re-issue per stage).
- Increment `ScoreBoard.current_stage` bookkeeping as each stage's tiles complete.
- On final-stage completion (`current_stage == n_stages - 1`): mark `B_READY`.

**Decision gates:** D2, D3.

**Validation:**
- Build with `make`.
- Run a two-stage pipeline smoke test.
- Confirm final output becomes `B_READY` only after the final stage.

### Task 12: Multi-Stage Directive And Shape Semantics

**Files:**
- Modify: `src/scheduler_daemons.cu`
- Modify: kernel-specific validation helpers if introduced.

**Work:**
- Implement static descriptor plus JIT runtime shape records from G2.
- Compute per-stage runtime extents when each concrete batch arrives, including routed
  token counts, tile-grid dimensions, and intermediate-buffer write offsets.
- Validate static stage compatibility before publishing `SET_PIPELINE` where possible;
  validate runtime extents when the batch becomes concrete.
- Return status-bearing command errors for invalid static payloads and ensure invalid
  runtime sequences do not poison the active descriptor.

**Decision gates:** D2, D3, D7, D11.

**Validation:**
- Add tests for invalid stage sequence rejection through D7 status codes.
- Confirm invalid commands do not poison the active descriptor.

### Task 13: Verify Multi-Stage Execution

**Files:**
- Test/demo location depends on D11.
- Modify: `doc/phase3_pipeline/PROGRESS.md` if D12 chooses continuous docs.

**Work:**
- Run a two-stage pipeline with distinguishable expected output.
- Run a descriptor update from one two-stage pipeline to another.
- Verify in-flight token behavior at update boundary.
- Verify no input/output/intermediate buffer leaks under repeated batches.

**Decision gates:** D11, D12.

**Validation:**
- Hardware smoke test with repeated updates.
- Capture status evidence sufficient for future regression work.

## Phase 3D - Cleanup, Compatibility, And Documentation

Purpose: make Phase 3 usable by the next phase without leaving hidden compatibility
traps.

### Task 14: Compatibility Policy For Token Metadata

**Files:**
- Modify: `include/buffer_types.cuh`
- Modify: `src/scheduler_daemons.cu`
- Modify: `src/host_scheduler.cu`
- Modify: `src/device_agent.cu`

**Work:**
- Decide whether `TokenInBuffer.func_type` and `TokenOutBuffer.func_type` remain as
  compatibility/debug fields, are ignored, or are removed.
- Decide the same for `directive_type`.
- If retained, document exactly which source of truth wins when token metadata and
  pipeline descriptor disagree.

**Decision gates:** D10.

**Validation:**
- Build with `make`.
- Run compatibility smoke tests from the D11 comprehensive verification set.

### Task 15: Update Phase 3 Docs And Roadmap

**Files:**
- Modify: `doc/phase3_pipeline/PROGRESS.md`
- Modify: `doc/phase3_pipeline/OVERVIEW.md`
- Modify: `doc/phase3_pipeline/ROADMAP.md`
- Optionally modify: `doc/architecture.md` only if a foundational decision changes.

**Work:**
- Mark completed tasks only after verification evidence exists.
- Move decisions from unresolved to resolved only when an explicit decision exists.
- Keep `doc/architecture.md` immutable unless Phase 3 changes a permanent design
  principle.

**Decision gates:** D12.

**Validation:**
- Run `python3 doc/build_html.py` only if docs HTML regeneration is part of the current
  documentation workflow.
- Confirm generated HTML, if any, is intentional.

## Suggested Implementation Order

This order follows the resolved ROADMAP decisions:

1. Complete Tasks 1-4: data contracts, descriptor/queue wiring, daemon numbering, and
   `HostCommandDecoder`.
2. Complete Tasks 5-8: descriptor snapshot reads, host command write path, developer
   exercise path, and runtime pipeline switching verification.
3. Complete Tasks 9-13: stage execution state, intermediate buffers, smart unblocking,
   JIT shape semantics, and multi-stage verification.
4. Complete Tasks 14-15: token metadata cleanup policy and continuous documentation
   updates after verification evidence exists.

## Minimal Phase 3A Exit Criteria

Phase 3A can be considered complete only when:

- A running daemon has `PipelineDescriptor` and `HostCommandQueue` wired through
  `DeviceConfig`.
- `HostCommandDecoder` consumes at least `SET_PIPELINE` or `UPDATE_DIRECTIVE`.
- `JobIssuer` reads stage metadata from `PipelineDescriptor`, not token metadata.
- A runtime command changes the pipeline definition or directive used by newly issued
  work.
- Startup null/default-demo behavior follows D10.
- Status-bearing acknowledgement/error semantics are documented and tested.

## Full Phase 3 Exit Criteria

Full Phase 3 can be considered complete only when:

- `n_stages > 1` is supported according to the selected chaining model.
- Intermediate buffers cannot be consumed by the host as final outputs.
- Descriptor updates are atomic from the perspective of `JobIssuer`.
- Invalid pipeline commands are rejected or safely ignored according to documented
  command semantics.
- Hardware smoke evidence exists for default startup, runtime pipeline update, blocked
  job unblocking, invalid-command status, buffer reuse, and at least one multi-stage
  pipeline.
- `PROGRESS.md` and `ROADMAP.md` match the implemented state.
