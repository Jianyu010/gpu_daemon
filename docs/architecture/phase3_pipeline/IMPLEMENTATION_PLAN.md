# Phase 3 Pipeline Implementation Plan And Status

> **Canonical Phase 3 planning document:** this file now owns the roadmap, decision
> gates, implementation plan, and current status. `PROGRESS.md` remains the lightweight
> checklist/evidence log.

## Goal

Turn the current single-stage, token-carried `FuncType` execution path into a runtime
pipeline control layer. The host should be able to update pipeline stages and per-stage
directives through a shared command queue, while device daemons apply those updates
without relaunching the persistent kernel.

## Current Roadmap Status

| Segment | Outcome | Status | Remaining Open Decisions |
| --- | --- | --- | --- |
| 3A. Data contracts | Pipeline and command structures exist. | Verified on Node_H200 | — |
| 3B. Memory wiring | Descriptor and command queue are allocated and visible to device code. | Verified on Node_H200 | — |
| 3C. Decoder daemon | `HostCommandDecoder` consumes host commands and mutates descriptor state. | Verified on Node_H200 | — |
| 3D. Runtime pipeline foundation | `JobIssuer` issues work from a multi-stage-capable `PipelineDescriptor`. | Multi-stage (TileLocal) verified Node_H200 2026-05-26 | — |
| 3E. Host command API | Host can send `set_pipeline` and `update_directive`. | Verified on Node_H200 | — |
| 3F. Multi-stage execution | `n_stages > 1` executes correctly with smart blocking and per-tile readiness. | All dep types verified Node_H200 2026-05-26 | — |
| 3G. Cleanup and docs | Compatibility policy and progress docs are accurate. | Complete 2026-05-26 | — |
| 3H. Cross-GPU P2P wiring | `peer_sb`, `BatchContext`, JobIssuer cross-GPU routing. | Blocked (Phase 4+) | — |
| **3-SW. Pipeline switch admission barrier** | `set_pipeline`/`update_directive` block host input admission, wait for accepted-but-unsnapshotted input to drain, then update descriptor; post-return inputs use the new pipeline. | Implemented 2026-05-27; Node_H200 two-GPU functional E2E passed 2026-05-28; teardown hang remains | D14 |

## Latest Verification Evidence

- 2026-05-25 on Node_H200: `make clean all test-contracts test-device-agent-contracts
  test-decoder-contracts test-host-command-contracts test-daemon-layout
  test-jobissuer-pipeline-source test-command-exercise-source` passed with CUDA 13.0
  `nvcc`.
- 2026-05-25 on Node_H200: `timeout 30s env TAPID_PHASE3_EXERCISE_COMMANDS=1
  ./build/tapid_test 0 1 2` returned `set_pipeline result=1` and
  `update_directive result=1`, emitted repeated GPU output `PASS` lines, and was stopped
  by `timeout` because the daemon is persistent.
- 2026-05-26 on Node_H200 (Phase 3C + Phase 2.5 I/O live):
  - `TAPID_PHASE3_TWO_PIPELINE=1`: `MatrixSum sample=2 expected=2 match=yes`,
    `ElemMul sample=1 expected=1 match=yes`, `transition_observed=yes PASS=yes`.
  - `TAPID_PHASE3_MULTISTAGE=1`: `MatrixSum -> SiLU` two-stage,
    `SiLU(2.0)=1.76159 PASS=yes`. Sentinel via `SubmitToken`/`FetchResult`.
  - `TAPID_PHASE3_DESCRIPTOR_STRESS=1`: `ok=32/32 timeout=0 multi_stage_accepted=yes
    sample=1.76159 PASS=yes`.
  - All tests use `SubmitToken`/`FetchResult` sentinel protocol; `SampleFirstReadyOutput`
    no longer called from Phase 3 test paths.
- 2026-05-27 cleanup: Phase 3 E2E probes moved from `src/main.cu` to
  `tests/phase3_e2e_runner.cu`, built by `make phase3-e2e` as
  `build/phase3_e2e_runner`. Run with:
  `./build/phase3_e2e_runner <gpu0> <gpu1> <gpu2> --case multistage` or
  `--all`. Legacy `TAPID_PHASE3_*` env vars remain accepted by the runner only.
  `DeviceAgent::SampleFirstReadyOutput` and `HostScheduler::SampleFirstReadyOutput`
  were removed from runtime classes.
- 2026-05-28 on Node_H200 (`N_DEVICES=2`, GPUs 0 1, CUDA 13.0, `ARCH=sm_89`):
  clean build and all compile/source contract targets passed. Focused
  `pipeline-switch-drain` E2E printed P1 sanity `sample=2`, P2 sanity `sample=1`,
  `post-switch tokens 4/4`, and PASS. Full `--all` E2E printed PASS for `exercise`,
  `two-pipeline`, `multistage`, `descriptor-stress`, `rowstripe`, `crossstripe`,
  `fullbarrier`, `update-twostage`, and `pipeline-switch-drain`. Caveat: the runner
  hangs during teardown after printing all PASS lines and currently needs timeout/kill
  cleanup.
- Post-run `nvidia-smi` showed no leftover compute processes and idle GPUs.

## Initial Baseline

Before Phase 3 implementation, the repository had:

- Persistent mega-kernel dispatch in `omni_entry`.
- Six daemon blocks: `JobIssuer`, `ScoreBoardWatcher`, `HelpRequester`,
  `HelpRequestTracker`, `HelpProvider`, `HelpGrantTracker`.
- Worker blocks starting at block offset `6`.
- Worker-side `WorkerDispatch(FuncType, ...)`.
- Issuer-side `ControlDispatch(DirectiveType, ...)`.
- `FuncType` and `DirectiveType` carried on `TokenInBuffer`, copied to
  `TokenOutBuffer`, and copied again into each `Job`.

Before Phase 3 implementation, the repository did not yet have:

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

## Decision Ledger

### D1 - Phase 3A Scope: Single-Stage First Or Full Multi-Stage Immediately

**Open question:** Should the first implementation milestone support only
`stages[0]`, or should it support `n_stages > 1` from the start?

**Option A: single-stage first**
- Pros: proves descriptor, command queue, decoder, seqlock, and host command path with
  minimal scheduler disruption.
- Cons: requires a second pass through `ScoreBoardWatcher` and buffer lifecycle for
  multi-stage.

**Option B: full multi-stage immediately**
- Pros: avoids temporary single-stage-only semantics.
- Cons: couples descriptor transport with the hardest scheduling and buffer questions.

**Decided: implement a multi-stage-capable runtime path immediately (Option B).**

Phase 3 should not bake in a single-stage-only semantic. The initial executable pipeline
may still be a small/default pipeline for testability, but `JobIssuer`, `ScoreBoard`,
intermediate buffers, and command payload handling should be shaped around `n_stages > 1`
from the start.

**Current state:** resolved.

### D2 - Stage Chaining Model

**Question:** Should stages execute sequentially per token (one token traverses all
stages before the next token enters), or should different tokens be allowed to occupy
different stages simultaneously (pipelined)? Sequential fits the existing
scoreboard-per-batch model; pipelined offers higher throughput but requires separate
buffer sets and scoreboard tracking per in-flight token.

**Decided: non-strict sequential enqueue by input batch, with asynchronous queue
depletion across batches.**

For one arriving token batch, `JobIssuer` must enqueue all jobs for all tiles and all
stages belonging to that batch before moving on to the next batch. This ordering applies
to job issuance, not to worker completion. Workers may naturally execute different
batches at different stages at the same time because the job queues drain asynchronously.

Data-dependent stages such as GEMM/GEMV must not stall workers waiting on a row/column
stripe. The chosen mechanism (see G4 for full discussion) is a two-tier structure: a
per-ScoreBoard `JobWaitingList` holds prebuilt stage-1+ jobs until their
`StageDependency` is satisfied; `ScoreBoardWatcher` then promotes ready jobs into a
dedicated per-worker `PromotionQueue` (second SPSC ring) while stage-0 jobs continue
to flow through the existing `ReadyQueue`. Workers run an asymmetric drain
(`PromotionQueue` fully → one `ReadyQueue` pop → recheck). Blocked entries never enter
a worker queue, so the "always-working workers" invariant is structural rather than
guarded by skip logic.

**Current state:** resolved. This supersedes both the earlier strict "one token
traverses all stages before the next token enters" wording and the earlier "blocked
flag in a single per-worker JobQueue with skip-over" sketch.

### D3 - Intermediate Buffer Strategy

**Question:** Where does the output of stage k live before becoming input to stage k+1?
Options considered: reuse `TokenOutBuffer` (pinned-mapped, host-visible — creates PCIe
overhead and host buffer collision risk), pointer-swap between existing token buffers
(same problems), or a dedicated `IntermediateBuffer` pool. The key constraint is that
intermediate data must never be visible to the host as a final output, and inter-stage
accesses must not pay PCIe cost.

**Decided: three-tier memory architecture.**

```
TokenInBuffer  (cudaHostAllocMapped struct + cudaMalloc HBM matrix)
  — host→GPU boundary only; PCIe access for metadata is acceptable here
       ↓ stage 0 reads HBM matrix (fast); reads struct fields once (PCIe, one-time)
IntermediateBuffer[0 .. MAX_BARRIER_FREE_DEPTH]
  — cudaMalloc HBM only; plain float* + dims; no pinned struct, no status atomics
       ↓ all intermediate stages: pure HBM reads/writes, zero PCIe overhead
TokenOutBuffer (cudaHostAllocMapped struct + cudaMalloc HBM matrix)
  — GPU→host boundary only; ScoreBoardWatcher writes B_READY here (one PCIe write)
```

No ping-pong between `TokenInBuffer` and `TokenOutBuffer` even for `FullBarrier`
pipelines. All inter-stage data lives in `IntermediateBuffer` (HBM). PCIe touches
reduced to exactly two per token: one struct read at stage 0, one struct write at final
stage.

`IntermediateBuffer` pool size = `MAX_BARRIER_FREE_DEPTH + 1`, allocated once at
`DeviceAgent` init via `cudaMalloc`. `MAX_BARRIER_FREE_DEPTH = 2` compile-time constant
in `config.cuh`. Host validates `SET_PIPELINE` and rejects pipelines where the maximum
contiguous run of non-`FullBarrier` stages exceeds this depth.

`ScoreBoard.input` and `ScoreBoard.output` must accommodate both boundary buffer types
(`TokenInBuffer*`, `TokenOutBuffer*`) and intermediate buffer type (`float*` + dims).
`ScoreBoardWatcher` uses `current_stage` (G3) to determine which type applies on
completion and whether to mark `B_READY` (final stage) or advance to the next stage.

**Current state:** resolved.

### D4 - Pipeline Descriptor Ownership

**Question:** Is the active pipeline one shared descriptor for all logical devices,
or one descriptor per `DeviceAgent`? A shared descriptor means all devices see the same
pipeline but requires careful command ack and partial-update semantics across devices. A
per-device descriptor matches existing per-device config ownership and allows targeted
updates, but forces the host to fan out any global pipeline change to all agents.

**Clarified split: static descriptor vs active pipeline state.**

If "descriptor" means the static stage chain, the current decision is one logical
pipeline definition shared by all devices: all devices should respect the same stage
sequence. If "active pipeline" means the runtime progress of work through that chain,
then active state is per device: each device has its own loosely connected progress bars,
scoreboards, buffers, and queues, without strict lockstep across devices.

**Decided: per-device `PipelineDescriptor` (Option B). `HostScheduler` fans out.**

Each `DeviceAgent` allocates and owns its `PipelineDescriptor` (pinned-mapped). On
`SET_PIPELINE` or `UPDATE_DIRECTIVE`, `HostScheduler` iterates all relevant `DeviceAgent`
instances and calls their command API; each agent writes to its own descriptor. Matches
existing per-device ownership pattern (`DeviceConfig`, scoreboards, job queues). All
devices carry the same stage chain under normal operation; heterogeneous roles deferred
to Phase 4+.

**Current state:** resolved.

### D5 - Host Command API Owner

**Question:** Which host component owns command serialization — `DeviceAgent`,
`HostScheduler`, or a dedicated command service?

**Decided: layered ownership. `DeviceAgent` owns the device communication interface;
`HostScheduler` orchestrates by iterating those interfaces.**

`DeviceAgent` owns the per-device `HostCommandQueue` and exposes the API for sending
commands to its device. `HostScheduler` already owns all `DeviceAgent` instances and
coordinates cross-device operations, so global pipeline commands iterate over the
relevant agents and call their command API. Per-device targeted updates go through the
same `DeviceAgent` interface.

The "dedicated command service" option remains underspecified: unless it can avoid
iterating over `DeviceAgent` instances while still reaching all devices, it adds a layer
without changing the routing problem. Reconsider only when the Python bridge introduces
a concrete external API boundary.

**Current state:** resolved.

### D6 - Command Queue Shape

**Question:** How should host commands be queued between host producer and device
consumer? Options range from scan-all fixed slots (simple, no strict FIFO) to an SPSC
ring with head/tail (FIFO, cheap) to MPSC (supports concurrent producers). Key
considerations: command volume is low (user-initiated pipeline updates), only one host
thread produces commands, strict FIFO ordering is not required.

**Decided: scan-all fixed slots, SPSC (Option A).**

Host is sole producer; `HostCommandDecoder` is sole consumer. The corrected `SendCommand`
implementation scans all `CMD_QUEUE_DEPTH` slots for state 0 or 2 and claims with a
plain release-store (no CAS needed — SPSC). Decoder scans all slots each iteration.
Command volume is low (user-initiated pipeline updates only). FIFO ordering is not
required; all that matters is eventual consumption.

**Current state:** resolved.

### D7 - Acknowledgement And Error Semantics

**Question:** What does the host learn after posting a command? Fire-and-forget is
simplest but makes invalid commands hard to detect. Blocking ack (host waits for
`ready==2`) is easy to reason about. Status-bearing completion supports error codes and
a Python API but requires more fields.

**Decided: status-bearing completion (Option C).**

Pipeline commands are rare, and the later Python bridge needs robust feedback. The host
waits for command completion with a configurable timeout, and completion includes a result
code written by `HostCommandDecoder`. `ready==2` means the slot is complete and reusable;
the status/result field distinguishes success, validation failure, unknown command type,
and other decoder-side errors.

**Current state:** resolved.

### D8 - Payload Size And Max Stage Count

**Question:** How many stages must `SET_PIPELINE` support, and how large must
`CMD_PAYLOAD_BYTES` be to fit a full `SetPipelinePayload`? The original sketch used
`MAX_PIPELINE_STAGES = 16` and `CMD_PAYLOAD_BYTES = 128`, but these are inconsistent:
16 `StageDirective` entries overflow 128 bytes once alignment is accounted for.

**Decided: `MAX_PIPELINE_STAGES = 16`; command payload sizing follows the revised G2
runtime-shape decision.**

`sizeof(StageDirective)` = **20 bytes**: FuncType:1 + DirectiveType:1 + StageDependency:1
+ _pad:1 + KernelParams union:16 (union width = GemmParams = 3×uint32 + 4×uint8 = 16).

G2 no longer assumes all output extents are known at `SET_PIPELINE` time. Some shapes,
especially the number of tokens routed to a specific expert, are decided JIT. Therefore
static pipeline payloads should carry stage directives and compile-time/static shape
constraints only; per-batch extents, tile-grid counts, and intermediate write offsets
belong in runtime records such as `ScoreBoard`/`BatchContext`, filled by `JobIssuer` or
device workers as the batch becomes concrete.

With shape arrays removed from the static pipeline payload, the current payload estimate
is `sizeof(SetPipelinePayload)` = 4 (n_stages) + 16×20 (stages) = 324 bytes; rounded to
**328** bytes. Re-check this with `static_assert` when the concrete status-bearing
command fields from D7 are added.

MAX_PIPELINE_STAGES = 16 confirmed by minimum LLM layer analysis: one full transformer
layer (Attention → TP AllReduce → MoE → EP AllReduce) requires up to 16 named stages.
Earlier values of 128 and 264 are too small. 456 belonged to the rejected static
per-stage shape-array design; 328 is the current estimate before D7 status fields are
finalized.

**Current state:** resolved.

### D9 - Descriptor Consistency Protocol

**Question:** How should `JobIssuer` (reader) avoid seeing a partial `PipelineDescriptor`
while `HostCommandDecoder` (writer) is updating it? Two main approaches: seqlock version
counter (version goes odd during write, even when stable; reader retries on odd or
changed version) vs. double-buffered descriptor swap (writer fills inactive copy, then
atomically swaps active index; readers always see a complete snapshot). Seqlock is
simpler and avoids duplicate storage; double-buffer avoids reader spinning but needs an
extra descriptor allocation and atomic index.

**Decided: seqlock version counter (Option A).**

Writer (`HostCommandDecoder`) increments version to odd before write, increments to even
after `__threadfence_system()`. Reader (`JobIssuer`) loads version with acquire, reads
fields, fences, re-loads version; retries if odd or changed. Protocol is fully specified
in `impl_pipeline_descriptor.md`. See G6 for a note on verifying fence correctness under
CUDA `thread_scope_system` before Task 5 ships.

**Current state:** resolved.

### D10 - Startup Compatibility And Source Of Truth

**Question:** What is the initial pipeline state on startup, and what happens to the
existing token-carried `func_type`/`directive_type` fields? The descriptor must be
initialized to something before any host `SET_PIPELINE` call, or existing tests and demos
will break. The correct default must match what the current codebase actually dispatches,
not what the roadmap examples illustrate.

**Decided: support a startup "null" stage, with a default full-layer demo pipeline for
the pre-Python era.**

Long term, after launch the daemon-worker system starts in a null state: persistent
loops spin, but no execution occurs until both data and a pipeline definition exist. If
data arrives first, it waits and subsequent data is blocked at the token queue until a
pipeline is defined. If a pipeline arrives first, it is stored and waits for data.

For the current pre-Python implementation, keep compatibility by installing a default
full-stage demo pipeline and dummy input data at startup. The old MatrixSum/GEMM dummy
path should evolve toward one full LLM layer: dummy matrices request a specific expert,
and the default pipeline exercises the full layer shape instead of a single operation.
Token-carried `func_type` and `directive_type` remain as compatibility/debug fields until
Task 14 cleanup.

**Current state:** resolved.

### D11 - Verification Strategy

**Question:** What evidence is required to consider each milestone done?

**Decided: comprehensive output-value, trace, and edge-case checks.**

Phase 3A–3B: verify descriptor/command plumbing, startup null/default behavior, command
ack status codes, and deterministic output changes when the runtime pipeline changes.
Phase 3F: add per-stage completion traces (command ack state, scoreboard version,
descriptor version, stage index, tile readiness, WaitingList `count` and promotion
event counts per ScoreBoard) in addition to output-value checks. Tests must cover
successful multi-stage flow, data-dependent stage-1+ jobs sitting in `JobWaitingList`
and later being promoted into `PromotionQueue` when their `StageDependency` is
satisfied, invalid command rejection, and intermediate buffer reuse without leaks or
stale reads.

**Current state:** resolved.

### D12 - Documentation Update Timing

**Question:** Should docs be updated continuously or only at verified milestones?

**Decided: continuous updates.**

Design decisions are recorded as they are made (this session being an example). Progress
docs updated after each verified task. Rationale: decisions resolved in conversation are
perishable — recording them immediately prevents re-derivation in later sessions.

**Current state:** resolved.

---

> The following questions (G1–G7) were not in the original decision ledger. They are
> narrower than D1–D12 but must be answered before the relevant tasks can be implemented
> correctly.

### G1 - Command Slot Reclaim: Who Resets ready=2 Slots

**Question:** After `HostCommandDecoder` stores `ready=2`, who makes the slot available
for reuse? If nobody resets, all 32 slots fill after 32 commands and the queue is dead.

**Decided: host reuses state-2 slots directly (Option A).**

`SendCommand` treats `ready==2` as available and overwrites with the new payload before
storing `ready=1`. The acquire load on the `state` value in `SendCommand` synchronizes
with the decoder's release store of `2`, guaranteeing the payload area is no longer being
read. No explicit `store(0)` needed. This is already implemented correctly in the
corrected `SendCommand` sketch in `impl_host_command_decoder.md`.

**Current state:** resolved.

### G2 - Output Shape Tracking Across Stages

**Question:** `StageDirective` carries tiling parameters but no output dimension fields.
For multi-stage chaining, what tells the runtime the output shape of stage k?

**Decided: static descriptor plus JIT runtime shape records.**

The host cannot know every output extent at `SET_PIPELINE` time. For example, the number
of tokens routed by the gate to a specific expert is known only when that batch arrives.
The static descriptor should describe the chain of operations, tiling policy, and static
dimension constraints. Runtime records should carry batch-specific shape entries:
effective token count, tile-grid dimensions, and per-stage write offsets into
preallocated intermediate buffers.

Intermediate buffers remain preallocated at compile-time/device-init capacity. JIT shape
handling changes where a worker writes within an intermediate buffer block; it should not
trigger reallocation. The most straightforward implementation is to extend the relevant
`ScoreBoard`/`BatchContext` per-stage records with runtime shape and offset fields, then
let `JobIssuer` and workers fill them as concrete routed batches arrive.

**Current state:** resolved. The previous C1/C2 static `out_rows`/`out_cols` payload
options are refactored away by this decision; see D8 for the revised payload-size note.

### G3 - Stage Tracking Field In ScoreBoard

**Question:** `ScoreBoard` has no `current_stage` field. For multi-stage execution,
`ScoreBoardWatcher` must know when to advance vs. mark `B_READY`.

**Decided: add `current_stage: uint32_t` and `n_stages: uint32_t` to `ScoreBoard`
(Option A).**

`ScoreBoardWatcher` increments `current_stage` bookkeeping after each stage's tiles
complete and **promotes** newly-ready stage-`k+1` jobs from the per-ScoreBoard
`JobWaitingList` (1D mixed pool) into the destination worker's `PromotionQueue` (via
the G4 dual-SPSC mechanism — jobs are pre-built by `JobIssuer` at batch arrival and
parked in the WaitingList, not re-issued per stage). When `current_stage == n_stages
- 1` and all jobs finish, it marks `B_READY`. WaitingList capacity is recycled
implicitly through FIFO drain — no per-batch slot accounting. Also stores a snapshot
of the pipeline `StageDirective` array
for the in-flight token (resolves G5 — see below). `epoch_id` is not a replacement for
`current_stage`, but an epoch-like entry remains useful in per-stage records for tracking
which batch/stage observation a completion belongs to.

**Current state:** resolved.

### G4 - Stage 1+ Job Issue Mechanism

**Question:** When `ScoreBoardWatcher` detects stage k complete, how does it trigger
stage k+1 without calling `JobIssuer` directly, and without violating the
"always-working workers" invariant by parking blocked entries at the head of an SPSC
worker queue?

**Decided: WaitingList pool + dual SPSC queues per worker with asymmetric drain.**

The earlier "blocked-flag in single JobQueue, workers skip blocked entries" sketch is
**rejected**. SPSC ring is FIFO from the consumer side: head cannot be skipped without
dequeueing, an entry cannot be "put back", and spinning on a blocked head defeats the
always-working invariant.

Design principle: the accelerator (GPU/NPU/XPU) does not need a batch identity. The
host owns the (batch → output buffer) mapping; the device only routes a `Job` to its
`output` pointer and updates its `sb`. Every `Job` is already self-describing —
`stage_idx`, tile coordinates (`output_row_beg/col_beg/end`), and `sb*` are enough
for `ScoreBoardWatcher` to test readiness without any batch index.

Replacement structure:

1. **`JobWaitingList` per ScoreBoard** — 1D mixed pool of `Job` structs in device
   HBM. **Structurally identical to `JobQueue`** (`Slot slots[CAP]`, `capacity`,
   `head`, `tail`, `count`). Same compile-time `JOBQUEUE_CAPACITY`. No batch axis,
   no stage axis, no tile axis — stage-1+ jobs of any stage live mixed in the pool.
   `count` is atomically incremented by `JobIssuer` on enqueue and decremented by
   `ScoreBoardWatcher` on promotion.

2. **`ReadyQueue` per worker** = the existing `JobQueue` (SPSC FIFO,
   `JOBQUEUE_CAPACITY = 128`). Sole producer: `JobIssuer`. Consumer: worker.

3. **`PromotionQueue` per worker** — second SPSC FIFO with the **identical struct
   layout** as `JobQueue`. Same `Slot`, same `capacity` / `head` / `tail` / `count`
   fields, same compile-time capacity. Sole producer: `ScoreBoardWatcher`. Consumer:
   worker. No CAS.

Issue path:

- `JobIssuer` writes stage-0 jobs directly to the destination worker's `ReadyQueue`
  (unchanged from Phase 3A/3B).
- `JobIssuer` writes stage-1+ jobs into the relevant ScoreBoard's `WaitingList`
  (FIFO enqueue into the mixed pool; `count` incremented atomically). It never
  revisits these jobs.
- Admission: `JobIssuer.try_enqueue` on `WaitingList` fails when
  `count == capacity`; `JobIssuer` backpressures. Same shape as `ReadyQueue`
  overflow.

Promotion path:

- `ScoreBoardWatcher` scans its ScoreBoard's `WaitingList` (`count` entries). For
  each entry it reads `stage_idx` and tile coords from the `Job`, looks up
  `sb->stage_snapshot[stage_idx - 1].dep`, and evaluates the per-tile / per-row /
  per-column readiness condition against scoreboard completion state.
- On a ready entry: remove from `WaitingList`, decrement `count`, enqueue into
  `PromotionQueue[tile_idx % N_WORKERS_PER_DEVICE]` (same dispatch rule `JobIssuer`
  uses for `ReadyQueue`). Scan cost is `O(WaitingList.count)` per pass — bounded by
  `JOBQUEUE_CAPACITY`, run by a dedicated daemon.
- When final-stage tiles retire, `ScoreBoardWatcher` marks the corresponding
  `TokenOutBuffer` `B_READY` via existing path. WaitingList entries for that batch
  were already drained as part of promotion; no per-batch slot bookkeeping needed,
  no per-batch admission gate.

Worker dequeue policy (asymmetric drain):

```text
loop:
  while PromotionQueue not empty:
      pop + execute
  if ReadyQueue not empty:
      pop ONE + execute          // do not drain ReadyQueue
  // loop back; recheck PromotionQueue first thing
  idle only if both empty
```

`PromotionQueue` is drained to empty; `ReadyQueue` is popped one job at a time and the
loop returns to check `PromotionQueue` again. Rationale:

- Stage-0 jobs (ReadyQueue) have no downstream waiter yet. Delaying any one of them
  costs only that job's own latency.
- Promoted jobs (PromotionQueue) always have downstream dependents, including the
  retirement of an older batch. Delaying them amplifies latency for the whole pipeline.
- Worst-case promoted-job dequeue latency is bounded by one stage-0 job duration, not
  by `JOBQUEUE_CAPACITY`.
- Throughput is preserved because `ReadyQueue` still drains over time; if it overflows,
  `JobIssuer.try_enqueue` fails and `JobIssuer` naturally backpressures.

Backpressure (resolves the "WaitingList explosion" failure mode):

- `WaitingList` is a fixed-capacity 1D pool. When `count == capacity`,
  `JobIssuer.try_enqueue` fails and `JobIssuer` backpressures. Self-regulating; no
  per-batch admission counter needed.

Why dual SPSC and not MPSC (Option A in the design discussion):

- MPSC `ReadyQueue` (CAS) lets the fast `JobIssuer` consistently beat the
  event-driven `ScoreBoardWatcher` to the tail slot, starving promotion latency and
  forcing reserved-headroom heuristics.
- Dual SPSC keeps each queue lock-free with plain release-stores, gives promotion a
  dedicated path it cannot lose, and pushes priority enforcement into the worker
  dequeue loop where it belongs.

Storage cost (conservative — sized to bring up Phase 3C without OOM; tune later):

- `JobWaitingList`: `JOBQUEUE_CAPACITY × sizeof(Slot)` per ScoreBoard.
- `PromotionQueue`: `JOBQUEUE_CAPACITY × sizeof(Slot)` per worker.
- All three structures (`ReadyQueue`, `PromotionQueue`, `WaitingList`) share the
  same compile-time capacity.
- HBM budget check during Task 9 must verify
  `N_SCORE_BOARD × sizeof(JobQueue)` (WaitingList) +
  `N_WORKERS_PER_DEVICE × sizeof(JobQueue)` (PromotionQueue) fits H200 headroom.
  If tight, shrink `JOBQUEUE_CAPACITY` uniformly.

The older `StageWorkQueue` and "blocked flag in JobQueue" sketches are superseded.
Earlier 3D `[batch_slot][stage][tile]` WaitingList layout is also superseded by the
1D mixed-pool design above.

**Current state:** resolved.

### G5 - Descriptor Snapshot Timing For Stage 1+ Jobs

**Question:** Stage k+1 jobs are triggered later than stage 0. Should they use the
snapshot from stage 0 or re-snapshot the descriptor?

**Decided: one snapshot per token taken at stage 0, stored in `ScoreBoard`.**

`ScoreBoard` gains a `stage_snapshot[MAX_PIPELINE_STAGES]` field (array of
`StageDirective`) copied from the seqlock snapshot when stage 0 is issued. All
subsequent stages read from this stored snapshot, not from `PipelineDescriptor` directly.
A `SET_PIPELINE` arriving mid-token takes effect for the *next* token, not the current
one. Semantics are simple: a token's pipeline is fixed at the moment it enters the system.
Storage cost: `MAX_PIPELINE_STAGES × sizeof(StageDirective)` = 16 × 20 = 320 bytes per
active `ScoreBoard` entry — acceptable given `N_SCORE_BOARD` is a small compile-time
constant.

**Current state:** resolved.

### G6 - Seqlock Reader Fence Correctness On GPU

**Open question:** The reader sketch in `impl_pipeline_descriptor.md` uses:

```cpp
v1 = pipeline->version.load(acquire);   // acquire load
// ... read struct fields ...
__threadfence_system();                  // fence before re-read
v2 = pipeline->version.load(acquire);
```

The `acquire` on v1 prevents the struct reads from being reordered *before* v1. The
`__threadfence_system()` prevents v2 from being reordered *before* the struct reads.
Together they implement the seqlock reader protocol.

**Ambiguity:** under the CUDA memory model for reads of pinned mapped (host-accessible)
memory from a device thread, does `cuda::memory_order_acquire` on the v1 load provide
the same happens-before guarantee as it does for device-scope atomics? The writer is
`HostCommandDecoder` (a device thread writing pinned-mapped memory with
`thread_scope_system`), so the system scope should propagate. This should be verified
against the CUDA programming guide for `thread_scope_system` acquire/release semantics.

**Decided implementation choice: keep the system-scope seqlock protocol.**

- `PipelineDescriptor.version` uses `cuda::atomic<uint32_t, cuda::thread_scope_system>`.
- Writer (`HostCommandDecoder`) publishes odd version, applies descriptor writes, calls
  `__threadfence_system()`, then publishes the next even version with release ordering.
- Reader (`JobIssuer`) loads `version` with acquire, reads `n_stages` and stage records
  into a local snapshot, calls `__threadfence_system()`, then re-loads `version` with
  acquire and accepts the snapshot only if both versions match and are even.
- The accepted snapshot is fixed for the token/batch being issued; a concurrent command
  affects subsequent issue cycles, not jobs already built from a previous snapshot.

**Empirical verification:** verified on Node_H200 on 2026-05-25 with the persistent
kernel running and `TAPID_PHASE3_EXERCISE_COMMANDS=1`. The host issued `SET_PIPELINE`
and `UPDATE_DIRECTIVE` through the live `HostCommandQueue`; both returned
`HostCommandResult::Ok` (`1`) and subsequent output batches continued to pass value
checks. This validates the implemented command publication and reader snapshot path for
the current single-stage descriptor exercise.

**Residual risk:** this is not yet a stress proof of rapid descriptor mutation racing
with deep multi-stage execution. Phase 3C should add a targeted seqlock stress test with
repeated descriptor updates while batches are being issued, plus invalid-payload checks,
before treating G6 as fully covered for multi-stage runtime switching.

**Current state:** resolved for Phase 3A/3B command plumbing; stress coverage remains
required before full Phase 3 completion.

### G7 - HostCommandDecoder Block Thread Count

**Question:** How many threads per block does `HostCommandDecoder` use?

**Decided: single thread (thread 0 only).**

SPSC sole-consumer guarantee means no concurrent consumer threads. Serial scan has no
descriptor write races and no need for CAS on slot claim. Lowest logic cost. In the
current `omni_entry` launch all daemon/worker blocks use the common worker block shape;
`HostCommandDecoder` still executes only on `thread 0`, so the extra threads immediately
idle at synchronization points. A future launch-shape cleanup can split daemon block
thread counts, but it is not required for correctness.

**Current state:** resolved.

### G8 - Per-Stage Dependency Model And Intermediate Buffer Pool Sizing

**Context:** Not all stage transitions require a global barrier. The correct dependency
is per-output-tile: each output tile of stage k can be issued as soon as its specific
input tiles from stage k-1 are ready. "Ready" depends on the kernel:

| Kernel | Output tile (r,c) depends on |
|---|---|
| ReLU, GELU, SiLU, MatrixSum | input tile (r,c) only — 1-to-1 |
| Softmax | all input tiles in row r — row stripe |
| GEMM | all input tiles in row r of left matrix AND column c of right matrix — cross-stripe |
| FullBarrier (fallback) | all input tiles — conservative |

A binary `barrier_before` flag does not express this. GEMM receiving streamed input can
issue output job (r,c) only after a row-r stripe of the left input AND a col-c stripe of
the right input have arrived — not all tiles, but not one tile either. Softmax needs the
full input row to compute its normalization denominator.

**Decided: replace `barrier_before: bool` with `dep: StageDependency` enum.**

```cpp
enum class StageDependency : uint8_t {
    TileLocal,    // output (r,c) needs input (r,c) only          — elementwise ops
    RowStripe,    // output (r,c) needs all input tiles in row r  — Softmax
    CrossStripe,  // output (r,c) needs row r of left + col c of right — GEMM
    FullBarrier,  // all input tiles before any output            — conservative fallback
};

struct StageDirective {
    FuncType        func;
    DirectiveType   tiling;
    uint32_t        tile_mb, tile_nb, tile_kb;
    StageDependency dep;
};
```

`FullBarrier` uses current `ScoreBoardWatcher` B_READY path. All non-FullBarrier
dependency types require per-output-tile readiness tracking at the receiving stage and
additional intermediate buffers (see below). `dep` can be inferred from `func` by the
host at `SET_PIPELINE` validation time; the field exists for explicit override.

Stages where dep is NOT FullBarrier require intermediate buffers because the sending
stage may still be writing to its output buffer while the receiving stage has already
started reading completed tiles from it.

**Decided: compile-time constant `MAX_BARRIER_FREE_DEPTH` in `config.cuh`.**

- Buffer pool size = `MAX_BARRIER_FREE_DEPTH + 1` intermediate buffers, allocated once
  at `DeviceAgent` init via `cudaMalloc` device HBM. Cannot be reallocated while the
  persistent kernel runs.
- Consistent with existing compile-time sizing constants (`N_WORKERS_PER_DEVICE`,
  `JOBQUEUE_CAPACITY`, etc.).
- Host validates `SET_PIPELINE` at command time: rejects any pipeline whose contiguous
  barrier-free run exceeds `MAX_BARRIER_FREE_DEPTH`. Device never sees an invalid config.
- Changing the cap requires recompile. Acceptable: inference engine operators know their
  model architecture at deployment time.

**Resolved sub-decisions:**

1. **Default value of `MAX_BARRIER_FREE_DEPTH`: decided 2.**

   Minimal buffer plan for `matmul -> (act -> act -> act) -> matmul`: input buffer,
   output from the first matmul, output from the chained activations, for three
   independent buffers total. The first matmul input can be reused as the second matmul
   output. Therefore `MAX_BARRIER_FREE_DEPTH = 2`, requiring `2 + 1 = 3`
   intermediate buffers.

   **Practical note:** pure activation chains (act→act→act) are almost always kernel-fused
   in real inference engines and never appear as separate pipeline stages. The primary
   use case for non-`FullBarrier` chaining is mixed pipelines like matmul→norm+act where
   norm and act are fused but the matmul output is tile-independent for the fused kernel.

   **Multi-GPU communication model (DECIDED — no collectives):**
   AllReduce, AllToAll, AllScatter are eliminated. They require a global barrier that
   stalls all workers and drains `JobQueue` to zero.

   **Replacement: tile-level P2P continuation.** After `cudaEnablePeerAccess`, peer GPU
   HBM is directly addressable. `JobIssuer` sets:
   - `job.output = peer_hbm_ptr` — worker writes tile result directly to destination GPU
     via NVLink; no kernel changes needed, all kernels write to `job.output[...]`.
   - `job.sb = peer_sb[target_gpu][sb_idx]` — worker's `n_jobs_finished.fetch_add()` is
     a P2P atomic; `ScoreBoardWatcher` on target GPU handles downstream job posting as
     normal.

   New `DeviceConfig` field: `ScoreBoard** peer_sb[N_DEVICES]` (same pattern as
   `peer_hrq`, `peer_hgl`).

   `StageDependency` applies uniformly across local and cross-GPU transitions:
   `TileLocal` unblocks on each tile arrival, `CrossStripe` waits for row+col stripe,
   etc. The transport layer (local HBM vs NVLink) is invisible to the dependency model.

   Cross-GPU transport wiring (`peer_sb` allocation, `JobIssuer` cross-GPU routing logic)
   is **Phase 4+**. The `StageDependency` model, `StageDirective.CommParams`, and
   `BatchContext` buffer are designed in Phase 3 to avoid rework later.

   See also: D13 (AllReduce accumulation) below.

2. **Per-output-tile readiness tracking mechanism: decided by expanding `ScoreBoard`.**

   Non-FullBarrier `dep` types require
   the issuer to determine, for each candidate output tile (r,c) of stage k, whether its
   specific input dependencies from stage k-1 are satisfied:
   - `TileLocal`: is input tile (r,c) done? → single bit per tile
   - `RowStripe`: are all tiles in input row r done? → per-row counter or bitmap
   - `CrossStripe`: are all tiles in input row r of A AND column c of B done? → per-row
     AND per-column counters; output job (r,c) issues when both saturate

   Current `ScoreBoard` tracks only `n_jobs_finished` as a global batch counter. Expand
   scoreboard entries so they track exact tile completion and the derived row/column
   readiness needed by `StageDependency`. `n_jobs_finished` can remain as an aggregate,
   but it is no longer sufficient for issuing dependent jobs. This expanded scoreboard
   state is also what lifts smart-blocking flags in `JobQueue`.

3. **Decided: intermediate buffers are device-only HBM (`cudaMalloc`), not
   pinned-mapped.**

   Current layout per token:
   ```
   TokenInBuffer struct  — cudaHostAllocMapped (pinned DRAM, PCIe-accessed from device)
     └─ .matrix          — cudaMalloc (HBM, fast device access)
   TokenOutBuffer struct — cudaHostAllocMapped (pinned DRAM)
     └─ .matrix          — cudaMalloc (HBM)
   ```

   The problem with ping-ponging between TokenIn and TokenOut across stages is not the
   matrix data (already HBM) but the **struct metadata** (status, epoch_id, expert,
   func_type) — all pinned-mapped and PCIe-accessed by device code on every read/write.
   Routing intermediate stages through these structs adds PCIe round trips for no reason:
   no host code needs to see intermediate stage status.

   Correct three-tier architecture:
   ```
   TokenInBuffer (pinned struct + HBM matrix)  ← host→GPU boundary only
        ↓ stage 0: reads HBM matrix (fast); reads struct fields once (PCIe, acceptable)
   IntermediateBuffer[0..N] (cudaMalloc HBM only — float* + dims, no pinned struct)
        ↓ all intermediate stages: pure HBM reads/writes, zero PCIe overhead
   TokenOutBuffer (pinned struct + HBM matrix) ← GPU→host boundary only
        ↓ ScoreBoardWatcher flips B_READY (one PCIe write, acceptable)
   ```

   PCIe touches reduce to: one struct read at stage 0 input, one struct write at final
   stage output. All intermediate traffic is pure HBM.

   Consequence: `ScoreBoard.input` and `ScoreBoard.output` are typed differently per
   stage role — boundary stages point to `TokenInBuffer*`/`TokenOutBuffer*`; intermediate
   stages track `float*` + dims only. ScoreBoardWatcher must know the stage role (G3
   `current_stage`) to decide which path to take on completion.

**Current state:** resolved for Phase 3. `barrier_before` is replaced by
`StageDependency`; intermediate buffers are device-only HBM; `MAX_BARRIER_FREE_DEPTH = 2`
with three intermediate buffers; exact tile completion is tracked by expanded
`ScoreBoard` entries; stage-1+ jobs are parked in the per-ScoreBoard `JobWaitingList`
and promoted by `ScoreBoardWatcher` into a dedicated per-worker `PromotionQueue` (G4),
so worker queues never contain blocked entries.

### D13 - AllReduce Partial Accumulation Mechanism

**Context:** AllToAll token dispatch requires no accumulation — each token slot has one
sender, so `job.output` plain store suffices. AllReduce (tensor-parallel output summing)
has N GPUs each writing the same-shape partial result to the same output region.

**Option A: `FuncType::PartialAdd` kernel**
- Worker uses `atomicAdd(job.output + idx, value)` instead of `job.output[idx] = value`.
- P2P atomics over NVLink are supported on NVLink-connected GPUs.
- Requires one new kernel entry in `func_registry.cuh`.
- Pros: single-step, no extra buffer allocation.
- Cons: floating-point `atomicAdd` is not bit-exact across arrival orders; acceptable for
  ML but must be documented.

**Option B: distinct-lane write + local reduce job**
- Each GPU writes to its own lane: `output[gpu_id * stride + idx] = value`.
- After all N lanes filled (ScoreBoard `n_jobs_finished == N`), a local reduce job runs
  and sums the N lanes into the final buffer.
- Pros: exact, no P2P atomics.
- Cons: requires N× buffer space for the lane staging area; adds a reduce job per AllReduce.

**Decided: `Job.accumulate` flag mechanism — no new `FuncType`, no separate communication job.**

What the flag is NOT for: intra-kernel K-dimension accumulation. A GEMM kernel already
accumulates its K-tiles into per-thread registers (`acc[r][c]`) at L1/register speed.
Splitting K across workers would force HBM atomicAdd for each partial K-tile — slower,
no benefit, not the design intent.

What the flag IS for: cross-worker output contribution under TP/EP. Each GPU computes
its full local shard (K-loop runs to completion normally in registers), then writes its
partial result to a shared output location — which may be on a peer GPU via P2P
(`job.output` is a peer HBM pointer). When N GPUs all write different partial shard
results to the same output tile, they must add, not overwrite. `accumulate=1` signals
this. Attention output projection under TP needs the same treatment as FFN output
projection — no novel pattern; EP-only attention never needs accumulation.

`FuncType::PartialAdd` (Option A as a separate kernel) is not added. Communication is
implicit in where `job.output` points; accumulation is a single flag on the existing job.
Option B (distinct-lane + reduce job) is rejected: adds a separate reduce job type and
N× staging buffer.

`Job` struct gains one field: `uint8_t accumulate;` (0 = plain store, 1 = accumulate).

**Implementation method: open design question, deferred to TP/EP phase.**

The atomicAdd concept is agreed. What is NOT decided: whether the store-site change
lives inside existing kernels (one `if (accumulate) atomicAdd else store` branch at the
final tile write — NOT in the K-loop) or is handled by a post-processing step outside
the compute kernels. The in-kernel approach adds one branch per tile write (acceptable
overhead); the out-of-kernel approach keeps kernels pure but adds a reduction stage.
This choice is left to the TP/EP design phase. In Phase 3 `accumulate` is always `0`
and no kernel changes are needed.

**Current state:** resolved for Phase 3. Implementation method for `accumulate=1` path
deferred to TP/EP phase.

---

## Phase 3A - Descriptor And Command Foundations

Purpose: add the data model and memory wiring needed for runtime pipeline control, while
preserving a compatibility startup path until the default full-layer demo pipeline is in
place.

### Task 1: Define Pipeline And Command Data Contracts

**Status:** Done — all structs, static asserts, and constants verified. `Job.accumulate` field added and always set to `0`. No kernel changes needed for Phase 3; implementation method for the `accumulate=1` path (in-kernel store-site branch vs. out-of-kernel reduction) is an open design question deferred to the TP/EP phase (see D13).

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

**Status:** Done — `h_pipeline_`, `d_pipeline_`, `h_hcq_`, `d_hcq_`, `h_batch_ctx_`, `d_batch_ctx_` allocated with `cudaHostAlloc` + `cudaHostGetDevicePointer`. D10 default single-stage MatrixSum pipeline installed at startup. All HCQ slots initialized to `ready=0`.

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

**Status:** Done — `N_DAEMON_BLOCKS = 7` as `static constexpr` local to `src/device_agent.cu` (not a global config constant; moved to emphasize it is an implementation detail of the dispatch table). Worker offset uses `role - N_DAEMON_BLOCKS`. `test-daemon-layout` grep check passes.

**Files:**
- Modify: `include/config.cuh`
- Modify: `include/device_agent.cuh`
- Modify: `src/device_agent.cu`
- Review: comments in `docs/architecture.md`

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
- Confirm launch block count is `7 + N_WORKERS_PER_DEVICE` (literal 7 in `device_agent.cu`, not a global).
- Confirm worker id calculation is `role - N_DAEMON_BLOCKS` (local constexpr in `device_agent.cu`).

### Task 4: Define HostCommandDecoder Boundary

**Status:** Done — `HostCommandDecoder()` in `coordinate_daemons.cu`, dispatched from `omni_entry` at `role == 6`. `ApplySetPipeline`, `ApplyUpdateDirective`, `DecodeHostCommand` implemented. `RegisterEvent`/`UpdateEvent` return `InvalidType` without mutating descriptor.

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

**Status:** Done — `ReadPipelineSnapshot` with seqlock (acquire v1, read n\_stages entries, fence, acquire v2, retry if odd or changed). `JobIssuer` reads `pipeline_snapshot.stages[0]` for `func_type` and `directive_type`. Token metadata used as fallback only.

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

**Status:** Done — `DeviceAgent::SendCommand` scans HCQ slots for `ready==0`, serializes payload, sets `ready=1`, polls for `ready==2`, reads result, resets slot to `ready=0`. `HostScheduler::set_pipeline` and `update_directive` fan out to all devices. Timeout path returns `HostCommandResult::Timeout`.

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

**Status:** Done — the command exercise now lives in `tests/phase3_e2e_runner.cu`
as `--case exercise` (or legacy `TAPID_PHASE3_EXERCISE_COMMANDS=1` on the runner).
It issues `set_pipeline` + `update_directive` after startup. D7 status-bearing
completion makes timing deterministic. Verified on Node_H200: both commands return
`result=1` (Ok).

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

**Status:** Done (single-stage switching) — command exercise sets and updates same
MatrixSum pipeline; output values remain correct after update. Descriptor update takes
effect on next `ReadPipelineSnapshot` call at start of next issue cycle (snapshot is
per-batch). A two-pipeline distinguishable smoke path lives in
`tests/phase3_e2e_runner.cu` as `--case two-pipeline` and uses the
`SubmitToken`/`FetchResult` sentinel protocol. Multi-stage execution is covered
separately by Phase 3C Tasks 9-13.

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

### Pre-3C Cleanup: Verification Scaffolding Boundary

These items made Phase 3B/3C observable on a live persistent daemon, but should not
silently become stable runtime API.

- `DeviceAgent::SampleFirstReadyOutput` and `HostScheduler::SampleFirstReadyOutput`
  were removed in the 2026-05-27 cleanup. The old helper reached into private runtime
  internals (`h_tob_`, `gpu_`, and raw output matrix pointers), sampled whichever
  device/buffer first happened to be `B_READY`, and had no batch or descriptor identity.
  Phase 3 tests now use `SubmitToken`/`FetchResult`.
- `TAPID_PHASE3_EXERCISE_COMMANDS`, `TAPID_PHASE3_TWO_PIPELINE`,
  `TAPID_PHASE3_MULTISTAGE`, `TAPID_PHASE3_DESCRIPTOR_STRESS`,
  `TAPID_PHASE3_ROWSTRIPE`, `TAPID_PHASE3_CROSSSTRIPE`, `TAPID_PHASE3_FULLBARRIER`,
  and `TAPID_PHASE3_UPDATE_TWOSTAGE` moved out of `src/main.cu` into
  `tests/phase3_e2e_runner.cu`. Prefer CLI cases (`--case two-pipeline`, `--all`);
  the legacy env vars are accepted by the runner for compatibility with older runbooks.
- `MonitorAndMoveDataToHost`, `MoveDataToHostAndCompare`, and `CompareResults` still hardwire
  demo output validation to `TEST_INPUT_VALUE` / `TEST_OUTPUT_VALUE`. Phase 3C can reuse that
  for bring-up, but stable data egress should not compare every output buffer against a fixed
  MatrixSum fixture.
- The 100ms host status sweep in `main.cu` and high-volume device `printf` diagnostics
  (`DeviceAgent` allocation/destructor traces, `JobIssuer` tile-count prints, help-coordination
  traces) should be gated behind an explicit debug/diagnostic mode before long-running stable
  tests. They are observability debt, not a blocker for the first Phase 3C algorithmic patch.

## Phase 3C - Multi-Stage Pipeline Execution

Purpose: support `n_stages > 1`. This phase must not start until the chaining and
intermediate buffer decisions are explicit.

### Task 9: Implement Stage Execution State

**Status:** Done for Phase 3C baseline — `ScoreBoard` now carries `current_stage`,
`n_stages`, the per-token `stage_snapshot`, per-stage tile-grid metadata,
per-stage aggregate counters, per-row/per-column counters, per-tile done bits, and
a per-ScoreBoard `JobWaitingList`. Verified by CUDA contract compilation and
Node_H200 `TAPID_PHASE3_MULTISTAGE=1` smoke.

**Files:**
- Modify: `include/buffer_types.cuh`
- Modify: `doc/phase3_pipeline/OVERVIEW.md` if D12 chooses continuous docs.

**Work:**
- Add `current_stage` and `n_stages` to `ScoreBoard`.
- Add per-stage records for runtime shape, tile-grid dimensions, intermediate-buffer
  offsets, and an epoch-like identifier for stage/batch observation tracking.
- Add per-ScoreBoard `JobWaitingList` (G4): 1D mixed pool of `Job` structs in device
  HBM, **structurally identical to `JobQueue`** (`Slot slots[JOBQUEUE_CAPACITY]`,
  `capacity`, `head`, `tail`, atomic `count`). No batch / stage / tile axes — `Job`
  is self-describing via `stage_idx` + tile coords + `sb*`.
- Verify HBM budget: `N_SCORE_BOARD × sizeof(JobQueue) +
  N_WORKERS_PER_DEVICE × sizeof(JobQueue)` fits H200 headroom with current
  `JOBQUEUE_CAPACITY = 128`. Conservative first; shrink uniformly if tight.
- Keep one scoreboard tracking the token batch through the stage chain, extended with
  exact tile completion and derived row/column readiness state.
- Treat `n_jobs_finished` as an aggregate only; dependent issue/promotion uses the
  exact tile/stripe readiness state from G8 and the WaitingList from G4.

**Decision gates:** D2, D3.

**Validation:**
- Static/source contracts cover the new ScoreBoard fields and `JobWaitingList`.
- Node_H200 hardware smoke verifies a two-stage same-shape pipeline reaches final
  output only after the second stage.
- Remaining: hotspot heuristics still use aggregate scoreboard state and should be
  revisited before multi-expert routed stages rely on it.

### Task 10: Implement Intermediate Buffer Policy

**Status:** Done for Phase 3C baseline — `DeviceAgent` allocates
`MAX_BARRIER_FREE_DEPTH + 1` HBM buffers with `cudaMalloc`, `HostScheduler` wires
them through `DeviceConfig::ibuf[]`, and `JobIssuer` routes stage-k intermediate
outputs through this pool. Verified by `MatrixSum -> ReLU` on Node_H200.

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
- Build/contracts passed locally in CUDA Docker and on Node_H200 with CUDA 13.0.
- `TAPID_PHASE3_MULTISTAGE=1` confirms host `MoveOut` consumes the final
  `TokenOutBuffer`, not the stage-0 intermediate.
- Remaining: long soak / repeated multi-stage buffer reuse is not yet formalized.

### Task 11: Rework Stage Advancement

**Status:** Done for Phase 3C baseline — `JobIssuer` prebuilds all stage jobs,
stage 0 goes to ReadyQueues, stage 1+ goes to `JobWaitingList`,
`ScoreBoardWatcher` promotes ready jobs to per-worker `PromotionQueue`s, and
workers check promotion work before ready work.

**Files:**
- Modify: `include/buffer_types.cuh` (add `JobWaitingList`, `PromotionQueue` — both
  identical layout to `JobQueue`)
- Modify: `include/workers.cuh`, `src/workers.cu` (asymmetric drain loop)
- Modify: `src/scheduler_daemons.cu` (`ScoreBoardWatcher` promotion, `JobIssuer`
  routing of stage-1+ to WaitingList)
- Optionally modify: `include/scheduler_daemons.cuh`

**Work:**
- Define `JobWaitingList` and `PromotionQueue` as type aliases / clones of `JobQueue`
  (same `Slot`, same `JOBQUEUE_CAPACITY`, same `capacity` / `head` / `tail` / atomic
  `count`). One `JobWaitingList` per ScoreBoard; one `PromotionQueue` per worker.
  Rename comments on the existing `JobQueue` to the role name `ReadyQueue`; the
  struct itself need not be renamed.
- Implement `ScoreBoardWatcher` tile-readiness tracking for all `StageDependency`
  types: per-tile completion bits (`TileLocal`), per-row counters (`RowStripe`),
  per-row + per-column counters (`CrossStripe`), aggregate count (`FullBarrier`).
- `ScoreBoardWatcher` scans the per-ScoreBoard `WaitingList` (`count` entries each
  pass). For each `Job`, reads `stage_idx` + tile coords from the `Job` itself, looks
  up `sb->stage_snapshot[stage_idx - 1].dep`, evaluates the readiness condition.
  Ready entries are removed from `WaitingList` (`count--`) and enqueued into
  `PromotionQueue[tile_idx % N_WORKERS_PER_DEVICE]`. `ScoreBoardWatcher` is the sole
  producer of `PromotionQueue` — SPSC preserved.
- Update worker loop in `src/workers.cu` to the asymmetric drain policy: fully drain
  `PromotionQueue`, then pop one entry from `ReadyQueue`, then loop back. Workers
  never see `WaitingList` directly.
- Increment `ScoreBoard.current_stage` bookkeeping as each stage's tiles complete;
  on `current_stage == n_stages - 1` with all tiles done, mark `B_READY`. No
  per-batch slot release — WaitingList capacity is recycled implicitly through FIFO
  drain.

**Decision gates:** D2, D3, G4.

**Validation:**
- Build/contracts passed locally in CUDA Docker and on Node_H200 with CUDA 13.0.
- `TAPID_PHASE3_MULTISTAGE=1` verifies stage-1 promotion and final output for a
  `TileLocal` two-stage path.
- `TAPID_PHASE3_DESCRIPTOR_STRESS=1` verifies repeated descriptor mutation plus
  two-stage acceptance.
- 2026-05-26 Node_H200: RowStripe, CrossStripe, FullBarrier, and two-stage-to-two-stage
  update all pass. Phase 3 complete.

### Task 12: Multi-Stage Directive And Shape Semantics

**Status:** Partially done — static descriptor acceptance now supports
`n_stages > 1`, the runtime records tile-grid metadata per stage, and same-shape 2D
stage chains execute. Full JIT shape semantics and compatibility validation remain.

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
- `TAPID_PHASE3_DESCRIPTOR_STRESS=1` verifies repeated valid command mutation and
  two-stage acceptance.
- Remaining: invalid multi-stage compatibility cases are not yet covered.

### Task 13: Verify Multi-Stage Execution

**Status:** Baseline verified — Node_H200 `TAPID_PHASE3_MULTISTAGE=1` runs
`MatrixSum -> ReLU` and samples `2.0` from the final output. Descriptor stress also
accepts a two-stage `MatrixSum -> ReLU` payload after 16 x (`set_pipeline` +
`update_directive`) single-stage mutations.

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
- Hardware smoke test passed on Node_H200.
- Evidence captured in `doc/phase3_pipeline/PROGRESS.md`.
- Remaining: two-stage-to-two-stage update boundary and long-running leak/soak tests.

## Phase 3D - Cleanup, Compatibility, And Documentation

Purpose: make Phase 3 usable by the next phase without leaving hidden compatibility
traps.

### Task 14: Compatibility Policy For Token Metadata

**Status:** Done — policy decided and documented in code. `func_type`/`directive_type`
are retained on `TokenInBuffer`/`TokenOutBuffer` as debug/compatibility fallback fields.
Priority rule: pipeline descriptor wins when `pipeline != nullptr && n_stages > 0`;
token metadata is used only when the pipeline pointer is null (startup before any
`set_pipeline` call). `InitOutBuffer` continues to propagate these fields so they
reflect the token's original intent. `JobIssuer` overwrites `to->func_type` and
`to->directive_type` from the snapshot when a descriptor is present, and reads them
back as fallback otherwise. Removal of these fields is deferred to a future
compatibility-cleanup pass.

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

### Task 15: Update Phase 3 Docs

**Status:** In progress — this file, `PROGRESS.md`, and `OVERVIEW.md` updated
to reflect Phase 3C baseline, Phase 2.5 I/O completion, and 2026-05-26 Node_H200
evidence. Continuing to update as RowStripe/CrossStripe/FullBarrier and two-stage
update boundary gaps close.

**Files:**
- Modify: `doc/phase3_pipeline/PROGRESS.md`
- Modify: `doc/phase3_pipeline/OVERVIEW.md`
- Modify: `doc/phase3_pipeline/IMPLEMENTATION_PLAN.md`
- Optionally modify: `docs/architecture.md` only if a foundational decision changes.

**Work:**
- Mark completed tasks only after verification evidence exists.
- Move decisions from unresolved to resolved only when an explicit decision exists.
- Keep `docs/architecture.md` immutable unless Phase 3 changes a permanent design
  principle.

**Decision gates:** D12.

**Validation:**
- Run `python3 docs/build_html.py` only if docs HTML regeneration is part of the current
  documentation workflow.
- Confirm generated HTML, if any, is intentional.

## Phase 3-SW — Pipeline Switch Admission Barrier

**Motivation and design:** see `doc/phase3_pipeline/impl_pipeline_switch_drain.md`.

### D14 - Pipeline Switch Semantics: Opportunistic vs. Host Admission Barrier

**Problem:** Before this patch, `SET_PIPELINE` and `UPDATE_DIRECTIVE` update the
`PipelineDescriptor` immediately. `JobIssuer` reads the descriptor once per batch.
The switch boundary is therefore an internal scheduling boundary only: tokens in
`B_READY` slots when the command is processed may pick up the new pipeline before
any "current queued" distinction is observable at the host API layer.

Additionally, `ApplyUpdateDirective` does not revalidate `MAX_BARRIER_FREE_DEPTH`
for the full pipeline after substituting the changed stage, allowing an update to
silently create a barrier-free run longer than the compile-time cap.

**Decided: Contract A — post-barrier inputs use the new pipeline.**

Pipeline switching is a host-side input admission problem, not a device-side scoreboard
drain problem. `set_pipeline()` / `update_directive()` should:

1. Block new `SubmitToken()` admission.
2. Wait for already accepted host input to drain through `HostScheduler::feeder_queue_`
   and each `DeviceAgent::token_queue_`.
3. Wait until every `TokenInBuffer` is neither `B_READY` nor `B_FILLING`.
4. Submit the descriptor command and wait for `HostCommandResult::Ok`.
5. Reopen host input admission.

The switch does **not** wait for `B_INUSE` input buffers or active scoreboards. `B_INUSE`
means `JobIssuer` has already claimed the input and crossed the snapshot boundary; all
queued jobs use the immutable snapshot stored in the `ScoreBoard`.

**Current state:** Implemented 2026-05-27. CUDA Docker compile and Node_H200 compile
pass. Node_H200 two-GPU functional E2E passed 2026-05-28; runner teardown still hangs
after PASS output.

---

### Task 16: Remove Device-Side Drain Gate From Phase 3-SW Patch

**Status:** Done 2026-05-27.

**Files:**
- `include/buffer_types.cuh`
- `src/device_agent.cu`
- `src/coordinate_daemons.cu`
- `src/scheduler_daemons.cu`
- `include/device_agent.cuh`
- `include/host_scheduler.cuh`

**Work:**
- Remove `PipelineDescriptor::drain_pending`.
- Remove startup initialization of `drain_pending`.
- Remove `HostCommandDecoder` scoreboard-drain loops from `ApplySetPipeline` and
  `ApplyUpdateDirective`.
- Remove the `JobIssuer` top-of-loop `drain_pending` spin.
- Remove `GetHostPipeline()` accessors if they exist only for observing `drain_pending`.

**Validation:**
- `rg -n "drain_pending|GetHostPipeline" include src tests` returns no production
  dependency on the removed device-side gate.

---

### Task 17: Add Host Input Admission Barrier

**Status:** Done 2026-05-27.

**Files:**
- `include/host_scheduler.cuh`
- `src/host_scheduler.cu`

**Work:**
- Add `admission_mutex_`, `admission_cv_`, and `input_admission_blocked_` to
  `HostScheduler`.
- Make `HostScheduler::SubmitToken()` wait while `input_admission_blocked_` is true
  before pushing into `feeder_queue_`.
- Add private helpers:
  - `BlockInputAdmission()`
  - `UnblockInputAdmission()`
  - `WaitAcceptedInputDrained(std::chrono::milliseconds timeout)`
- Ensure `UnblockInputAdmission()` runs on all command results, including timeout and
  invalid payload.

**Validation:**
- A switch command cannot admit new `SubmitToken()` work between barrier start and
  descriptor update completion.

---

### Task 18: Add Accepted-Input Drain Observations

**Status:** Done 2026-05-27.

**Files:**
- `include/device_agent.cuh`
- `src/device_agent.cu`
- `src/host_scheduler.cu`

**Work:**
- Add a `DeviceAgent` helper such as `HasUnissuedInput() const`.
- The helper scans `h_tib_[]` and returns true if any input buffer is `B_READY` or
  `B_FILLING`.
- `HostScheduler::WaitAcceptedInputDrained()` waits until:
  - `feeder_queue_.empty()`
  - every `DeviceAgent::TokenQueueSize() == 0`
  - every `DeviceAgent::HasUnissuedInput() == false`
- Do not wait for `B_INUSE`.

**Validation:**
- During a switch, accepted-but-unsnapshotted inputs cannot remain in host queues,
  device queues, `B_FILLING`, or `B_READY`.

---

### Task 19: Sandwich Descriptor Update With Host Barrier

**Status:** Done 2026-05-27.

**Files:**
- `src/host_scheduler.cu`
- `src/coordinate_daemons.cu`

**Work:**
- Wrap both `HostScheduler::set_pipeline()` and `HostScheduler::update_directive()`:
  1. `BlockInputAdmission()`
  2. `WaitAcceptedInputDrained(timeout)`
  3. existing `SendCommand(...)`
  4. `UnblockInputAdmission()`
- Keep `ApplySetPipeline` as a seqlock descriptor write.
- Keep the `ApplyUpdateDirective` fix that revalidates the substituted full pipeline
  against `MAX_BARRIER_FREE_DEPTH`.

**Validation:**
- If the drain wait times out, return `HostCommandResult::Timeout` and unblock input.
- If the GPU command returns `InvalidPayload`, unblock input and return that result.

---

### Task 20: `--case pipeline-switch-drain` Contract-A Test

**Status:** Implemented; Node_H200 two-GPU functional runtime verification passed
2026-05-28. Runner teardown hang remains.

**Files:**
- `tests/phase3_e2e_runner.cu`
- `Makefile`
- `tests/phase3c_source_contracts.sh`

**Design:** see `doc/phase3_pipeline/impl_pipeline_switch_drain.md` § Test.

**Verifications:**
- P1 pre-switch sanity: MatrixSum → 2.0.
- P2 post-switch sanity: ElemMul → 1.0.
- Submit pre-switch tokens, then call `set_pipeline(P2)`.
- Verify the switch waits until there are no `B_READY` or `B_FILLING` input buffers.
- Verify all tokens submitted after `set_pipeline(P2)` returns produce P2 output.
- Verify pre-switch tokens produce either P1 or P2 expected values, not corruption.

**Validation:**
- Node_H200: `./build/phase3_e2e_runner 0 1 --case pipeline-switch-drain` PASS
  functionally (`post-switch tokens 4/4`), followed by a teardown hang that requires
  timeout/kill cleanup.

---

## Known Implementation Gaps (as of 2026-05-26)

These are confirmed gaps between the design decision and the current code. The Phase 3C
baseline is live, but the items below remain before treating the runtime as stable API.

| Gap | Decision | Location | Notes |
| --- | --- | --- | --- |
| `job.accumulate` not yet actionable — implementation method open | D13 | `src/kernels/*.cu` | Field exists and is always `0` in Phase 3. `accumulate=1` is for TP/EP cross-worker output contribution: each GPU computes its shard fully (K-loop in registers, unchanged), then writes partial result to shared output via P2P. Implementation method for the `accumulate=1` path is an open design question for the TP/EP phase: (a) in-kernel branch at final tile write only — one `if (accumulate) atomicAdd else store`, system-scope, NOT in K-loop; or (b) out-of-kernel post-processing reduction. Not a Phase 3 gap to close. |
| ~~`JobIssuer` dispatches `stages[0]` only~~ | D1/G4, closed 2026-05-26 | `src/scheduler_daemons.cu` | **Closed for same-shape Phase 3C baseline.** Stage 0 jobs enqueue to ReadyQueues; stage 1+ jobs enqueue to ScoreBoard `JobWaitingList`; `ScoreBoardWatcher` promotes to `PromotionQueue`. |
| ~~`JobWaitingList` + `PromotionQueue` not yet present~~ | G4, closed 2026-05-26 | `include/buffer_types.cuh`, `include/device_config.cuh`, `src/device_agent.cu`, `src/scheduler_daemons.cu`, `src/workers.cu` | **Closed for baseline.** `JobWaitingList` and `PromotionQueue` clone `JobQueue`; per-worker promotion queues are allocated and workers prioritize them. |
| ~~`ApplySetPipeline` accepts `n_stages > 1` while runtime only executes stage 0~~ | safety gap, patched 2026-05-25; superseded 2026-05-26 | `coordinate_daemons.cu` | **Closed and superseded.** The temporary rejection gate protected pre-3C runtime. Phase 3C removed it; `TAPID_PHASE3_DESCRIPTOR_STRESS=1` now verifies `multi_stage_accepted=yes`. |
| ~~`set_pipeline` does not validate `MAX_BARRIER_FREE_DEPTH`~~ | G8, patched 2026-05-25 | `coordinate_daemons.cu` (`ApplySetPipeline` lines 17-30) | **Closed.** Walks `stages[]` counting consecutive non-`FullBarrier` runs; rejects with `InvalidPayload` if any run > `MAX_BARRIER_FREE_DEPTH`. |
| ~~`SendCommand` only claims `ready==0` slots~~ | G1, patched 2026-05-25 | `src/device_agent.cu` (`SendCommand`) | **Closed.** Claim loop accepts `ready==0` and `ready==2`; resets to `ready=0` before write. Frees timed-out-then-completed slots. |
| ~~Task 8 two-pipeline test not formal~~ | D11, closed 2026-05-25; moved 2026-05-27 | `tests/phase3_e2e_runner.cu` (`--case two-pipeline` or legacy `TAPID_PHASE3_TWO_PIPELINE=1`) | **Closed as a smoke harness.** Real distinguishable-output test: known-input fixture (`TEST_INPUT_VALUE = 1.0`, expert 1 weights = 1.0) gives closed-form expected outputs (MatrixSum -> 2.0, ElemMul -> 1.0). The runner submits sentinel tokens through `SubmitToken` and reads results through `FetchResult`. |
| ~~`SampleFirstReadyOutput` is runtime-class test scaffolding~~ | D11/D12 cleanup, closed 2026-05-27 | removed from `DeviceAgent` and `HostScheduler` | **Closed.** All Phase 3 tests use `SubmitToken`/`FetchResult`; no runtime-class sampling hook remains. |
| ~~G6 stress harness not present~~ | G6, closed 2026-05-26; moved 2026-05-27 | `tests/phase3_e2e_runner.cu` (`--case descriptor-stress`) | **Closed as an integration harness.** Runs 16 x (`set_pipeline` + `update_directive`) plus two-stage acceptance and live multistage mutation. Node_H200: `ok_count=32/32 multi_stage_accepted=yes (result=1)`. |
| ~~RowStripe/CrossStripe/FullBarrier not hardware-E2E verified~~ | G8, closed 2026-05-26; moved 2026-05-27 | `src/scheduler_daemons.cu`, `tests/phase3_e2e_runner.cu` | **Closed.** Bug fixed: `PromoteReadyWaitingJobs` used `OMNI_RETRY_LIMIT` + `return` on pq-full, blocking ScoreBoardWatcher. Fix: `PQ_ENQUEUE_RETRY = 1M` + `continue`. All four dep types pass on Node_H200 L20X ×3. |
| ~~Two-stage-to-two-stage update boundary not formalized~~ | D11/G6, closed 2026-05-26; moved 2026-05-27 | `tests/phase3_e2e_runner.cu` (`--case update-twostage`) | **Closed.** `transition_observed=yes PASS=yes` on Node_H200. |
| Full shape compatibility/JIT semantics incomplete | G2/G8, Task 12 | `src/scheduler_daemons.cu`, command validation path | Baseline assumes same-shape 2D stages. Runtime tile metadata exists, but static compatibility rejection and richer per-stage extents remain. |
| ~~Env-gated Phase 3 probes live in production `main.cu`~~ | D11/D12 cleanup, closed 2026-05-27 | `tests/phase3_e2e_runner.cu`, `Makefile` target `phase3-e2e` | **Closed.** Production `src/main.cu` now starts the normal daemon/self-test path only. The runner owns all Phase 3 E2E cases. |
| Output movement is coupled to fixed MatrixSum validation | D10/D11 cleanup | `src/device_agent.cu::MonitorAndMoveDataToHost`, `MoveDataToHostAndCompare`, `CompareResults`; `include/config.cuh` (`TEST_INPUT_VALUE`, `TEST_OUTPUT_VALUE`) | Useful for bring-up and regression smoke tests, but stable runtime output egress should not assume every completed buffer equals the MatrixSum fixture. Split data movement from validation, or gate fixture comparison behind an explicit test mode. |
| High-volume diagnostics are unconditional | D12 cleanup | `src/main.cu` 100ms status sweep; `src/device_agent.cu` allocation/destructor/monitor prints; `src/scheduler_daemons.cu` tile-count prints; help-coordination traces | Not a Phase 3C functional blocker, but it will make long-running pipeline tests noisy and can hide real failures. Gate behind debug flags or a diagnostic logging mode before stable runtime tests. |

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
- Hardware smoke evidence exists for default startup, runtime pipeline update,
  `JobWaitingList` → `PromotionQueue` promotion under each `StageDependency` type
  (`TileLocal`, `RowStripe`, `CrossStripe`, `FullBarrier`), invalid-command status,
  buffer reuse, and at least one multi-stage pipeline running across overlapping
  batches.
- `PROGRESS.md`, `OVERVIEW.md`, and this implementation plan match the implemented state.
