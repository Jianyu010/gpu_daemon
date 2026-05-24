# Phase 3 Roadmap

> **Decision-gated roadmap:** this roadmap shows the path from "not started" to a
> runtime-configurable pipeline layer. It intentionally keeps ambiguous choices open.

## Roadmap Summary

| Segment | Outcome | Status | Remaining Open Decisions |
| --- | --- | --- | --- |
| 3A. Data contracts | Pipeline and command structures exist. | Not started | — |
| 3B. Memory wiring | Descriptor and command queue are allocated and visible to device code. | Not started | — |
| 3C. Decoder daemon | `HostCommandDecoder` consumes host commands and mutates descriptor state. | Not started | — |
| 3D. Runtime pipeline foundation | `JobIssuer` issues work from a multi-stage-capable `PipelineDescriptor`. | Not started | — |
| 3E. Host command API | Host can send `set_pipeline` and `update_directive`. | Not started | — |
| 3F. Multi-stage execution | `n_stages > 1` executes correctly with smart blocking and per-tile readiness. | Not started | — |
| 3G. Cleanup and docs | Compatibility policy and progress docs are accurate. | Blocked | — |
| 3H. Cross-GPU P2P wiring | `peer_sb`, `BatchContext`, JobIssuer cross-GPU routing. | Blocked (Phase 4+) | — |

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

Data-dependent stages such as GEMM/GEMV must not stall workers just because one candidate
job is waiting for a row/column stripe. The job queue needs a smart-blocking mechanism:
blocked jobs remain visible as blocked, workers skip them temporarily, and the block flag
is lifted once the scoreboard/tile-readiness state proves the dependency is satisfied.
The ultimate scheduling goal is no worker waits solely because the head candidate is
blocked when other ready work exists.

**Current state:** resolved. This supersedes the earlier strict "one token traverses all
stages before the next token enters" wording.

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
descriptor version, stage index, tile readiness, blocked/unblocked job counts) in
addition to output-value checks. Tests must cover successful multi-stage flow, blocked
data-dependent jobs being skipped and later resumed, invalid command rejection, and
intermediate buffer reuse without leaks or stale reads.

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
complete and **lifts blocked flags** on the next stage's jobs already enqueued in
`JobQueue` (via G4 smart-blocking mechanism — jobs are pre-enqueued by `JobIssuer` at
batch arrival, not re-issued per stage). When `current_stage == n_stages - 1` and all
jobs finish, it marks `B_READY`. Also stores a snapshot of the pipeline `StageDirective` array
for the in-flight token (resolves G5 — see below). `epoch_id` is not a replacement for
`current_stage`, but an epoch-like entry remains useful in per-stage records for tracking
which batch/stage observation a completion belongs to.

**Current state:** resolved.

### G4 - Stage 1+ Job Issue Mechanism

**Question:** When `ScoreBoardWatcher` detects stage k complete, how does it trigger
stage k+1 without calling `JobIssuer` directly?

**Decided: keep `JobIssuer` as sole issuer, but integrate D2/G8 smart blocking.**

`ScoreBoardWatcher` exposes dependency progress through scoreboard/tile-readiness state.
`JobIssuer` remains the component that creates jobs for all stages and batches. For one
batch it enqueues the full multi-stage job set before advancing to the next batch; jobs
whose dependencies are not yet met are marked blocked instead of forcing the issuer or
workers to wait. Workers skip blocked queue entries and consume ready jobs from other
stages or batches. When the readiness state changes, blocked entries become eligible.

The older `StageWorkQueue` idea can still be used as an implementation detail if it makes
unblock notification cleaner, but it is no longer the central semantic decision.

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

**Verification plan:** verify empirically on Node_H200 hardware server when running
first on-device tests. PTX memory model documentation review deferred — if seqlock
behavior is correct in practice, no documentation gap blocks forward progress.

**Current state:** believed correct; empirical verification planned on Node_H200.

### G7 - HostCommandDecoder Block Thread Count

**Question:** How many threads per block does `HostCommandDecoder` use?

**Decided: single thread (thread 0 only).**

SPSC sole-consumer guarantee means no concurrent consumer threads. Serial scan has no
descriptor write races and no need for CAS on slot claim. Lowest occupancy cost. Block
is launched with `blockDim.x = 1`; thread 0 runs the full scan loop. Warp size does not
matter here since only one thread executes.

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
`ScoreBoard` entries; `JobQueue` supports smart-blocked entries that workers can skip.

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

**Decided: atomicAdd via `Job.accumulate` flag — no new `FuncType`.**

Workers use `atomicAdd(job.output + idx, value)` when `job.accumulate` is set, plain
store otherwise. P2P NVLink delivers the write to peer HBM transparently via
`job.output` — no separate communication job or kernel. Floating-point non-associativity
under concurrent arrivals is acceptable for ML inference.

`FuncType::PartialAdd` (Option A as a separate kernel) is not added. Communication is
not a separate job type: cross-GPU delivery is implicit in where `job.output` points,
and accumulation is a single flag on the existing job. Option B (distinct-lane + reduce
job) is rejected: it adds a separate reduce job type and N× staging buffer.

`Job` struct gains one field: `uint8_t accumulate;` (0 = plain store, 1 = atomicAdd).

**Current state:** resolved.

---

## Milestone Dependencies

```text
3A Data contracts          READY  (D8✓ D9✓ G7✓)
3B Memory wiring           READY  (D4✓)
3C Decoder daemon          READY  (D5✓ D6✓ D7✓ D9✓ G1✓ G7✓)
3D Runtime pipeline        READY  (D1✓ D2✓ D4✓ D9✓ D10✓ D11✓)
3E Host command API        READY  (D5✓ D6✓ D7✓ G1✓)
3F Multi-stage execution   READY  (D2✓ D3✓ D4✓ D11✓ G2✓ G3✓ G4✓ G5✓ G8✓)
3G Cleanup and docs        follows 3F
3H Cross-GPU P2P wiring    Phase 4+; D13✓ (accumulate flag design settled)
```

## Proposed Review Order

Use this order to resolve ambiguity before coding:

1. ~~Clarify D4~~ Resolved: per-device descriptor, HostScheduler fans out.
2. Implement data contracts with `MAX_PIPELINE_STAGES = 16`, status-bearing command
   completion, and JIT runtime shape records. (D7, D8, G2)
3. Implement descriptor consistency and command queue plumbing. (D6, D9, G1, G7)
4. Implement startup null/default full-layer compatibility. (D10)
5. Implement multi-stage-capable job issue, smart blocking, and exact tile readiness.
   (D1, D2, D3, G3, G4, G5, G8)
6. Verify with comprehensive output, trace, invalid-command, blocked-job, and buffer
   reuse tests. (D11)
7. Decide cleanup policy for token-carried metadata and verify G6 CUDA fence semantics.
8. Finalize continuous documentation updates. (D12, Task 14–15)

## Roadmap Exit Criteria

Phase 3 is not complete until all of these are true:

- Host can submit pipeline/directive commands while the persistent kernel is running.
- Device-side command handling updates a descriptor atomically.
- New jobs use descriptor metadata rather than token-carried function metadata.
- `n_stages > 1` behavior is implemented according to explicit D2 and D3 decisions.
- Invalid commands have documented behavior.
- Verification evidence covers startup behavior, runtime update behavior, and
  multi-stage behavior.
- `PROGRESS.md`, `OVERVIEW.md`, and this roadmap agree with the implementation.
