# Phase 3 — Pipeline Representation & HostCommandDecoder

## Goal

Make the pipeline shape (which kernels run, in which order, with what tiling parameters)
a runtime-configurable property that the host can update without recompiling. Introduce a
`PipelineDescriptor` pinned-mapped buffer and a `HostCommandDecoder` daemon block that
applies host-written commands atomically on-device.

## Status: PHASES 3A + 3B IN PLACE; 3C BASELINE LIVE

- Phase 3A (Tasks 1-4): done. `StageDirective` / `PipelineDescriptor` /
  `HostCommand` / `HostCommandQueue` contracts, DeviceConfig wiring, daemon block
  numbering, `HostCommandDecoder` (block 6) all verified on Node_H200.
- Phase 3B (Tasks 5-7): done. `JobIssuer` seqlock snapshot read, `SendCommand` write
  path, developer-facing command exercise, and Task 8 two-pipeline MatrixSum/Gemm
  smoke — all verified.
- Phase 3C (Tasks 9-13): baseline multi-stage path is live for same-shape 2D stages.
  `JobIssuer` builds all stage jobs from the per-token descriptor snapshot, stage 0
  goes to per-worker ReadyQueues, stage 1+ jobs park in the per-ScoreBoard
  `JobWaitingList`, `ScoreBoardWatcher` promotes ready jobs into per-worker
  `PromotionQueue`s, and workers drain promotion work before stage-0 work. Node_H200
  verified `MatrixSum -> SiLU` (`TileLocal` dep) with `TAPID_PHASE3_MULTISTAGE=1`.
  Phase 2.5 I/O interface (`SubmitToken`/`FetchResult`/`ResultStore`) is live; all
  Phase 3 tests use sentinel tokens.
- Phase 3D (Tasks 14-15): complete for the current Phase 3 scope. Token metadata
  compatibility policy is written and implemented. RowStripe/CrossStripe/FullBarrier
  E2E, two-stage update boundary, and descriptor stress probes live in
  `tests/phase3_e2e_runner.cu`; build with `make phase3-e2e` and run
  `./build/phase3_e2e_runner <gpu0> <gpu1> <gpu2> --all`.

---

## What This Phase Unlocks

Before Phase 3:
- Pipeline = one hardcoded stage (the single `FuncType` carried on the token)
- Changing the kernel requires changing host code that sets `TokenInBuffer.func_type`

After Phase 3:
- `rt.set_pipeline("attn", [Gemm, LayerNorm, Softmax])` writes a `HostCommand`
- `HostCommandDecoder` picks it up on-device, updates `PipelineDescriptor` atomically
- `JobIssuer` reads pipeline stages instead of reading `FuncType` directly from the buffer
- No GPU binary change, no restart

---

## Cross-GPU Communication Model (No Collectives)

**Decided:** collective communication (AllReduce, AllToAll, AllScatter) is eliminated.
These require a global barrier — all workers stall until every participant finishes,
draining the `JobQueue` to zero.

**Replacement:** tile-level P2P continuation.

After `cudaEnablePeerAccess`, device memory on peer GPUs is directly addressable.
`job.output` is a `float*` — setting it to a peer GPU's HBM address makes every existing
kernel write its tile result directly there via NVLink, with zero kernel-code changes.
`job.sb` is a `ScoreBoard*` — setting it to a peer GPU's ScoreBoard makes the worker's
`sb->n_jobs_finished.fetch_add()` a P2P atomic on the destination. The destination GPU's
`ScoreBoardWatcher` then handles downstream job triggering as normal.

**Worker lifecycle:**
```
compute tile → write output (may be peer HBM) → increment sb.n_jobs_finished (may be P2P)
→ immediately fetch next job from local JobQueue
```
No stall. No barrier. Worker never waits for remote completion.

**New `DeviceConfig` field required:**
```cpp
ScoreBoard** peer_sb[N_DEVICES];   // P2P ScoreBoard pointer arrays (like peer_hrq today)
```
`JobIssuer` sets `job.output` and `job.sb` to peer addresses when the pipeline stage
routes output to another GPU. Everything below `JobIssuer` is unchanged.

**AllReduce accumulation (partial sums, D13 resolved):** workers use
`atomicAdd(job.output + idx, value)` when `job.accumulate` is set. No new `FuncType`;
no separate reduce job. Communication is implicit in `job.output` pointing to peer HBM
via NVLink.

**AllToAll dispatch** (MoE tokens → expert GPUs) uses direct P2P write with no
accumulation — each token slot is owned by one sender, so plain store suffices.

**BatchContext buffer** (pinned-mapped, updated every batch by the router):
```cpp
struct BatchContext {
    uint32_t seq_len;
    uint32_t batch_size;
    uint32_t n_tokens_per_expert[MAX_EXPERT_ID];  // feeds n_jobs_expected for AllToAll ScoreBoards
    cuda::atomic<uint32_t, cuda::thread_scope_system> version;  // seqlock
};
```
`JobIssuer` reads `BatchContext` to set `sb->n_jobs_expected` for expert-receiving
ScoreBoards. Same seqlock pattern as `PipelineDescriptor`.

---

## Stage Chaining Model (D2 / G4 — Resolved)

**Decided: non-strict sequential enqueue by input batch with a WaitingList pool +
dual SPSC queues per worker, asymmetric drain.**

For each arriving token batch, `JobIssuer` builds **all** jobs for **all** tiles of
**all** stages of that batch before moving to the next. The issuance ordering does
not constrain worker execution: different workers naturally execute different stages
of different batches simultaneously. The accelerator has no batch identity — the
host owns the (batch → output buffer) mapping; the device only routes a `Job` via
its `output` pointer and updates its `sb`.

Job placement at issue time:

- **Stage 0 jobs** → `ReadyQueue[worker_id]` (the existing per-worker SPSC
  `JobQueue`, sole producer = `JobIssuer`). Immediately executable.
- **Stage 1+ jobs** → `JobWaitingList` on the relevant `ScoreBoard`. 1D mixed pool
  of `Job` structs, structurally identical to `JobQueue` (`Slot slots[CAP]`,
  `capacity`, `head`, `tail`, atomic `count`). No batch axis, no stage axis, no tile
  axis — each `Job` already self-describes via `stage_idx`, tile coordinates, and
  `sb*`. Not visible to workers.

Promotion path:

- `ScoreBoardWatcher` scans its ScoreBoard's `WaitingList` (`count` entries).
- For each entry: reads `stage_idx` + tile coords from the `Job`, looks up
  `sb->stage_snapshot[stage_idx - 1].dep`, evaluates the readiness condition
  (`TileLocal` / `RowStripe` / `CrossStripe` / `FullBarrier`) against scoreboard
  completion state.
- Ready entries: removed from `WaitingList` (`count--`), enqueued into
  `PromotionQueue[tile_idx % N_WORKERS_PER_DEVICE]` — a second per-worker SPSC ring
  with the **identical struct layout** as `JobQueue`, whose sole producer is
  `ScoreBoardWatcher`. SPSC preserved on both queues; no CAS.

Worker dequeue (asymmetric drain, implemented in `src/workers.cu`):

```text
loop:
  while PromotionQueue not empty: pop + execute   // drain priority queue
  if ReadyQueue not empty:        pop ONE + execute
  // recheck PromotionQueue first
```

Stage-0 jobs have no downstream waiter, so delaying any one of them costs only that
job's own latency. Promoted (stage-1+) jobs always unblock further stages and batch
retirement, so they get within-one-job dequeue latency. The "always-working workers"
invariant is preserved: blocked entries never enter a worker queue, so workers never
spin on one.

Backpressure: `ReadyQueue` overflow causes `JobIssuer.try_enqueue` to fail and stall
naturally. `WaitingList` is fixed capacity — when `count == capacity`,
`JobIssuer` backpressures the same way. No per-batch admission counter needed.

The earlier sketch (blocked-flag in a single per-worker `JobQueue`, workers skip
blocked entries) is **rejected**: SPSC FIFO head cannot be skipped or undequeued,
and spinning on a blocked head defeats the always-working invariant. An earlier
3D `[batch_slot][stage][tile]` WaitingList layout is also rejected — the
accelerator does not need batch identity. See G4 in `IMPLEMENTATION_PLAN.md` for
the full discussion, including why dual SPSC was chosen over an MPSC upgrade with
CAS.

Multiple in-flight batches are natural: `TokenInBuffer`/`TokenOutBuffer` buffer
sets cover the host boundaries; `IntermediateBuffer` (device HBM only) handles all
inter-stage data without PCIe overhead (see D3).

---

## New Data Structures (add to `buffer_types.cuh`)

```cpp
#define MAX_PIPELINE_STAGES 16
#define CMD_QUEUE_DEPTH     32
// CMD_PAYLOAD_BYTES must fit SetPipelinePayload:
//   sizeof(uint32_t) + MAX_PIPELINE_STAGES * sizeof(StageDirective)
//   = 4 + 16 * 20 = 324; round up to next multiple of 8.
// Per-stage shapes are NOT in the static payload (G2: runtime shapes in ScoreBoard/BatchContext).
#define CMD_PAYLOAD_BYTES   328

struct StageDirective {
    FuncType        func;      // 1 byte
    DirectiveType   tiling;    // 1 byte — Standard2D | SplitK
    StageDependency dep;       // 1 byte — TileLocal | RowStripe | CrossStripe | FullBarrier
    uint8_t         _pad;      // 1 byte
    KernelParams    params;    // 16 bytes (union; see impl_pipeline_descriptor.md)
};                             // total: 20 bytes

struct PipelineDescriptor {
    uint32_t       n_stages;
    StageDirective stages[MAX_PIPELINE_STAGES];
    cuda::atomic<uint32_t, cuda::thread_scope_system> version;
    // JobIssuer reads version before and after reading stages;
    // retries if version changed mid-read (seqlock pattern)
};

struct HostCommand {
    enum Result : uint32_t {
        OK,
        ERR_INVALID_TYPE,
        ERR_INVALID_PAYLOAD,
        ERR_INVALID_STAGE,
        ERR_TIMEOUT,
    };

    enum Type : uint8_t {
        SET_PIPELINE,
        UPDATE_DIRECTIVE,
        UPDATE_EVENT,       // Phase 4
        REGISTER_EVENT,     // Phase 4
    } type;
    uint8_t  payload[CMD_PAYLOAD_BYTES];
    cuda::atomic<uint32_t, cuda::thread_scope_system> result;
    cuda::atomic<uint32_t, cuda::thread_scope_system> ready;
    // ready: 0 = empty, 1 = pending, 2 = complete (result valid)
};

struct HostCommandQueue {
    HostCommand slots[CMD_QUEUE_DEPTH];
    // SPSC: host is sole producer, HostCommandDecoder is sole consumer
};
```

---

## New Daemon: HostCommandDecoder (Block 6)

All existing blocks shift up by 1 (workers become Blocks 7+).

Responsibilities:
- Poll `HostCommandQueue` (pinned-mapped, host writes `ready=1`)
- `SET_PIPELINE`: overwrite `PipelineDescriptor.stages[0..n]`, store `n_stages`, bump `version`
- `UPDATE_DIRECTIVE`: patch `stages[stage_idx].tiling`, `dep`, and `params` in-place, bump `version`
- `UPDATE_EVENT`: patch `EventRegistry` entry (Phase 4)
- `REGISTER_EVENT`: append entry to `EventRegistry` (Phase 4)
- After each update: write command `result`, `__threadfence_system()` as needed for
  descriptor visibility, then mark command `ready=2`

---

## Changes Required

| File | Change |
|------|--------|
| `buffer_types.cuh` | Add `StageDirective`, `PipelineDescriptor`, `HostCommand`, `HostCommandQueue` |
| `device_config.cuh` | Add `pipeline*`, `hcq*` pointers |
| `coordinate_daemons.cu` | Add `HostCommandDecoder` block (new Block 6) |
| `scheduler_daemons.cu` | `JobIssuer`: read `pipeline->stages[stage_idx]` instead of buffer `func_type`; seqlock on version |
| `device_agent.cu` | Allocate pinned `PipelineDescriptor`, `HostCommandQueue`; initialize with sensible defaults |
| `host_scheduler.cu` | Add host command serialization thread; `set_pipeline()` / `update_directive()` entry points |
| Block numbering | N_DAEMON_BLOCKS += 1; PersistentCore offset += 1 |

---

## Implementation Decisions (Resolved)

1. **Descriptor reads in `JobIssuer`: seqlock (D9).** Acquire v1, read all stage fields,
   `__threadfence_system()`, acquire v2; retry if odd or v1 ≠ v2.

2. **Multi-stage from the start, not single-stage first (D1).** `JobIssuer`,
   `ScoreBoard`, intermediate buffers, and command handling are shaped around `n_stages > 1`
   from the beginning. Phase 3A may exercise a small default pipeline, but the code path
   is not artificially limited to stage 0.

3. **Startup pipeline policy (D10).** Long term, startup supports a null pipeline state:
   persistent loops spin, but no compute work is issued until both data and a pipeline
   definition exist. In the pre-Python era, install a compatibility default full-layer
   demo pipeline with dummy inputs; a MatrixSum single-stage default is only a temporary
   compatibility shim while that demo path is built.
