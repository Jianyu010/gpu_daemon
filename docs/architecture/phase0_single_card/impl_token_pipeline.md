# Phase 0 — Token Processing Pipeline & State Machines

## End-to-End Token Flow

```
Host DataFeeder                XPU (omni_entry)              Host MoveOut
───────────────                ────────────────              ────────────

consult ExpertRouterMap
pick target DeviceAgent
call FeedToken()
  enqueue to TokenQueue
  (host-side std::queue)
       │
DeviceAgent MoveIn thread
  dequeue from TokenQueue
  cudaMemcpy → TokenInBuffer[i].matrix
  set status: B_STALED → B_READY ──────────────────────────►
                                   Block 0: JobIssuer
                                     polls B_READY
                                     B_READY → B_INUSE
                                     fetch TokenOutBuffer (B_CLEANED → B_FILLING)
                                     fetch ScoreBoard (in_use 0→1)
                                     InitOutBuffer: copy expert/dims/func_type
                                     ComputeTotalTile → n_tiles
                                     InitScoreboard: n_expected=n_tiles
                                     for each tile (all threads striped):
                                       JobDecoder → tile bounds
                                       ControlDispatch → fill job
                                       try_enqueue → jq[tile%N]
                                     B_INUSE → B_STALED

                                   Block 6+k: Worker[k]
                                     dequeue Job from jq[k]
                                     active_workers[k] = 1
                                     WorkerDispatch(func_type, job, expert_head, t)
                                     active_workers[k] = 0
                                     sb.n_jobs_finished++
                                     (repeat for next job)

                                   Block 1: ScoreBoardWatcher
                                     polls all scoreboards
                                     when n_finished==n_expected
                                          && active_workers==0:
                                       output.status: B_FILLING → B_READY ──────►
                                       BufferCleaner(input.matrix)               DeviceAgent MoveOut
                                       input.status: B_STALED → B_CLEANED        reads TokenOutBuffer
                                       ScoreBoardResetter(sb)                    B_READY → B_STALED
       ◄── MoveIn sees B_CLEANED
  next token reuses this slot
```

---

## TokenInBuffer State Machine

```
          ┌──────────────────────────────────────────────┐
          │                                              │
          ▼                                              │
       B_STALED ──[MoveIn writes data]──► B_READY        │
                                              │          │
                                    [JobIssuer picks up] │
                                              │          │
                                          B_INUSE        │
                                              │          │
                              [JobIssuer done issuing]   │
                                              │          │
                                          B_STALED ──────┘
                                    [SBWatcher buffercleans after
                                     all jobs finish]
                                              │
                                          B_CLEANED
                                              │
                              [MoveIn reuses slot, writes new data]
                                              │
                                          B_READY (cycle repeats)
```

Note: `B_ERROR` is a terminal state set by `Termination()` on fatal error.
`B_CLEANED` only appears on input buffers (output buffers are never zeroed by workers).

## TokenOutBuffer State Machine

```
B_CLEANED ──[JobIssuer claims it]──► B_FILLING
                                         │
                          [SBWatcher detects batch complete]
                                         │
                                     B_READY ──[MoveOut reads result]──► B_STALED
                                                                              │
                                                         (recycled; host resets to B_CLEANED
                                                          before next use — or MoveOut does it)
```

---

## JobQueue (Per-Worker Ring Buffer)

Each worker has a dedicated `JobQueue`. JobIssuer is the sole producer; the worker is the sole consumer.

```cpp
struct Slot {
    Job job;
    cuda::atomic<uint32_t, thread_scope_device> ready{0};
};

struct JobQueue {
    Slot     slots[JOBQUEUE_CAPACITY];
    uint32_t capacity;
    atomic<uint32_t> head, tail, count;
};
```

**Enqueue** (`try_enqueue`, called by JobIssuer — multiple threads, one per tile stripe):
1. CAS `tail → tail+1` to reserve a slot.
2. Wait until `slots[slot].ready == 0` (slot is free; worker cleared it after dequeue).
3. Write `job` fields.
4. `count.fetch_add(1)`, `__threadfence()`, `ready.store(1)`.
5. `sb->n_jobs_published.fetch_add(1)`.

**Dequeue** (worker block, single thread per queue):
1. Spin until `slots[head % cap].ready == 1`.
2. Copy job to shared memory.
3. `count.fetch_sub(1)`, `ready.store(0)` (releases slot for reuse).
4. `head.fetch_add(1)`.

The `ready` flag serves as the slot-level handshake. Without it, a fast-running JobIssuer
could wrap the tail around and overwrite a slot the worker hasn't consumed yet.

---

## ScoreBoard

Tracks one token batch from issue to completion.

```cpp
struct ScoreBoard {
    int32_t   epoch_id;
    atomic<uint32_t> n_jobs_expected;    // set by JobIssuer at init
    atomic<uint32_t> n_jobs_published;   // incremented as tiles enqueue
    atomic<uint32_t> n_jobs_finished;    // incremented by workers on completion
    TokenInBuffer*   input;
    TokenOutBuffer*  output;
    volatile uint32_t active_workers[N_WORKERS_PER_DEVICE];  // bitmask
    atomic<uint32_t> in_use;
};
```

Completion condition (checked by ScoreBoardWatcher each scan):
```
n_jobs_finished == n_jobs_expected
&& in_use == 1
&& n_jobs_expected > 0
&& all(active_workers[i] == 0)
```

The `active_workers` bitmask prevents a false completion when a worker has incremented
`n_jobs_finished` but is still in the middle of the compute function (e.g., mid-store to
output buffer). ScoreBoardWatcher waits until every worker has cleared its active flag.

Pool size `N_SCORE_BOARD` allows multiple token batches to be in-flight simultaneously
(one per scoreboard). JobIssuer round-robins through the pool, skipping slots where
`in_use != 0`.

---

## Host Thread Roles

### MoveIn (per DeviceAgent)
- Owns a host-side `std::queue<TokenData>` (the `TokenQueue`).
- Loops: if `TokenQueue` non-empty AND a `TokenInBuffer` slot is `B_STALED`:
  - `cudaMemcpy` token data → slot's matrix
  - `status.store(B_READY)`
- The store is system-scope so JobIssuer observes it immediately.

### MoveOut (per DeviceAgent)
- Polls all `TokenOutBuffer` slots for `B_READY`.
- On finding one: reads/processes result, stores `B_STALED`.
- (In demo: logs result. In production: feeds to next pipeline stage or returns to caller.)

### DataFeeder (HostScheduler-level)
- Generates or receives token batches.
- Consults `ExpertRouterMap` to decide which device(s) can serve the target expert.
- Calls `DeviceAgent::FeedToken()` on the chosen device (round-robins eligible devices
  by token queue length).
- Controls burst rate and long-pause intervals to simulate realistic server traffic patterns.
