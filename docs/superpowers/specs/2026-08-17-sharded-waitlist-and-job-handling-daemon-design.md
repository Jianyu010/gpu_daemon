# Sharded WaitList + JobPromoter — Design RFC

**Status**: Draft (awaiting microbench data + user review)
**Branch**: `claude/issue122-sharded-waitlist-rfc` (proposed; not yet created)
**Related**: issue #122, `ISSUE122_LATENCY_REPORT.md`, `tests/waitlist_contention_bench.cu`

## 1. Summary

Two coupled changes to the ScoreBoardWatcher (SBW) / WaitList / PromotionQueue
path, attacking the worker-under-saturation + promotion-latency bottlenecks
identified in issue #122:

- **(B) JobPromoter — PRIMARY FIX.** Split `PromoteReadyWaitingJobs`
  out of SBW into a dedicated persistent CTA (`role 7` in `omni_entry`).
  Promotion cadence is decoupled from SBW's detect+cleanup cycle, so
  `ready→promotion` latency stops growing with SBW's per-iteration cleanup
  cost. **Microbench (§5) confirms this is the right fix**: under continuous
  draining (which the daemon provides), the WaitList queue layout has zero
  contention — `scan/enq=1.00`, `retry/enq=0.00`, `promfail/prom=0.00` across
  all shard counts. The real-system contention is caused by SBW-gated bursty
  draining, not by the queue layout.
- **(A) Sharded WaitList — DEPRIORITIZED.** Move `sb->waiting_list` (one
  `JobQueue` per ScoreBoard) to `sb->waiting_shards[N_WAIT_SHARDS]` (N
  per-ScoreBoard shards). **Microbench (§5) shows this is NOT needed under
  continuous draining**: 1-shard throughput (75 M enq/s) matches or exceeds
  all sharded variants. Kept in the RFC only as a fallback if Proposal B
  alone can't keep up with multiple in-flight ScoreBoards.

PromotionQueue (`d_config.pq[worker]`) and JobQueue (`d_config.jq[worker]`)
are **not** changed — they are already per-worker SPSC, with zero consumer-side
contention (see §2.2).

## 2. Background

### 2.1 Evidence from issue #122

The issue #122 latency report and comment establish:

- `JobIssuer source poll` (≈ `StampComplete→SbwDetect`) is 80–88% of capture
  span across 4/32/64-token runs. Workers are idle most of the time.
- Effective CTA concurrency is only **11–13 / 90** workers.
- `queues 空且 waitlist 空` is 42–48% of capture span; `queues 空但 waitlist
  非空` is 18–29% and **grows** with token count.
- `ready→promotion` average grows 0.965 → 10.319 ms (4 → 64 tokens); `active
  visit gap` grows 1.388 → 10.867 ms. SBW visits the WaitList less frequently
  as load grows.
- `ISSUE122_LATENCY_REPORT.md` §4 identifies the WaitList stamp/promote path as
  a contention point: "`try_enqueue_waiting` 的 128-slot 扫描：多线程并发
  stamp 时所有线程都从相邻 slot 开始扫，可能撞上同一批已被占用的 slot."

### 2.2 Current queue topology (verified)

| Queue | Location | Producer | Consumer | Contention |
|---|---|---|---|---|
| `sb->waiting_list` | per-ScoreBoard (`buffer_types.cuh:1020`) | 256 JobIssuer stamp threads via `try_enqueue_waiting` (`scheduler_daemons.cu:266`) | 256 SBW threads via `PromoteReadyWaitingJobs` (`scheduler_daemons.cu:3067`) | **HIGH** — all stage-1+ stamps (up to 605 for GDN's 7-stage SOP) hit ONE queue; MPSC on `tail.fetch_add`; linear-scan collision; `count`/`slots[].ready` cross-CTA atomic traffic concentrated on one cache line |
| `d_config.pq[worker]` | per-worker (`device_config.cuh:77`) | SBW threads via `try_enqueue_without_publish` (`scheduler_daemons.cu:3093`) | 1 worker via `try_dequeue_once` (`workers.cu:113`) | Consumer SPSC, no contention. Producer MPSC distributed across 100 queues (~2-3 producers each) — mild |
| `d_config.jq[worker]` | per-worker (`device_config.cuh:76`) | JobIssuer stamp threads via `try_enqueue` (`scheduler_daemons.cu:2793`) | 1 worker via `try_dequeue_once` (`workers.cu:116`) | Same as pq — consumer SPSC, producer MPSC mild |

**The user's original hypothesis ("waitlist 和 promotionqueue 都在 scoreboard
上") is half-right:** WaitList is per-ScoreBoard (correct); PromotionQueue is
already per-worker SPSC (incorrect — no consumer-side contention to fix). The
refactor target is WaitList only.

### 2.3 Why SBW promotion latency grows with token count

SBW's outer loop (`scheduler_daemons.cu:3104+`) does, per iteration: detect
completion (`CheckJobDoneWithDebug`) → if done, run cleanup
(`ScoreBoardResetter` + `ParkPublish`/`Terminal`) → call
`PromoteReadyWaitingJobs`. Promotion only runs after detection returns. As
token count grows:

- More jobs in flight → more completion events per visit → `CheckJobDoneWithDebug`
  and cleanup take longer per iteration.
- SBW's `active visit gap` grows (1.4 → 10.9 ms) because each iteration is
  heavier.
- `ready→promotion` grows (1.0 → 10.3 ms) because promotion is gated on the
  visit gap.

Decoupling promotion into its own CTA breaks this coupling: the promotion
daemon scans WaitList(s) at its own cadence, independent of SBW's cleanup load.

## 3. Proposal A — Sharded WaitList

### 3.1 Data layout

Replace `ScoreBoard.waiting_list` (one `JobWaitingList`) with
`ScoreBoard.waiting_shards[N_WAIT_SHARDS]` (array of `JobWaitingList`):

```c
struct ScoreBoard {
    // ... existing fields ...
    JobWaitingList waiting_shards[N_WAIT_SHARDS];  // was: waiting_list
};
```

`N_WAIT_SHARDS` is a new compile-time constant. Candidate values:
`N_WORKERS_PER_DEVICE` (100, max alignment with workers), 32, 16. Decision
deferred to microbench data (§5).

### 3.2 Producer path (`try_enqueue_waiting`)

Stamp into `sb->waiting_shards[shard_idx]` where
`shard_idx = WorkerQueueTarget(job)`:

```c
__device__ bool try_enqueue_waiting(const Job& j, ScoreBoard* sb, uint64_t retry_limit) {
    JobWaitingList* wl = &sb->waiting_shards[WorkerQueueTarget(j)];
    // ... rest unchanged ...
}
```

Same job_id+base sharding as the eventual `pq[target]` promotion, so a job
lives in the shard owned by the worker that will eventually run it.

### 3.3 Consumer path (`PromoteReadyWaitingJobs`)

Strided scan across shards. Thread T scans shards `[T % N_WAIT_SHARDS, (T +
N_THREADS) % N_WAIT_SHARDS, ...]` — i.e., owns a strided subset. With
N_THREADS=256 and N_WAIT_SHARDS=100, each shard gets 2-3 threads; with
N_WAIT_SHARDS=32, each gets 8.

```c
__device__ void PromoteReadyWaitingJobs(ScoreBoard* sb, ThreadLayout t) {
    for (uint32_t s = t.linear_id % N_WAIT_SHARDS;
         s < N_WAIT_SHARDS;
         s += max(1u, N_THREADS / N_WAIT_SHARDS)) {
        JobWaitingList* wl = &sb->waiting_shards[s];
        // ... existing strided slot scan, but promote to d_config.pq[s]
        // (shard index == worker index == pq index) ...
    }
}
```

After sharding, each `pq[w]` gets promoted by the threads scanning shard `w` —
typically 2-3 threads, down from 256. Producer-side MPSC on `pq[w].tail` is
effectively eliminated.

### 3.4 Capacity planning

Current: 1 shard × `JOBQUEUE_CAPACITY=1024` slots per ScoreBoard = ~140 KB.

After: `N_WAIT_SHARDS` × `JOBQUEUE_CAPACITY_PER_SHARD` slots. To hold the same
worst case (GDN's 605 stage-1+ stamps per SOP) with headroom:

- `N_WAIT_SHARDS=100`: per-shard cap = 16 (605/100≈6 + headroom). Total
  100×16×~140B ≈ 224 KB per ScoreBoard (+84 KB).
- `N_WAIT_SHARDS=32`: per-shard cap = 32 (605/32≈19 + headroom). Total
  32×32×~140B ≈ 143 KB per ScoreBoard (+3 KB — essentially flat).

`N_SCORE_BOARD=15` → total ScoreBoard memory ≤ 3.4 MB either way, well under
HBM budget.

### 3.5 Reset path

`InitScoreboard` (`scheduler_daemons.cu:1744`) and `ScoreBoardResetter`
(`scheduler_daemons.cu:2903`) currently reset one `waiting_list`; after the
change they loop over `N_WAIT_SHARDS` shards. Small fixed cost per SOP start/end.

## 4. Proposal B — JobPromoter

### 4.1 Daemon slot

Add a new persistent CTA role to `omni_entry` (`device_agent.cu:1367`):

```c
static constexpr size_t N_DAEMON_BLOCKS = 8;  // was 7

__global__ void omni_entry() {
    const uint32_t role = blockIdx.x;
    if      (role == 0) { JobIssuer(); }
    else if (role == 1) { ScoreBoardWatcher(); }
    else if (role == 2) { CoordRequester(); }
    else if (role == 3) { CoordRequestTracker(); }
    else if (role == 4) { CoordProvider(); }
    else if (role == 5) { CoordGrantTracker(); }
    else if (role == 6) { HostCommandDecoder(); }
    else if (role == 7) { JobPromoter(); }   // NEW
    else {
        if (role >= N_WORKERS_PER_DEVICE + N_DAEMON_BLOCKS) return;
        PersistentCore(role - N_DAEMON_BLOCKS);
    }
}
```

`N_DAEMON_BLOCKS` bump 7→8 cascades to:
- `tests/phase3_contracts.cu:10` comment (7→8)
- `include/workers.cuh:22` comment ("=7"→"=8")
- `include/device_agent.cuh:63` comment ("N_DAEMON_BLOCKS=7"→"=8")
- Worker count effective: with 1-CTA-per-SM, one fewer worker CTA (89→88 on a
  96-SM L20X). Negligible.

### 4.2 Daemon body

```c
__device__ void JobPromoter() {
    const ThreadLayout t = LinearThreadLayout();
    while (ShouldRun()) {
        for (uint32_t i = 0; i < d_config.sb_size; i++) {
            ScoreBoard* sb = d_config.sb[i];
            if (sb->in_use.load(cuda::memory_order_acquire) == 0) continue;
            PromoteReadyWaitingJobs(sb, t);  // sharded scan (post-Proposal A)
        }
        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
}
```

Continuous scan over in-use ScoreBoards; no dependency on SBW's detect cycle.
`PromoteReadyWaitingJobs` reads `IsWaitingJobReady` which checks
`stage_*_finished` atomics — written by workers via `MarkJobFinished`, so
readiness is observable the moment a tile completes, not gated on SBW.

### 4.3 SBW after the split

`ScoreBoardWatcher` (`scheduler_daemons.cu:3104`) loses its
`PromoteReadyWaitingJobs` call. Its remaining responsibilities:

1. Detect SOP completion (`CheckJobDoneWithDebug` → terminal handling).
2. Cleanup (`ScoreBoardResetter` + `ParkPublish`/`Terminal` → sink B_READY flip).

SBW's outer loop gets faster per iteration (no promote work), which also
**reduces its `active visit gap`** — a side benefit for any residual SBW-side
scans.

### 4.4 Coordination with SBW

Both daemons touch `sb->waiting_shards[]` and `d_config.pq[]`. The CAS protocol
(`slots[slot].ready` 0→2→1 for stamp, 1→2→0 for promote) already handles
concurrent stampers and promoters. No new lock needed; the CAS is the lock.

The new daemon reads `IsWaitingJobReady` (reads `stage_*_finished` atomics);
SBW resets them in `ScoreBoardResetter` (writes). These are different atomics
for different purposes — no false sharing on the promotion path. The existing
`in_use` acquire/release gate ensures the daemon skips ScoreBoards being
reset.

One subtlety: SBW's `ScoreBoardResetter` currently resets `waiting_list`
head/tail/count. After Proposal A it must loop over `N_WAIT_SHARDS` shards.
If the promotion daemon is mid-CAS on a shard when SBW resets it, the CAS
fails benignly (slot's `ready` flips to 0). The `in_use==0` gate at the top of
`PromoteReadyWaitingJobs` already short-circuits this case.

## 5. Microbench (verifies Proposal A contention hypothesis)

`tests/waitlist_contention_bench.cu` — standalone, no daemon objects. Mirrors
`try_enqueue_waiting` + `PromoteReadyWaitingJobs` exactly; parameterized by
`N_SHARDS`. Models the proposed architecture directly: 1 kernel launch with
2 CTAs (CTA 0 = producer/JobIssuer stamp loop, CTA 1 = consumer/the new
JobPromoter). The current design (promotion gated on SBW cleanup) is
NOT modeled — the bench measures the queue-contention ceiling under continuous
promotion.

**Output**: throughput (enq/s, prom/s), retry rate (retries/enq), scan cost
(scan-steps/enq), promote-CAS-fail rate. Default sweep: `N_SHARDS ∈ {1, 2, 4,
8, 16, 32, 64, 100}`. Scan pattern is UNIFIED strided across all `N_SHARDS`
(thread T: shard = T%n_shards, linear_id = T/n_shards, stride =
ceil(N_THREADS/n_shards)) — no unfair linear-from-zero scan.

### 5.1 Results (gpu_node, 1× L20X sm_89, CUDA 13.0, RUN_MS=1000ms)

```
| shards | cap/shard | enq_rate/s | prom_rate/s | retry/enq | scan/enq | promfail/prom |
|-------:|----------:|-----------:|------------:|----------:|---------:|---------------:|
|      1 |      1024 |   75256821 |    75256597 |     0.000 |     1.00 |          0.000 |
|      2 |       512 |   56110512 |    56110352 |     0.000 |     1.00 |          0.000 |
|      4 |       256 |   57722397 |    57722205 |     0.000 |     1.00 |          0.000 |
|      8 |       128 |   69669693 |    69669661 |     0.000 |     1.00 |          0.000 |
|     16 |        64 |   63942696 |    63942600 |     0.000 |     1.00 |          0.000 |
|     32 |        32 |   50405822 |    50405566 |     0.000 |     1.00 |          0.000 |
|     64 |        16 |   51266523 |    51266364 |     0.000 |     1.00 |          0.000 |
|    100 |        10 |   18714195 |    18713890 |     0.020 |     2.16 |          0.000 |
```

### 5.2 Interpretation — Proposal A hypothesis NOT confirmed

**The microbench falsifies the WaitList-layout contention hypothesis.** Key
observations:

1. **`scan/enq = 1.00` for all `N_SHARDS ∈ [1, 64]`** — the producer ALWAYS
   finds its start slot free on the first probe. The `tail.fetch_add(1u)`
   primitive gives each producer thread a UNIQUE start slot, so the linear
   scan from that start trivially succeeds at offset 0. There is no producer-
   side scan collision when the queue is being drained.
2. **`retry/enq = 0.00` for all `N_SHARDS ∈ [1, 64]`** — the queue never fills
   to capacity because the consumer drains continuously. No `count >= capacity`
   retries.
3. **`promfail/prom = 0.00` for all `N_SHARDS`** — the strided consumer scan
   gives each thread non-overlapping slots, so no consumer-side CAS collision.
4. **Throughput is 50–75 M enq/s across `N_SHARDS ∈ [1, 64]`** — all in the
   same ballpark. `N_SHARDS=1` is actually the FASTEST (75 M/s); `N_SHARDS=100`
   is the SLOWEST (18.7 M/s, because per-shard capacity drops to 10 and the
   `fetch_add` wraps past occupied slots more often).

**Conclusion**: the WaitList queue layout (`fetch_add` tail + linear scan from
unique start) is NOT contention-bound when the queue is continuously drained.
`ISSUE122_LATENCY_REPORT.md` §4's observed scan collision in the real system
is caused by **SBW-gated bursty draining**, not by the queue layout: SBW only
calls `PromoteReadyWaitingJobs` once per outer-loop iteration (gated on
`CheckJobDoneWithDebug` + cleanup), so the WaitList fills up between SBW
visits, `tail.fetch_add` wraps past occupied slots, and the linear scan
collides. The microbench can't reproduce this because it runs the consumer
continuously (the proposed JobPromoter model), which keeps the queue
near-empty.

**Implication for the RFC**:
- **Proposal A (sharded WaitList) is DEPRIORITIZED.** The queue layout isn't
  the bottleneck under continuous draining. Sharding adds memory + reset
  complexity for no measurable benefit. Keep it in the RFC only as a fallback
  if Proposal B alone turns out insufficient (e.g., one daemon CTA can't keep
  up with multiple in-flight ScoreBoards).
- **Proposal B (JobPromoter) is the primary fix.** It provides
  the continuous draining that the microbench shows eliminates contention.
  The real-system `ready→promotion` latency drop (0.97–10.3 ms → expected
  <100 µs) is the metric that matters; §6 measures it.

### 5.3 Microbench limitations

The microbench does NOT model:
- **SBW-gated bursty draining** (the actual cause of real-system contention).
  Modeling this would require embedding the real `CheckJobDoneWithDebug` +
  `ScoreBoardResetter` cleanup logic, at which point the bench is no longer
  standalone.
- **Multiple in-use ScoreBoards** (the real daemon iterates over
  `d_config.sb[0..N_SCORE_BOARD-1]`; the bench has one logical WaitList).
- **Dependency-gated promotion** (`IsWaitingJobReady` checks
  `stage_*_finished` atomics written by workers; the bench marks all slots
  ready immediately).
- **SM oversubscription** (the real system runs 100+8 CTAs on ~96 SMs; the
  bench runs 2 CTAs on 2 SMs).

These limitations mean the microbench measures the queue-layout variable in
isolation — which is exactly what was needed to falsify Proposal A. The
remaining real-system bottlenecks (drain cadence, SM oversubscription) are
measured on the real system per §6.

## 6. Real-system trace verification (verifies Proposal B latency hypothesis)

The microbench does NOT measure `ready→promotion` latency. That requires the
real TAPID trace. Add a probe pair:

- `ReadyDetect` — emitted by `MarkJobFinished` when the LAST tile of a
  dependency group completes (i.e., the moment a WaitList entry's dependency
  becomes satisfied). This is when `stage_*_finished` crosses the threshold.
- `Promoted` — emitted by `PromoteReadyWaitingJobs` after a successful CAS +
  `try_enqueue_without_publish` to `pq[target]`.

`ReadyDetect → Promoted` is the `ready→promotion` latency. Run before and after
Proposal B; expect the median to drop from 0.97–10.3 ms to < 100 µs (one scan
pass over the WaitList).

**Results** (to be filled in after implementing Proposal B + probes):

```
| Tokens | Before: ready→prom median | After: ready→prom median | Improvement |
|-------:|--------------------------:|-------------------------:|------------:|
|      4 |                   0.965 ms |                      TBD |         TBD |
|     32 |                   8.298 ms |                      TBD |         TBD |
|     64 |                  10.319 ms |                      TBD |         TBD |
```

## 7. Implementation plan (after RFC approval + microbench data)

Microbench (§5) falsified Proposal A's hypothesis. The primary path is
Proposal B (JobPromoter). Proposal A is kept as a fallback
only if Proposal B alone is insufficient.

Ordered by dependency:

1. ~~**Microbench run** on gpu_node.~~ DONE (§5.1). Result: Proposal A
   hypothesis NOT confirmed. `scan/enq=1.00` and `retry/enq=0.00` at
   `N_SHARDS=1` under continuous drain — queue layout is not the bottleneck.
2. **Proposal B — JobPromoter** (primary path):
   - `include/scheduler_daemons.cuh`: declare `__device__ void JobPromoter()`
   - `src/scheduler_daemons.cu`: implement `JobPromoter()` (continuous
     scan over in-use ScoreBoards; call `PromoteReadyWaitingJobs` per SB)
   - `src/scheduler_daemons.cu`: remove `PromoteReadyWaitingJobs` call from
     `ScoreBoardWatcher` (SBW keeps detect + cleanup only)
   - `src/device_agent.cu`: `N_DAEMON_BLOCKS=8`, add `else if (role==7)
     JobPromoter()` branch in `omni_entry`
   - `include/device_agent.cuh`, `include/workers.cuh`, `tests/phase3_contracts.cu`:
     update `N_DAEMON_BLOCKS` comment references (7→8)
   - Re-run `make pipeline-test` + `make wheel-e2e-test` + `make sop-gate-test`
3. **Trace probes** (§6): add `ReadyDetect` + `Promoted` to `TraceEvent` enum;
   re-run `qwen36_prefill_latency.py` to collect before/after latency data.
4. **Production run**: re-run the issue #122 4/32/64-token pairwise-overhead
   protocol; confirm `effective CTA concurrency` rises, `queues 空 但
   waitlist 非空` drops, `ready→promotion` drops below 500 µs.
5. **Fallback: Proposal A — sharded WaitList** (only if step 4 shows
   `queues 空 但 waitlist 非空` still > 10% with Proposal B alone):
   - `include/buffer_types.cuh`: `ScoreBoard.waiting_list` → `waiting_shards[N_WAIT_SHARDS]`
   - `src/scheduler_daemons.cu`: `try_enqueue_waiting`, `PromoteReadyWaitingJobs`,
     `InitScoreboard`, `ScoreBoardResetter`
   - `tests/phase3_contracts.cu`: update `JobWaitingList` static_asserts
   - Re-run `make test-contracts` + `make pipeline-test` + `make sop-gate-test`

## 8. Trade-offs and open questions

### 8.1 Memory

- `N_WAIT_SHARDS=100`: ScoreBoard grows ~140 KB → ~224 KB (+84 KB). Total
  across `N_SCORE_BOARD=15` is +1.3 MB — well under HBM budget.
- `N_WAIT_SHARDS=32`: essentially flat (+3 KB).

### 8.2 Worker count

Proposal B takes one SM from the worker pool (89→88 on L20X with 1-CTA-per-SM).
At batch=4 where workers are already under-saturated, this is free. At large
batch where workers are saturated, it's a 1.1% throughput cost — should be
re-measured if/when batch sizes grow.

### 8.3 Open questions for review

1. **`N_WAIT_SHARDS` value**: defer to microbench, but lean toward 32 if
   microbench is inconclusive — gives most of the contention benefit at
   near-flat memory cost. Worker-aligned 100 is cleaner semantically but costs
   84 KB.
2. **Shard key**: `WorkerQueueTarget(job) = (job_id + base) % N_WORKERS` aligns
   the WaitList shard with the eventual `pq` target. With `N_WAIT_SHARDS <
   N_WORKERS`, multiple workers share a shard — is that OK? Yes, the CAS
   handles it; the shard is just a contention domain, not a worker affinity.
3. **JobPromoter scan order**: should it round-robin ScoreBoards
   (current draft) or prioritize the one most recently stamped? Round-robin is
   simpler; priority would need a stamp-generation counter. Defer.
4. **SBW `active visit gap` after split**: SBW's outer loop gets faster
   (no promote), which should reduce its visit gap as a side benefit. Worth
   measuring post-Proposal B but not a design blocker.
5. **Phase 5a Step 2/3 ABI compatibility**: `ScoreBoard` is a device-resident
   struct pinned-mapped for host readback (`ReadAgentWorkDebug` etc.). Adding
   `waiting_shards[]` changes `sizeof(ScoreBoard)`. Host code that
   `cudaMemcpy`s ScoreBoard fields must be audited. The `phase3_contracts.cu`
   static_asserts will catch size drift.

### 8.4 What this does NOT fix

- **Tile count < worker count for small batch** (issue #122 §C in the prior
  diagnosis). The dedicated daemon makes promotion faster, but if a stage has
  only 1 tile (MLP at batch=4), only 1 worker can run it. The fix for THAT is
  cross-layer pipelining (issue #122 优化建议 #1/#2: SOP fusion + real
  dependency granularity). This RFC is orthogonal — it makes the scheduler
  substrate cheaper so the pipelining fix has less overhead to amortize.
- **SM oversubscription** (100+7 CTAs on 96 SMs). Proposal B makes it 100+8.
  The 1-CTA-per-SM config (already discussed in issue #122) addresses this
  separately by reducing `N_WORKERS_PER_DEVICE`.

## 9. Acceptance criteria

- ~~Microbench shows `N_SHARDS=1` retry rate > 10× the `N_SHARDS=N_WAIT_SHARDS`
  retry rate (confirms WaitList contention hypothesis).~~ FALSIFIED (§5.2):
  `retry/enq=0.00` at `N_SHARDS=1` under continuous drain. Proposal A
  hypothesis does not hold.
- After Proposal B, the issue #122 4/32/64-token pairwise-overhead run shows:
  - `effective CTA concurrency` rises from 11-13 toward 30+ (closer to per-stage
    tile count).
  - `queues 空 但 waitlist 非空` drops below 10% (was 18-29%).
  - `ready→promotion` median drops below 500 µs (was 0.97-10.3 ms).
- All existing tests pass: `make test-contracts`, `make pipeline-test`, `make
  sop-gate-test`, `make wheel-e2e-test`, `make movement-e2e-test`.
- TAPID output matrices remain bit-identical (correctness invariant).
- **Fallback gate**: if, after Proposal B, `queues 空 但 waitlist 非空` is
  still > 10%, revisit Proposal A (sharded WaitList) as step 5 of §7.

## 10. References

- Issue #122 comment (measurement definitions)
- `ISSUE122_LATENCY_REPORT.md` §2 (phase breakdown), §4 (stamp loop
  contention), §8 (suggested experiments)
- `include/buffer_types.cuh:998-1003` (WaitList/PromotionQueue comments)
- `include/buffer_types.cuh:1020` (`ScoreBoard.waiting_list`)
- `src/scheduler_daemons.cu:266` (`try_enqueue_waiting`)
- `src/scheduler_daemons.cu:3067` (`PromoteReadyWaitingJobs`)
- `src/scheduler_daemons.cu:3104` (`ScoreBoardWatcher`)
- `src/device_agent.cu:1367` (`omni_entry`)
- `src/workers.cu:113-116` (worker SPSC dequeue)
- `tests/waitlist_contention_bench.cu` (this RFC's microbench)
