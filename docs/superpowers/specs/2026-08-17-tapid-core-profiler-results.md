# TAPID Core Profiler and Qwen3.6-27B Prefill Results

**Date:** 2026-08-17  
**Branch:** `codex/issue122-core-profile`  
**Target:** `gpu_node`, NVIDIA L20X (`sm_89`)  
**Design:** `docs/superpowers/specs/2026-08-17-tapid-core-profiler-design.md`  
**Plan:** `docs/superpowers/plans/2026-08-17-tapid-core-profiler.md`

## Executive conclusion

The current 129-SOP ready frontier is a primary TAPID prefill bottleneck. The
measurements support the proposed SOP fusion experiment much more strongly than
they support further queue-capacity tuning:

- JobIssuer spends a median **20.343 / 44.107 / 65.603 seconds** in source polling
  for 4 / 32 / 64 tokens. That is **80.3% / 83.4% / 87.7%** of the corresponding
  aggregate capture span. It issues exactly 129 SOPs in every run.
- The 90 workers achieve only **13.11 / 10.89 / 12.24 useful CTA concurrency**
  after correcting the sampled-time estimator. This is only 12–15% of the
  configured worker population.
- Workers spend **60.3% / 72.8% / 75.1%** of aggregate CTA capacity with both
  ready queues empty. Of that, **18.4% / 24.8% / 29.3%** has a non-empty waitlist:
  dependency-blocked work exists, but workers cannot dequeue it.
- JobIssuer attempts and publishes all **42,017 jobs** without a single measured
  JobQueue-full or WaitList-full interval. SBW promotes **41,888** of those jobs.
  The current per-worker capacities of 1,024 are not the measured bottleneck.
- Job stamping itself takes only **0.854 / 1.011 / 1.090 seconds**, at roughly
  **49.2k / 41.6k / 38.5k jobs/s**. It matters, but it is far smaller than source
  polling and worker starvation.
- SBW readiness-to-promotion mean latency grows from **0.965 ms** at 4 tokens to
  **8.298 ms** at 32 and **10.319 ms** at 64. Promotion throughput falls from
  about **1,654/s** to **793/s** and **560/s**.

The next performance change should therefore fuse a small number of consecutive
layers/SOPs—four layers is a good first experiment—and remove unnecessary full
barriers inside the fused SOP. In particular, attention output should feed FFN
with row/token readiness, while the next attention boundary may retain its true
batch-wide dependency. Measure the fused version with this profiler before
attempting all 64 layers.

## What was implemented

All instrumentation is compiled only with `TAPID_TEST_CORE_PROFILE`. The normal
library has no profile sidecar ABI or profile hot-path calls.

The profile build now provides:

1. JobIssuer durations for source polling, sink claim, scoreboard claim,
   plan/bind, pre-issue setup, and parallel stage issuing.
2. Per-WorkerOP issue counts/rates and JobQueue, WaitList, and slot-contention
   enqueue probes.
3. SBW scan, completion-check, cleanup, inactive-scan, visit-gap,
   readiness-to-promotion, and promotion-enqueue metrics.
4. Worker dequeue-to-dispatch timing.
5. WorkerOP body timing, exact job counts, output-element counts, and MNK work.
6. Worker retirement and retirement-to-next-dequeue timing.
7. Worker time with ready queues empty, separated by whether the waitlist is
   empty or non-empty.
8. A bounded sampled-event ring for queue/waitlist transitions and the existing
   complete pipeline trace for SOP issue/completion order.

The host exposes reset/read through the Python ABI. Reset and read use a dedicated
nonblocking CUDA stream and pinned staging memory, because a synchronous copy on
the persistent-kernel stream waits forever behind `omni_entry`.

### Perturbation controls

- Worker body timing is sampled deterministically at 1 in 8 jobs. `jobs_seen`
  remains exact, and sampled duration/MNK/output totals are scaled after
  cross-worker aggregation.
- Idle queue state is checked once per 64 empty polls.
- Dependency-ready timestamps publish only the dependency form declared by the
  stage instead of four redundant 64-bit atomics per job.
- SBW aggregation uses shared counters before publishing global aggregates.
- The profile scheduler object uses `--maxrregcount=112`. Final resource usage is:

| Function | Normal registers | Profile registers |
|---|---:|---:|
| `omni_entry` | 254 | 254 |
| `ScoreBoardWatcher` | 112 | 112 |
| `JobIssuer` | 99 | 112 |
| `PersistentCore` | 150 | 150 |

An earlier profiler build let SBW and `omni_entry` rise to 255 registers and was
itself a major slowdown. Those results were discarded.

## Measurement setup

- Model: immutable `Qwen/Qwen3.6-27B` revision
  `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`.
- Token IDs: `[23066] * N`, for exact lengths 4, 32, and 64. The TAPID row
  dimension was not changed.
- TAPID configuration: one batch, 90 workers, 4 work slabs, JobQueue 1,024,
  PromotionQueue 1,024, WaitList 1,024, parallel SBW promotion.
- Each CUDA run was launched through `gpu run`; no bare CUDA process was used.
- Forward wall time excludes model loading and weight binding.
- Aggregate overhead uses alternating Off→Aggregate measurements within the same
  loaded session and GPU reservation.
- Profile ABI schema: 2; profile sidecar size: 8,653,080 bytes.

Raw JSON is retained on `gpu_node` under:

```text
/data/ljy/software/gpu_daemon-issue122-core-profile/golden/real/issue122-core-profile/
  4-paired-schema2/
  32-paired-schema2/
  64-paired-schema2/
  4-sampled-schema2/
```

A local ignored copy is under
`golden/real/issue122-core-profile-results/` in the isolated worktree.

## End-to-end wall time and profile overhead

| Tokens | Transformers forward | TAPID Off median | TAPID Aggregate median | Paired overhead samples | Median paired overhead |
|---:|---:|---:|---:|---|---:|
| 4 | 0.635 s | 25.886 s | 25.351 s | +7.93%, -2.07%, -10.22% | **-2.07%** |
| 32 | 0.278 s | 53.276 s | 52.881 s | -4.61%, +3.22% | **-0.69%** |
| 64 | 0.284 s | 72.604 s | 74.814 s | +6.75%, -0.57% | **+3.09%** |

The required 4-token median overhead gate of at most 5% passes. The 32/64 runs
also remain within 5% by their paired median. A single pair can still differ by
more than 5%, which is why unpaired absolute timing is not a valid way to judge
instrumentation overhead on this node.

Before the final low-overhead build, an entirely uninstrumented 4-token run gave
26.105, 29.055, and 30.026 seconds (median 29.055 seconds). The difference from
the newer 25.886-second Off median is normal node/GPU-period variation, not a
claimed product speedup.

All TAPID results were finite and deterministic within each token length:

| Tokens | Relative RMS error | Cosine similarity |
|---:|---:|---:|
| 4 | 0.003906 | 0.99999238 |
| 32 | 0.003859 | 0.99999255 |
| 64 | 0.004229 | 0.99999107 |

The existing diagnostic threshold triggers, but it is explicitly diagnostic and
not a pass/fail correctness policy. No profiler run produced NaN or Inf.

## JobIssuer: the SOP boundary dominates

Median aggregate results:

| Tokens | SOPs | Source poll | Source poll / capture | Pre-issue | Plan/bind | Stage issue |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 129 | 20.343 s | 80.3% | 3.668 s | 0.183 s | 0.854 s |
| 32 | 129 | 44.107 s | 83.4% | 7.097 s | 0.344 s | 1.011 s |
| 64 | 129 | 65.603 s | 87.7% | 7.258 s | 0.513 s | 1.090 s |

`source_poll` begins when JobIssuer searches for the next source/frontier and
ends only when it claims a ready source. For this one-batch pipeline, the 128
intermediate sources become ready only after SBW recognizes the previous SOP's
completion. The increasing source-poll share directly measures the serialized
ready frontier described in the hypothesis.

The complete 4-token pipeline trace contains 129 each of `Issue`, `StampStart`,
`StampComplete`, and `SbwDetect`, plus 128 `ParkPublish` events. Across the 129
SOPs:

| Trace interval | Count | Total | Median | P95 | Max |
|---|---:|---:|---:|---:|---:|
| Issue → StampStart | 129 | 0.178 s | 1.363 ms | 1.474 ms | 2.074 ms |
| StampStart → StampComplete | 129 | 0.961 s | 6.099 ms | 10.205 ms | 13.899 ms |
| StampComplete → SbwDetect | 129 | 21.175 s | 148.244 ms | 262.454 ms | 285.319 ms |
| SbwDetect → next Issue | 128 | 0.831 s | 6.454 ms | 7.101 ms | 9.135 ms |

`StampComplete → SbwDetect` includes execution of the current SOP and its tail;
it is not all scheduler overhead. The architectural problem is that JobIssuer
cannot publish the next SOP during that interval, so independent work from the
next layer cannot fill the current SOP's tail.

## Queue capacity and issuing speed

Every token length has the same topology because row dimension and tiling were
held fixed:

- 42,017 JobIssuer enqueue attempts and publications.
- 41,888 waitlisted jobs later promoted by SBW.
- 609 total stages across 129 SOPs.
- 0 JobQueue-full duration/retries.
- 0 WaitList-full duration/retries.
- 0 promotion-queue failures and 0 promotion CAS failures.

The 1,024-entry per-worker queue/waitlist capacities therefore already contain
the current request without capacity backpressure. With 42,017 jobs striped over
90 workers, the average is about 467 jobs per worker, also below 1,024. Mega-SOP
work must still validate the maximum per-worker distribution, but capacity growth
is not justified by the present measurements.

The measured issue rate declines only moderately with tokens:

| Tokens | Stage-issue wall | Effective issue rate |
|---:|---:|---:|
| 4 | 0.854 s | 49.2k jobs/s |
| 32 | 1.011 s | 41.6k jobs/s |
| 64 | 1.090 s | 38.5k jobs/s |

The larger `pre_issue` cost remains a secondary optimization target. It includes
serial scoreboard/scratch setup and validation before the parallel stamp loop.
It should be revisited after SOP fusion, because a mega-SOP can trade 128 frontier
waits for a larger one-time parse/setup bubble.

## SBW and worker starvation

| Tokens | Corrected useful CTA concurrency / 90 | Queues empty, waitlist empty | Queues empty, waitlist non-empty | Mean ready→promotion | Mean active visit gap | Promotions/s |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 13.11 | 41.9% | 18.4% | 0.965 ms | 1.388 ms | 1,654 |
| 32 | 10.89 | 48.1% | 24.8% | 8.298 ms | 7.901 ms | 793 |
| 64 | 12.24 | 45.8% | 29.3% | 10.319 ms | 10.867 ms | 560 |

The queue percentages use `90 * capture_span` as the denominator and sum state
time over all workers. “Waitlist non-empty” is the most actionable starvation
state: work has already been created but dependencies/SBW have not made a job
dequeueable. “Waitlist empty” includes the serialized gap before the next SOP is
published.

The sampled worker wrapper intervals tell the same story:

| Tokens | Dequeue → dispatch mean | Body complete → retirement mean | Retirement → next dequeue mean |
|---:|---:|---:|---:|
| 4 | 11.3 µs | 257 µs | **45.0 ms** |
| 32 | 18.9 µs | 233 µs | **97.7 ms** |
| 64 | 34.0 µs | 243 µs | **135.8 ms** |

The first two intervals are bookkeeping around a dequeued job. They are small
relative to the rapidly growing delay before that worker can dequeue another
job. The retirement interval includes the completion atomics/fences and is a
secondary micro-optimization target, not the source of tens of seconds of wall
time.

The useful-concurrency values are recomputed from each JSON file's per-WorkerOP
sample totals after cross-worker aggregation. The JSON files were written by the
pre-fix analyzer and contain an approximately 2x-low stale scalar for this one
field; commit `4e091d1` fixes future report generation. All per-op samples,
exact job counts, and queue-state values in those JSON files are unchanged.

The sampled MNK metadata gives only about **0.021 / 0.080 / 0.113 effective
TFLOP/s** for 4 / 32 / 64 tokens. It is an approximate dense-operation work-rate,
not a hardware-counter measurement, but together with 11–13 useful CTAs out of
90 it rules out “workers are continuously saturating FLOPs” as the system-level
explanation.

The dominant WorkerOP consumers by summed sampled CTA time are consistently:

| WorkerOP | Jobs | 4-token CTA·s | 32-token CTA·s | 64-token CTA·s |
|---|---:|---:|---:|---:|
| Down projection accumulation | 2,560 | 141.8 | 214.7 | 360.4 |
| Gate/up SwiGLU | 8,704 | 91.7 | 138.9 | 190.9 |
| GDN input projection | 6,192 | 36.5 | 86.7 | 119.8 |
| Output projection accumulation | 1,920 | 31.7 | 58.8 | 99.6 |
| QKV projection | 1,792 | 10.3 | 18.5 | 31.4 |
| FA output projection accumulation | 640 | 10.6 | 20.0 | 31.5 |
| GDN scan | 4,608 | 1.9 | 16.5 | 37.8 |

These are summed parallel CTA durations, so they must not be added to wall time.
They identify later kernel/tile optimization targets after scheduling exposes
enough parallel work.

## Sampled-event limitation

The latest 4-token sampled run took 23.178 seconds and attempted to write 71,092
queue-transition events. The 8,192-record ring retained the first 8,192 and
dropped 62,900. Its retained distribution is dominated by promotion-queue
nonempty/empty transitions. It is useful for an early timeline but not a complete
run-wide count. The separate 652-record pipeline trace is complete and is the
source of the SOP interval table above.

## Recommended next experiments

1. Fuse four consecutive layers/SOP groups without changing the public scheduler
   ABI. Use an internal weight-binding side table only if the fused representation
   outgrows the existing role bytes.
2. Encode dependencies at their true granularity inside the fused SOP. Allow each
   ready attention-output token/row to enter FFN immediately; keep a full barrier
   only before the next operation that truly requires the full sequence.
3. Re-run 4-token Off/Aggregate pairs first. Compare SOP count, source-poll time,
   queue-empty fractions, useful CTA concurrency, and wall time. A useful fusion
   must reduce all five, not only wall time in one noisy run.
4. If source polling falls but waitlist-nonempty time remains high, separate or
   prioritize SBW promotion work. The 8–10 ms mean ready-to-promotion latency at
   32/64 tokens is already large enough to leave many workers idle.
5. Only after scheduling improves, optimize the largest WorkerOPs and increase
   tile sizes. Today the system does not expose enough concurrent compute for a
   tile/FLOP optimization to address the dominant wall-time loss.

## Verification

- Local profiler/source/runner tests: **21 passed**.
- Remote `core_profile_test`: **PASS**.
- Remote normal and profile `sm_89` Python libraries both build.
- Python/C++ profile ABI size and schema agree.
- 4/32/64 real-model Off/Aggregate runs completed with finite outputs.
- Latest 4-token SampledEvents run completed; dropped-event count is reported.
