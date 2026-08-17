# TAPID Core Profiler Design

**Date:** 2026-08-17  
**Baseline:** `fe272e6` (`N_WORKERS_PER_DEVICE=90`, JobQueue/PromotionQueue/WaitList capacity 1024, parallel SBW promotion)  
**Execution target:** `gpu_node`, L20X (`sm_89`)  
**Scope:** diagnostic instrumentation only; no mega-SOP, scheduler-policy, SOP ABI, tile-size, or WorkerOP semantic changes

## 1. Goal

Build a low-overhead, test-only profiler that explains the nonlinear TAPID prefill
latency at 4, 32, and 64 tokens. It must separate useful WorkerOP execution from
JobIssuer scheduling/issuing, SBW promotion/completion work, worker dispatch and
retirement overhead, and queue starvation.

The profiler must answer these questions with device-timestamp evidence:

1. How long JobIssuer spends preparing a SOP before the first job is issued.
2. How quickly JobIssuer publishes jobs and which queue/backpressure condition stalls it.
3. How quickly SBW promotes ready jobs and whether unrelated SBW work delays promotion.
4. How long a dequeued job waits before its WorkerOP body starts.
5. How long each WorkerOP body runs and how much useful worker concurrency exists.
6. How long retirement takes and how long a worker waits before its next successful dequeue.
7. When ready queues are empty, especially while the WaitList remains nonempty.

GPU utilization and `clock64()` are not accepted as evidence of useful work: the
persistent polling CTAs keep the GPU busy even when no jobs are being computed.
Cross-CTA timing uses `%globaltimer`.

## 2. Non-goals

- Do not fuse SOPs or change the ready frontier.
- Do not change queue capacity, worker count, tile geometry, dependency semantics,
  or scheduling policy during the profiling experiment.
- Do not claim hardware FLOP utilization from wall-clock GPU busy state.
- Do not record every polling iteration or every lane's timestamps.
- Do not expose the profiler as a production API.

## 3. Architecture

### 3.1 Build and runtime modes

All new device data and write sites are guarded by `TAPID_TEST_CORE_PROFILE`.
With the macro absent, the production layout and generated code are unchanged.

An instrumented build supports three runtime modes:

- `Off`: the same instrumented binary executes only a predictable mode check.
- `Aggregate`: phase counters and duration aggregates, with no event ring writes.
- `SampledEvents`: aggregate mode plus a bounded transition/anomaly ring.

`SampledEvents` is used only for the 4-token debugging run. The 32- and 64-token
runs use `Aggregate` to prevent trace volume from becoming a scaling variable.

### 3.2 Sidecar ownership

The profiler is a separately allocated `CoreProfile` sidecar referenced from
`DeviceConfig` only in instrumented builds. It does not modify `Job`, `StageDirective`,
`SOP`, `ScoreBoard`, or WorkerOP ABIs.

The sidecar contains:

- one `IssuerProfile` per device;
- one `SbwProfile` per device, with per-scoreboard visit state;
- `WorkerProfile[N_WORKERS_PER_DEVICE]`, subdivided by WorkerOP;
- queue transition state for every worker's JobQueue and PromotionQueue;
- a bounded event ring used only in `SampledEvents` mode.

JobIssuer and SBW thread 0 exclusively own their aggregates. Worker CTA thread 0
exclusively owns its `WorkerProfile` slot. This avoids global atomics on the normal
per-job accounting path. Atomic reservation is used only for sampled events caused
by real state transitions.

### 3.3 Aggregate primitive

Every timed phase uses the same aggregate shape:

```cpp
struct DurationAggregate {
    uint64_t count;
    uint64_t total_ns;
    uint64_t min_ns;
    uint64_t max_ns;
};
```

Count-like observations use explicit counters rather than overloading duration
fields. Device helpers initialize `min_ns`, update aggregates, enter/leave worker
states, and reserve sampled events. Host-side tests exercise these helpers through
plain value types so aggregation and report math do not require a GPU.

## 4. Measurement Boundaries

### 4.1 JobIssuer scheduling

Scheduling is divided into mutually understandable phases:

1. polling for or fetching a source datablock that can advance;
2. source acquisition to sink datablock claim;
3. sink claim to scoreboard acquisition/initialization;
4. stage decode, validation, weight/dependency binding, and tile planning;
5. remaining bookkeeping before the first stage/job issue operation.

The existing SOP-level `Issue`, `StampStart`, and `StampComplete` trace remains for
cross-checking. The new aggregates split the broad `Issue -> StampStart` interval.

### 4.2 JobIssuer issuing

For every stage, JobIssuer records:

- stage issue wall time;
- jobs attempted and jobs successfully published;
- direct JobQueue publications and WaitList publications;
- JobQueue-full wait time;
- WaitList-full wait time;
- slot-ready/CAS contention time and retry counts;
- total issue rate in jobs/second.

The timestamps surround existing construction/enqueue boundaries; they do not move
or combine the operations.

### 4.3 SBW

SBW records these separately:

- promotion scan time and slots examined;
- dependencies observed ready and jobs successfully promoted;
- PromotionQueue-full/CAS retry time and counts;
- completion-check time;
- completed-scoreboard cleanup/publish time;
- inactive-scoreboard scan time;
- interval between consecutive visits to each active scoreboard.

The last worker that satisfies a dependency records a readiness timestamp in the
profile sidecar. SBW uses it to measure readiness-to-promotion lag without changing
the dependency or scoreboard representation.

### 4.4 Workers

Worker CTA thread 0 timestamps:

1. successful dequeue;
2. entry into the WorkerOP dispatch/body after wrapper setup and CTA barriers;
3. return from the WorkerOP body after CTA completion;
4. completion-accounting finish;
5. the next successful dequeue.

Per worker and WorkerOP, the profiler stores job count, sum/min/max for:

- dequeue to dispatch;
- WorkerOP body;
- body completion to retirement/accounting completion;
- retirement completion to next successful dequeue.

The analyzer computes average useful CTA concurrency as:

```text
sum(all WorkerOP body durations) / measured request wall span
```

It also reports each operation's first start and last finish to expose long tails.
No claim is made that this is an SM hardware occupancy metric.

### 4.5 Useful throughput

The host analyzer derives work from real runtime shapes:

- GEMM-like operations: actual `M*N*K` and the project's FLOP convention;
- causal attention: actual causal query/key work, not dense padded work;
- norm/scan/conv/state operations: elements or state updates per second where a
  FLOP number would be misleading.

Unknown operations remain duration-only rather than receiving fabricated FLOPs.

### 4.6 Queue and WaitList state

Queue empty intervals are reconstructed from real `0 <-> 1` count transitions at
enqueue/dequeue sites. Polling loops do not emit repeated timestamps while the state
is unchanged.

For each worker, the analysis distinguishes:

- WorkerOP active;
- PromotionQueue nonempty;
- JobQueue nonempty;
- both ready queues empty and active-batch WaitList empty;
- both ready queues empty while active-batch WaitList is nonempty.

The last category means that waiting jobs exist for the active scoreboard; it does
not imply every such job is eligible for that particular worker. Both cumulative
duration and longest continuous interval are reported.

## 5. Event Sampling

The sampled ring records only transitions or anomalies:

- JobQueue/PromotionQueue empty-to-nonempty and nonempty-to-empty;
- WaitList empty-to-nonempty and nonempty-to-empty;
- long issuer queue waits;
- long readiness-to-promotion lag;
- long dequeue-to-dispatch or retirement-to-next-dequeue lag.

The ring is bounded, carries a dropped-event counter, and never blocks core work.
Aggregate mode performs no ring reservation. A dropped ring is still usable for
aggregate conclusions but must be called out in the 4-token timeline report.

## 6. Host API and Output

Instrumented `DeviceAgent` allocation/reset/read methods are mirrored by pyshim and
the Python `Session` wrapper. A request resets the profile before submission and
reads it only after completion.

The benchmark writes:

1. raw profile JSON with schema version, commit, build flags, runtime mode, GPU,
   token count, and all counters;
2. a compact console summary grouped by JobIssuer, SBW, WorkerOP, and queue state;
3. a final Markdown report comparing 4/32/64-token scaling.

The existing pipeline trace JSON remains separate. This prevents the new profiler
schema from silently changing the older SOP timeline tooling.

## 7. Overhead Controls

- Only CTA thread 0 reads `%globaltimer` and writes phase aggregates.
- Repeated spin iterations do not repeatedly read the timer when the state is unchanged.
- Per-worker data is single-writer; normal aggregate updates use no atomics.
- Event atomics occur only on state transitions in `SampledEvents` mode.
- `Aggregate` performs no event writes.
- The production build has zero new code because the compile-time flag removes it.

Profiler overhead is measured with:

1. the uninstrumented `fe272e6` binary;
2. an instrumented binary in runtime `Off` mode;
3. the same binary in `Aggregate` mode.

After warmup, repeated 4-token runs are compared by median. Aggregate overhead must
remain below 5%. If it does not, measurement granularity is reduced before scaling
runs; disturbed measurements are not used to diagnose TAPID.

## 8. Verification and Experiment Matrix

All real runs occur through the repository's `gpu run` convention on `gpu_node`.
The remote checkout is isolated and its commit/build flags are captured. Correctness
comparison is required for every measured configuration.

| Tokens | Uninstrumented | Profile Off | Aggregate | SampledEvents |
|---:|:---:|:---:|:---:|:---:|
| 4 | yes | yes | yes | yes |
| 32 | no | yes | yes | no |
| 64 | no | yes | yes | no |

The 4-token run validates counters, sampled transitions, profiler overhead, and
correctness. Paired Off/Aggregate runs at 32 and 64 tokens keep prompt, model, GPU
configuration, and build constant. The 1024-token case is explicitly excluded.

Automated verification includes:

- host tests for aggregation, state transitions, overflow, and JSON/report math;
- source-contract tests proving the compile guard and production-build isolation;
- CUDA integration coverage for reset/read and nonzero real measurements;
- the Qwen3.6-27B real 4/32/64-token correctness and latency runs.

## 9. Final Report

The final report contains:

1. exact commits, GPU/build/runtime configuration, prompts, and correctness results;
2. profiler overhead and any dropped sampled events;
3. wall time and per-token scaling at 4, 32, and 64 tokens;
4. JobIssuer scheduling, stage issue rate, and backpressure breakdown;
5. SBW scan/promotion/completion/cleanup rates and readiness lag;
6. WorkerOP body, wrapper, retirement, wait, long-tail, and effective concurrency;
7. ready-queue-empty and ready-queue-empty/WaitList-nonempty intervals;
8. ranked evidence-backed bottlenecks and narrowly scoped next experiments.

No optimization is folded into the profiler measurements. Optimization proposals
follow only after the instrumented evidence identifies a root cause.
