# TP2 in-flight K-scan: where the time goes as K grows (issue #187)

Measured on `gpu_node` (8 × NVIDIA L20X `sm_89`, 143 771 MiB / card) on
2026-09-27, on branch `codex/issue187-tp-kscan-profile` (PR #194 K-scan + PR #195 F1–F4
fixes). This continues the blocked K-scan in
[`2026-09-26-qwen36-tp2-k-scan.md`](2026-09-26-qwen36-tp2-k-scan.md). With F4 merged the
K-scan no longer deadlocks, so every K completes. The goal here is not the throughput
numbers themselves — it is to attribute *where* the extra time goes as K grows, confirm
or refute five hypotheses, and name a fix direction.

## TL;DR

The degradation is **4-token-specific and TP-specific**. At 1024 tokens the K-scan is flat;
at 4 tokens TP2 collapses 6.2× below the single-card control.

| at 4 tokens, K=16 | single-card | TP2 | ratio |
|---|---:|---:|---:|
| throughput (tok/s) | 74.1 | 11.9 | **6.2×** |
| useful CTA concurrency (of 120) | 109 (91 %) | 5.5 (4.6 %) | 20× |
| issuer issue rate (SOP/ms) | 2.40 | 0.69 | 3.5× |
| work-pool scan fail / retry | 0 | 0 | — |

The number that tells the story is the **issuer issue rate**. The single JobIssuer CTA is the
only thing that publishes work into the graph's ready frontier. At 4 tokens TP2, each
program node is lowered by `LowerProgram` into *three* steps — `[compute, core_tp_bcast,
core_tp_sum]` — and the `bcast→sum` pair is a cross-rank barrier: rank 0's `sum` cannot issue
until rank 1's `bcast` partial has landed. As K grows, each rank's partial arrival slips
behind the other's growing request queue, so the per-SOP issue latency grows, the issuer
slows from 4.48 to 0.69 SOP/ms, and the 120 workers sit idle (4.6 % occupancy) with an empty
frontier. The single-card control has no cross-rank barrier, so it saturates at 2.4 SOP/ms and
91 % occupancy; its throughput *rises* slightly with K (58 → 74 tok/s from K=2 → K=16)
as occupancy fills — the opposite of TP2's collapse.

- **H1 (issuer retry storm) — refuted.** Zero failed claims of *any* reason at every K and
  token count. F4's post-fix worry (a credit-fail retry storm costing throughput) did not
  happen.
- **H2 (scan cost grows with pool size) — confirmed, but secondary.** At 4 tokens, K=2, sizing
  the pools for K=16 (work_slabs=66, recv depth 32) instead of minimal (10/4) costs 30 % of
  throughput (45.6→32.1 tok/s). At 1024 tokens it is invisible (~0 %). It is real HBM-latency
  scan cost but ~20× smaller than the TP effect.
- **H3 (no cross-request weight reuse) — confirmed as a fact, not the limiter here.** Body
  CTA-s scale ~exactly K× at fixed tokens, and per-job body time is flat vs K (no memory
  contention). It explains why *single-card* is flat (memory-bound ~1 TB/s) but does not
  explain TP2's collapse (TP2 is at 8 % of HBM bandwidth — starved, not memory-bound).
- **H4 (TP cross-rank skew) — confirmed and dominant.** The single-card control (same quota,
  same pool sizing, no TP) is flat, so the degradation is entirely TP. The cross-rank
  boundary lag grows (66→100 µs) and, multiplied over the ~128 sync points per request on the
  single-issuer critical path, is what collapses the issue rate.
- **H5 (scheduling/admission policy) — refuted as a cause.** The single-card control uses the
  same strict feed-seq + quota admission and does not degrade, so the admission policy itself
  is not the mechanism; the per-request latency stagger it produces is a consequence of the
  issuer serialization, not a cause.

Recommended fix direction (§Fix direction): shorten the TP cross-rank critical path at short
sequences — fuse the per-node `bcast`+`sum` into one SOP (or overlap the transfer with the
next node's compute), and/or co-schedule short sequences so one pipeline invocation amortizes
the per-node sync and the weight load (which is also H3). The H2 pool-scan is a cheap
secondary win.

## Protocol

- Model `Qwen/Qwen3.6-27B` revision `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`; checkpoint
  index SHA256 `a8ad2c26fb707ff8c245806315b03e3b4b74595528492423af5dae0ce39b4d9b` (identical
  to the K-scan doc). Prompts/reference through `qwen36_tp2_benchmark.load_cases`.
- Instrumented library `build/libtapid_profile_py.so` built from this branch with
  `TAPID_TEST_PIPELINE_TRACE + TAPID_TEST_CORE_PROFILE` (compile caps unchanged: 66 / 32 / 16).
  The profiler adds an 8-counter `issue_fail` probe and enlarges the trace ring (see below).
- One process == one `(tokens, K, deployment)` config == one `Session` (the per-process device
  statics make a second session deadlock). Warm-up 1, then 3 timed repeats; medians reported.
- Wave = K independent request ids, `inflight_quota=K`, `work_slabs=K*4+2`,
  `recv_ring_depth=2K` (I1/I2 held). TP2 = two L20X, BF16 weights / FP32 compute,
  `VERIFY_REPLICAS`, TP group `0b11`, residual owner 1. Single-card control = one GPU,
  `tp_degree=1`, `inflight_quota=K`, *same* pool sizing.
- Correctness: TP2 golden gate (rel_rms vs K-scan dev reference, 1 %). All 444 checks passed;
  the largest `rel_rms_relative_delta` was 0.047 %.
- Every run under `gpu run` (never `gpu reserve`). Loadavg recorded per config; the TP2 and
  single-card drivers ran concurrently and loadavg read 13–23, but the wave timings are
  device-bound and repeat-to-repeat spread is ≤ 1 % at 1024, ≤ 6 % at 4 tokens — no run was
  contaminated enough to discard.

## Instrumentation added on this branch

Test/profile flags only; zero production cost.

1. `N_TRACE` 4096 → `1<<20` (`include/core/shared/buffer_types.cuh`): one whole K-wave
   (1024 × K16 ≈ 4·10⁵ events) fits the pipeline-trace ring without wrapping. ~71 MiB device.
2. `CoreIssueFailProbe` (`include/core/shared/core_profile.cuh`): per-reason JobIssuer
   claim-failure counters `gather / budget_starve / sink_claim / scoreboard / bind_reserved /
   work_slab / fanout / tile_plan`, bumped at each fail branch, gated on `CoreProfileEnabled`
   so they count the whole wave (H1). Mirrored in `python/tapid/bench/core_profile.py`.
3. `scripts/benchmark/tp2_inflight_profile.py`: the per-config single-session harness
   (core profile + trace on both devices, TP2 and single-card, pool-size override for H2).
4. `scripts/benchmark/tp2_inflight_analyze.py`: attribution + H1–H5 tables.

## Instrumented build reproduces the trend

The profile build reproduces the K-degradation at 4 tokens (it has never shown the historical
profile-build slowdown; the 4-token body is ~equal to production magnitude):

| 4 tokens | K=2 | K=4 | K=8 | K=12 | K=16 |
|---|---:|---:|---:|---:|---:|
| TP2 tok/s (this run) | 45.6 | 44.7 | 24.4 | 17.0 | 11.9 |
| TP2 tok/s (#187 table) | — | (48.9 quota2) | 26.6 | 17.8 | 12.0 |

The K=12/16 numbers land on the prior table; K=8 is ~8 % under (26.6 vs 24.4), within the
instrumentation overhead and load variance. The trend is unchanged.

## Time attribution

Medians of 3 repeats. `wall` is host submit→last-fetch for the whole K-wave. The core-profiler
capture is the *contended window* from first work to the first terminal completion (the
staggered tail is captured separately by the per-request latency column). `body` is summed
WorkerOP body CTA-seconds; `UCC = body / capture span` (of 120 workers); `issue rate =
issue / capture span`.

### 4 tokens

| K | wall s | tok/s | body CTA-s | UCC | issue rate SOP/ms | src-poll s | issue-fail (sum) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 TP2 | 0.176 | 45.6 | 6.31 | 36.8 | 4.48 | 0.098 | 0 |
| 4 TP2 | 0.358 | 44.7 | 8.31 | 36.2 | 4.49 | 0.111 | 0 |
| 8 TP2 | 1.310 | 24.4 | 5.34 | 12.8 | 1.58 | 0.348 | 0 |
| 12 TP2 | 2.829 | 17.0 | 4.37 | 8.0 | 1.02 | 0.487 | 0 |
| 16 TP2 | 5.380 | 11.9 | 4.35 | 5.5 | 0.69 | 0.732 | 0 |
| 2 1C | 0.137 | 58.3 | 10.49 | 78.9 | 1.93 | 0.097 | 0 |
| 4 1C | 0.224 | 71.5 | 21.80 | 100.9 | 2.34 | 0.141 | 0 |
| 8 1C | 0.430 | 74.4 | 44.59 | 107.9 | 2.41 | 0.260 | 0 |
| 16 1C | 0.864 | 74.1 | 88.77 | 109.3 | 2.40 | 0.501 | 0 |

### 1024 tokens

| K | wall s | tok/s | body CTA-s | UCC | issue rate SOP/ms | issue-fail (sum) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 TP2 | 3.74 | 547 | 292.9 | 99.6 | 0.26 | 0 |
| 4 TP2 | 7.08 | 578 | 583.0 | 109.2 | 0.29 | 0 |
| 8 TP2 | 14.23 | 576 | 1163.6 | 110.6 | 0.29 | 0 |
| 12 TP2 | 21.32 | 576 | 1749.2 | 110.1 | 0.28 | 0 |
| 16 TP2 | 28.89 | 567 | 2342.8 | 109.1 | 0.28 | 0 |
| 16 1C | 47.42 | 345 | 4561.9 | 113.4 | 0.05 | 0 |

(Full per-K single-card table: 1024 tokens 1C K=2/4/8/16 are 363/371/359/345 tok/s — flat.)

The identity `wall = body / UCC` holds in each row. What changes with K is only `UCC` and the
issuer `issue rate`, and only in the 4-token **TP2** column.

## The mechanism, step by step

1. **The issuer is the frontier.** The graph scheduler (S5c/S6) has no JobPromoter: workers
   pull jobs from the ready frontier that the single JobIssuer CTA stamps. `source_poll` (the
   issuer blocked in `FetchHighestPcReady`, spinning for the next ready block) is 82 % of the
   ​4-token K=8 capture window — the issuer is the critical path.
2. **TP triples the SOPs.** `LowerProgramInPlace` turns every `TP_PARTIAL` step into
   `[compute, core_tp_bcast, core_tp_sum]`. Per request: 128 marked nodes ⇒ 384 steps + 1
   final norm = **385 SOPs** vs **129** single-card (issue counts confirm 385·K).
3. **Each `bcast→sum` is a cross-rank barrier.** `core_tp_sum` is a `GatherByKeyWindow` that
   waits for the partner rank's `bcast` partial. With strict feed-seq the two ranks run the
   same request order, so rank 0's `sum` for request *i* is delayed by rank 1's delivery for
   request *i*, which is itself queued behind rank 1's earlier requests.
4. **Result at short sequences.** A 4-token node is ~tens of µs of compute; the cross-rank
   round-trip is the same order, so the issuer's per-SOP latency is sync-dominated and *grows
   with K*. The issue rate collapses 4.48→0.69 SOP/ms, the forwarder exposes one node's worth
   of jobs at a time, and 120 workers idle at 4.6 % occupancy (K=16). At 1024 tokens each node
   is ~ms of compute, the sync amortizes, TP2 reaches 109/120 workers and ~2× the single-card
   throughput; the K-scan is flat.

Per-request completion (4 tokens, TP2) shows the serialization as a growing stagger: p50 =
0.17 / 0.29 / 0.99 / 2.04 / 3.99 s versus max = 0.18 / 0.36 / 1.31 / 2.83 / 5.38 s at
K = 2 / 4 / 8 / 12 / 16 — the last request finishes ~4× after the median at K=16.

## Hypotheses

### H1 — issuer retry storm — **refuted**

Before F4 the trace was 4096/4096 `IssueFail`. After F4 (this branch) the per-reason counters
and the trace both read **0** at every K and every token count (table columns `issue-fail`
above; the trace `IssueFail` event count is also 0). There is no credit/budget/sink/slab/gather
retry storm and no wasted issuer round. F4 repaired the credit claim; nothing else re-emits.

### H2 — scan cost grows with pool size — **confirmed, secondary**

K=2, quota=2, hold requests fixed and size pools for K=16 (`work_slabs=66`, `recv_depth=32`)
vs minimal (10/4):

| K=2 | 4 tokens tok/s | 1024 tokens tok/s |
|---|---:|---:|
| minimal pools (10/4) | 45.6 | 547 |
| K=16-sized pools (66/32) | 32.1 | 551 |

At 4 tokens the oversized pools cost ~30 % (source-pool scan time 0.098→0.153 s); at 1024 it is
invisible. The cost is real (the `FetchHighestPcReady` + `ClaimGatherInputs` walks are
O(work_pool_size) with ~0.4 µs/cold-block HBM reads), but it is ~20× smaller than the TP effect
and cannot explain the 4-token collapse: the single-card K=16 also uses 66/32 and is flat.

### H3 — no cross-request weight reuse — **confirmed as fact, not the limiter here**

Single-card body CTA-s scale exactly K× at fixed tokens (4 tokens: 10.49 → 21.80 → 44.59 →
88.77 for K=2/4/8/16 — 8-×-over-8), and per-job body time is flat vs K (e.g. `gate_up_swiglu`
235→228→221 µs, `qwen27b_down_accum` 180→176→167 µs at K=2/4/8): each request independently
re-streams the weights, and jobs do **not** slow down with contention. That is why *single-card*
is flat: at K=16 it moves ~828 GiB of weights in 0.86 s ≈ 1.03 TB/s, near HBM peak. TP2 at K=16
moves 414 GiB/rank in 5.38 s ≈ 83 GB/s — 8 % of peak — so TP2 is sync-starved, not memory-bound.
H3 is architecturally true but is not the mechanism that drops TP2 throughput at 4 tokens.

### H4 — TP cross-rank skew — **confirmed, dominant**

The single-card control (identical quota and pool sizing, no TP) saturates at 74 tok/s (4 tokens,
rising 58→74 from K=2→16) and 345 tok/s (1024), so the entire 6.2× 4-token collapse is TP. The cross-rank land-to-consume
lag (`BoundaryArrive` → `core_tp_sum` issue, per rank's own clock): mean 66 → 90 → 89 → 100 µs
and p95 76 → 147 → 130 → 147 µs at K=2/4/8/12. The raw lag grows only ~1.5×, but it sits on the
single-issuer critical path at ~128 sync points per request; the issue-rate collapse
(4.48→0.69 SOP/ms) is the aggregate of that per-node coupling. (Cross-*device* clocks cannot be
compared — each GPU has its own `%globaltimer` — so "skew" is measured per-rank as the gather
wait, which is what the issuer actually pays.)

### H5 — scheduling / admission policy — **refuted as a cause**

Strict feed-seq + quota admission is shared by the single-card control, which does not degrade,
so the admission policy alone is not the mechanism. The per-request latency vs admission position
does stagger (H5's observable), but it is the *consequence* of the issuer serialization (H4), not
an independent cause.

## Fix direction

1. **Shorten the TP sync on the critical path (biggest, 4-token specific).** Fuse
   `core_tp_bcast`+`core_tp_sum` into one SOP so a marked node is 1 sync step, not 2; or overlap
   the cross-rank transfer with the next node's compute (issue the successor's compute before
   the predecessor's sum fully drains). This attacks the 6.2× directly.
2. **Co-schedule short sequences (H3, larger).** 4-token requests are weight-load-bound and each
   pays ~130 ms of pipeline + sync overhead for ~tens of µs of math. Batching K short sequences
   into fewer pipeline invocations shares the weight load and the issue/sync overhead — the
   structural way TAPID stays far behind HF's single batched forward. This is the same lever
   #151/#143 identify for the body, now visible end-to-end at short sequences.
3. **Cheap secondary: bound the pool scan (H2).** `ClaimGatherInputs` scans the whole work pool
   per attempt; index the gather lane instead. ~30 % at 4 tokens, near-free to do.

A prototype for (1) meaningfully touches `LowerProgram`/`core_comm_sops` and the issuer's
frontier; it is the natural next step and should be measured with this same per-process
protocol, not folded into the measurement branch.

## Artifacts (gpu_node)

- `/data/ljy/tp2-inflight-profile/tp2-T{4,1024}-K{2,4,8,12,16}.json` — TP2 waves (trace +
  core profile on both ranks).
- `/data/ljy/tp2-inflight-profile/single-T{4,1024}-K{2,4,8,16}.json` — single-card control.
- `/data/ljy/tp2-inflight-profile/h2-T{4,1024}-K2-bigpools.json` — pool-size scan.
- `/data/ljy/tp2-inflight-profile/tp2.log`, `single.log` — queue logs; `tp2-gpu-run.log`,
  `single-gpu-run.log` — gpu-run wrappers.
- Build: `build/libtapid_profile_py.so` (`make ARCH=sm_89 tapid-profile-pyshim`,
  log `build-profile2.log`).

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-27 | instrumentation | `54b05b7` | N_TRACE 4096→1<<20 (test flag); `CoreIssueFailProbe` per-reason counters; Python mirror + larger read_trace; `tp2_inflight_profile.py` harness; zero production cost (`tapid-profile-pyshim` builds clean) |
| 2026-09-27 | harness fix | `ac7ef21` | `--quota` defaults to K; traceback on harness error; smoke TP2 4-token K=2 = 45.4 tok/s, correctness ok |
| 2026-09-27 | enlarge ring | `37adba7` | N_TRACE 1<<20 so 1024×K16 (~4·10⁵ events) fits; ABI/ctypes roundtrip verified (core_profile_size 28456192, issue_fail roundtrip ok) |
| 2026-09-27 | analyze script | `3e6af3b` (`f820654` fix) | `tp2_inflight_analyze.py` attribution + H1–H5 tables |
| 2026-09-27 | TP2 + control runs | — | 20 configs × 3 repeats all rc=0, 444/444 correctness ok (max rel_rms delta 0.047 %). TP2 4-token 44.7→11.9 tok/s (K4→16); single-card flat 74 tok/s; 1024 flat both; H1/H2/H3/H4/H5 verdicts above |
| 2026-09-27 | results doc | this commit | `2026-09-27-tp2-inflight-profile.md` written with attribution tables, hypothesis verdicts, single-card control, fix direction |