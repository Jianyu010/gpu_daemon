# Issue #130 — worker idle-poll backoff: A/B result

**Commit**: `cf44158` (branch `perf/issue130-poll-backoff`)
**Node**: gpu_node, 1× L20X (sm_89), GPU 7, CUDA 13.0
**Workload**: Qwen3.6-27B real BF16 weights, 4-token single prompt, 129-step pipeline,
production lib (`--profile-mode off`), `N_WORKERS_PER_DEVICE = 89`
**Harness**: `qwen36_prefill_core_profile.py --warmups 1 --repeats 3`,
reference `golden/real/issue122-core-profile/reference` with
`golden/real/issue122-core-profile-prompts.json`

## Method

Both arms are the **same commit**; the libs differ only in `NANOSLEEP_POLL_MAX_NS`
(262144 = backoff on, `NANOSLEEP_POLL_DELAY_NS` = backoff off, i.e. the flat 64 ns poll
the tree had before this change). Built unreserved.

Arms were **interleaved** — ON, OFF, ON, OFF, ON, OFF — inside **one** reservation.
gpu_node wall-clock is only comparable within a reservation (#129 measurement note), and
interleaving also absorbs load drift across the run. 3 rounds × 3 repeats = 9 samples/arm.

Machine load rose from 136 to 159 (224 cores) over the run — above the 115 that blocked an
earlier gate. That inflates variance; it is the reason for interleaving and for reporting
medians and the full spread rather than a single number.

## Wall-clock (seconds, 4-token prefill)

| arm | n | min | median | max |
|---|---:|---:|---:|---:|
| backoff ON (64 ns → ×4 → 256 µs) | 9 | 8.19 | **12.78** | 14.26 |
| backoff OFF (flat 64 ns) | 9 | 24.02 | **26.01** | 30.95 |

**Median 26.01 → 12.78 s = −50.9% (2.03×).**

Per round, paired inside the same load window:

| round | OFF | ON | Δ |
|---|---:|---:|---:|
| r1 | 29.70 | 12.78 | −57.0% (2.32×) |
| r2 | 25.05 | 8.23 | −67.1% (3.04×) |
| r3 | 26.01 | 14.22 | −45.3% (1.83×) |

The result does not rest on the medians: **every ON sample is faster than every OFF
sample** (max ON 14.26 < min OFF 24.02). Complete separation across 9 vs 9, with the arms
interleaved — the effect is larger than the load noise it is measured through.

## Correctness

`rel_rms = 0.0039056545808742456` in **all 18 runs**, identical to full printed precision
across both arms, and identical to the value recorded at `3bfc42a`
(`golden/real/issue127-verify/tok0004`). Output is bit-identical; backoff changes when a
worker looks for work, never what it computes.

## What this does NOT show

- **It is measured against the tree default (flat 64 ns), not against the team's tuned
  config.** The team separately reports ~5 s from 20 workers + a 64 ms flat poll. 12.78 s
  at 89 workers is **not** better than that. This A/B isolates one variable; it does not
  crown a configuration.
- The open question is the 2×2: {89, 20} workers × {backoff, flat 64 ms}. If backoff at 20
  workers matches or beats 5 s, backoff is strictly better than a long flat delay. If
  backoff lets 89 workers stay competitive, the worker count does not have to be spent to
  buy back bandwidth — which matters once the WaitList snapshot work makes compute
  parallelism worth having again.
- One caution for reading the 64 ms arm: `__nanosleep` durations are approximate and long
  sleeps are clamped in hardware, so a nominal 64 ms is very unlikely to be sleeping 64 ms.
  Whatever that arm is doing, its number is not the number on the knob.

## Scope

Workers only. JobPromoter is excluded on purpose; the reason is recorded at its definition
in `src/scheduler_daemons.cu` — the decision there must be block-uniform, which needs the
`__shared__` + `__syncthreads()` structure #127 measured at ~15% of end-to-end prefill, and
its cost is transactions per WaitList scan rather than poll cadence.
