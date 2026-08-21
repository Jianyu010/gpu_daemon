# Idle-poll backoff — measurements

Two experiments. #130 asked whether backoff helps at all (workers only, 256 us
ceiling). #134 asks what it is worth once the policy is runtime-wide with a 1 ms
saturating ceiling, and how it interacts with the worker count.

---

## Experiment 1 (#130) — does backoff help?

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


---

## Experiment 2 (#134) — runtime-wide policy, and the worker-count interaction

**Commit**: `27c11fa` **Node**: gpu_node, 1× L20X (sm_89), GPU 6
**Workload**: identical to experiment 1 (Qwen3.6-27B real BF16, 4-token prefill, production
lib `--profile-mode off`)

Four arms, same commit, differing only in `N_WORKERS_PER_DEVICE` and
`NANOSLEEP_POLL_MAX_NS`. 88 = 96 SMs − 8 daemon CTAs, i.e. exactly one CTA per SM with no
oversubscription. Built unreserved; four distinct md5s. All twelve harness invocations
**interleaved inside one reservation**, with the arm **order rotated each round** so no arm
sits permanently at the same point on the machine's load ramp. 3 rounds × 3 repeats = 9
samples/arm. Load fell 167 → 111 (224 cores) over the run.

`off` = flat 64 ns, the tree's behaviour before #130.

### Wall-clock (seconds)

| arm | n | min | median | max | spread |
|---|---:|---:|---:|---:|---:|
| `w88_on` | 9 | 5.59 | **6.07** | 6.19 | 1.11× |
| `w16_on` | 9 | 6.10 | **6.17** | 6.34 | 1.04× |
| `w16_off` | 9 | 8.74 | **9.44** | 21.74 | 2.49× |
| `w88_off` | 9 | 24.51 | **26.05** | 31.00 | 1.26× |

### Contrasts

| | median | Δ |
|---|---|---:|
| 88w: flat → backoff | 26.05 → 6.07 | **−76.7% (4.29×)** |
| 16w: flat → backoff | 9.44 → 6.17 | −34.7% (1.53×) |
| flat: 88w → 16w | 26.05 → 9.44 | −63.8% (2.76×) |
| **backoff: 88w → 16w** | 6.07 → 6.17 | **+1.6%** |

Per-round medians, showing the ordering is stable across the load ramp:

| round | w88_on | w16_on | w16_off | w88_off |
|---|---:|---:|---:|---:|
| r1 | 6.07 | 6.12 | 21.63 | 28.01 |
| r2 | 6.04 | 6.17 | 8.78 | 26.02 |
| r3 | 5.99 | 6.28 | 9.44 | 25.43 |

### The result

**Backoff removes the worker count as a performance lever.**

Under flat polling, cutting 88 workers to 16 is worth 2.76× — which is why the worker sweep
looked like the answer. Under backoff that same cut is worth **−1.6%**: 88 workers and 16
workers land on top of each other, and 88 is marginally the faster of the two. The 2.76×
was never about having too many workers; it was about 88 idle CTAs each issuing six
device-scope loads every 64 ns. Fix the polling and the CTAs cost nothing to keep.

That matters beyond this number. Worker CTAs no longer have to be spent to buy back
bandwidth, so the full 88 stay available for when the WaitList snapshot work (#130 §
inventory) makes compute parallelism worth having again.

Every backoff sample beats every flat sample in the matching worker count, and
`w88_on`'s slowest run (6.19) is faster than `w16_off`'s fastest (8.74). `w88_on` and
`w16_on` overlap heavily — which is the finding, not a failure to separate them.

### Correctness

`rel_rms = 0.0039056545808742456` in **all 36 runs**, across all four arms, identical to
full printed precision and to the value recorded at `3bfc42a`. Bit-identical output.

### Caveats

- **`metadata.workers` in these JSONs is not evidence of anything.** It reads
  `layout.n_workers if layout else BASELINE_WORKERS`, and `core_profile_layout` is null in a
  production (`--profile-mode off`) library — so every row reports the hardcoded 90
  regardless of the arm. What proves the arms differ is the four distinct md5s, the build
  log, and the fact that the two `off` arms produce 26.05 vs 9.44. Worth fixing in the
  harness before someone reads that field as a measurement.
- **`w16_off` has 2.49× spread** — r1 median 21.63 against r2/r3 at 8.78/9.44. Load was
  highest during r1 (179), but `w88_off` at comparable load moved only 12%, so load does not
  explain it on its own. Unexplained; recorded rather than smoothed over. It does not affect
  any conclusion above — every `w16_off` sample is slower than every backoff sample either way.
- The `off` arms are flat **64 ns**, the correct control for "does backoff help". They are
  not the team's separately-reported 20-worker/64 ms configuration, so this run still does
  not directly rank backoff against a long flat delay. Note that `__nanosleep` clamps long
  sleeps in hardware, so such an arm would not actually be sleeping 64 ms.
