# K-loop staging + promoter doorbell — plan and A/B protocol

**Date:** 2026-08-23
**Branch:** `perf/issue139-kloop-staging`
**Baseline:** `83830ab` (arm `base`)
**Supersedes:** items 1 and 3 of the ranked plan in
`2026-08-23-post-rework-component-profile.md`, per
`2026-08-23-kill-128-row-tile-padding-results.md`.

---

## Constraint

Every change must compile and behave identically on **sm_80 and sm_89**. `cp.async` /
`__pipeline_memcpy_async` is an Ampere feature (sm_80+) and therefore allowed. FP8
(`__nv_fp8_*`) is sm_89-only and is out of scope.

## Measurement protocol

Non-negotiable, from `scripts/bench/README.md` and the #139 postmortem:

1. **Interleave arms round-robin inside ONE reservation**, rotating order each round
   (`scripts/bench/runint.sh`). Never compare wall-clock across reservations.
2. **Report median AND spread** across rounds, never a bare median.
3. **Divide every per-op body delta by the run's wall ratio before believing it.**
   `body_ns` is wall time inside the body on a shared machine; all ops scale together.
   This is the error that made issue #139 item 1 look like a −14% win when it was 0%.
4. **Check `cuobjdump -res-usage` on every arm.** The change buys memory-level
   parallelism with registers; if `STACK` grows, the arm is paying in local-memory spill
   and the trade has inverted.
5. Keep the full per-arm `run.log`; hard-bound every arm (`ARMTMO`).
6. **64 tokens only** for step-by-step iteration. It is large enough that all 8 warps of a
   tile are live and small enough that the run is ~6 s. The full 4/32/64/1024 sweep and the
   gate suite run **once**, at the end.
7. Correctness (`correctness.ok`, `rel_rms`) is checked on every arm of every run; a fast
   wrong answer is not a result.

Prompt index → tokens: `0 → 4`, `1 → 32`, `2 → 64`. 1024 uses `prompts-1024.json` at index 0.

## Arm ladder

| step | arm | change | files | expected |
|---|---|---|---|---|
| 0 | — | PTX inspection, no GPU | — | **done**: one `ld` / one `st.shared` per staging loop, vs 1024 unrolled `fma` — one load in flight per thread, diagnosis confirmed |
| 1 | `s1u4`, `s1u8` | `StageTile` helper; load-phase/store-phase split on the single-accumulator GEMM bodies | `auxiliary.cuh`, `gemm.cu`, `qkv_proj`, `gdn_input_proj`, `fa_out_proj_accum`, `gdn_out_proj_accum`, `down_accum`, `dense_gemm` | ~46% of body CTA-s at 64 tok |
| 2 | `s2` | same helper on GateUp (`float2` batch: one index feeds `sBg` and `sBu`) and on the Down micro-tile | `expert_ffn.cuh` | + the largest single op (32.5% of body CTA-s) |
| 3 | `s3` | `cp.async` (sm_80+) wherever step 1/2 showed spill or wherever registers are tight | tbd by `-res-usage` | zero register cost for the same MLP |
| 4 | `s4` | pad `sA` row stride to break the 16-way shared-store bank conflict | all staged `sA` | independent of 1–3 |
| 5 | — | full sweep 4/32/64/1024 + single-GPU gate suite, once | — | keep-or-revert decision |
| 6 | `d1` | promoter doorbell | `workers.cu`, `scheduler_daemons.cu` | see below |

Each step's arm is compared against `base` **and** against the previous accepted arm, in the
same reservation, so a step that regresses is caught before it is stacked on.

`TAPID_STAGE_UNROLL` selects the batch depth, so `s1u4` and `s1u8` differ by one `-D`, not by
source. Little's law on this node (~700 ns latency, 96 SMs × 1 persistent CTA × 256 threads)
wants roughly 6 four-byte loads in flight per thread, so 4 and 8 bracket the target.

## Accept / reject rule per step

Accept an arm only if **all** hold:

- median wall at 64 tokens is better than `base` by more than the observed spread;
- the targeted ops' body ratio is **below** the wall ratio (i.e. they moved *more* than the
  machine did) — this is the causal check that step 1 of #139 failed;
- `STACK` did not grow in `-res-usage`;
- `correctness.ok = true` and `rel_rms` matches base for every round.

Otherwise revert that step and carry on to the next; steps 1–4 are independent enough that a
rejection does not block the others.

## Step 6: promoter doorbell

The 64-token profile says the promoter's cost is **not** scanning, CAS contention, or queue
layout: `promotion_scan` is ~0.34 s cumulative, `promotion_cas_failures = 0`,
`promotion_queue_failures = 0`. It is the promoter **sleeping until its next poll** —
`readiness_to_promotion` mean 1.027 ms against a ceiling of exactly 1 ms
(`NANOSLEEP_POLL_MAX_NS`, `config.cuh:241`).

Current flow:

```
worker finishes dependency          workers.cu:245  MarkJobFinished
        ↓                                            (bumps counters, wakes nobody)
JobPromoter still asleep
        ↓  up to ~1 ms                scheduler_daemons.cu:3726  PollBackoffSleep
waiting job promoted
        ↓
worker dequeues next stripe
```

**Shape:** a one-cell doorbell, written by the finisher, consumed by the promoter — the
D5.11 baton pattern already used for grant readiness.

Deliberately **not** an extra device-scope RMW in `MarkJobFinished`: that function already
does five `fetch_or`/`fetch_add`s, and a sixth on a single global cell would serialise all 89
workers on one address — exactly the contention #130 spent its effort removing. Instead the
finisher does a **plain relaxed store of a flag** (no read-modify-write, so concurrent writers
do not contend), and the promoter clears it before its scan. Losing a race just costs one
extra scan, never a missed wake: the promoter clears **before** scanning, so a store landing
during the scan is seen on the next round.

Accept rule: `readiness_to_promotion` mean must fall well below 1 ms, `all-workers-idle` must
fall, and wall must improve — with `promotion_cas_failures` and `promotion_queue_failures`
still 0 (the doorbell must not buy latency by creating contention).

## Gates

Run **once**, at step 5, and again after step 6. **Single-GPU cases only** — every
multi-device gate is skipped so a busy node cannot block the work. Known pre-existing
failures, not caused by this branch: `movement` T3.2d/T3.2e (deterministic) and `coord`
`granter-urgency-serving` (flaky). Any third failure is investigated against `/proc/loadavg`
first, then with `scripts/bench/coordrep.sh`.
