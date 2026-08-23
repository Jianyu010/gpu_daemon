# Issue #136 WaitList scan — rework results

**Date:** 2026-08-23
**Branch:** `fix/issue136-scan-rework` (off `codex/issue136-waitlist-scan` @ `02ebe7d`)
**Node:** gpu_node, NVIDIA L20X, `sm_89`, CUDA 13.0. All CUDA work through `gpu run`.
**Model:** Qwen3.6-27B, revision `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`.

## What this document is

The landed #136 (`02ebe7d`) reported +3.74% / +5.45% / −7.09% at 4/32/64 tokens and a
1024-token run that never produced a report. This is the rework: four fixes, each
committed separately, plus the measurement protocol needed to read them.

**Headline: the rework is a liveness fix, not a throughput fix.** It restores 1024-token
prefill from *hangs every time* to *parity with the #135 baseline*. It does not measurably
change 32-token prefill, and neither did the version it replaces.

## The four fixes

| # | Commit | Defect |
|---|---|---|
| 1 | `1d70d70` | `PrepareWaitListSnapshot` gated snapshot validity on `snapshot->tail == wl->tail`. Any enqueue during the (long) fill voided the round; the resulting zero-promoted result is the signal #134's backoff reads as "idle", so the promoter slept toward 1 ms exactly while JobIssuer was stamping. |
| 2 | `df7da19` | `LoadWaitKey` used `atomicCAS(addr, 0, 0)` — a write-mode 64-bit L2 RMW — as a load, and `StoreWaitKey` used `atomicExch`. ~600 L2 atomic transactions per round in a change meant to *reduce* HBM traffic. Replaced with `cuda::atomic_ref` acquire/release. |
| 3 | `91b4309` | `wl->snapshot_keys` was an 8 KB per-ScoreBoard mirror refilled every round — and it lives in **HBM**, not SMEM (it never fit the persistent launch budget the design assumed). So the "snapshot" was an HBM→HBM round trip that added a write of the same size the reader had to load anyway. Deleted; `keys[]` is read live. |
| 4 | `50ae29f` | The production `#else` `JobPromoter` was **deleted**, so both builds ran the block-uniform barrier variant that #127 had already measured at ~15% of end-to-end prefill. Restored. Production keeps #136's occupancy bitmap and WaitKey prefilter, which need no shared state; the live check is factored into `StageDependencySatisfied` so the Job form and the WaitKey form cannot drift. |

`ee19503` additionally wires `waitlist-snapshot-contracts` and
`test-issue136-waitlist-source-contracts` into `scripts/run_gates.sh` — both landed as
standalone targets the sweep never referenced — and normalises the gate's summary line to
the `N passed, M failed` shape `parse_gate` recognises.

## Measurement protocol, and why the first attempt was thrown away

Single-arm sequential runs were **not separable from node noise**. Same libraries, same
day, two reservations 20 minutes apart:

| arm | reservation A | reservation B | change |
|---|---:|---:|---|
| base134 | 5.7455 | 6.5371 | +13.8% |
| fix2 | 6.2661 | 5.7149 | −8.8% |

The two arms swapped rank. Intra-invocation spread was only 1%, which makes the numbers
look far more trustworthy than they are — it measures one process under one CPU-scheduling
regime, not the variance that matters. External tenant load ranged from 7 to 116 over the
session (issue #65). Everything below uses the protocol #136 itself specified and the
first attempt did not follow: **arms interleaved round-robin inside one reservation**, with
per-arm hard timeouts so a wedged arm is recorded rather than stalling the sweep.

## 32-token prefill — no arm is measurable

Interleaved, 3 rounds, one reservation, loadavg 10–83.

| arm | median (s) | min | max | spread | correct |
|---|---:|---:|---:|---:|---|
| anchor (#136 as landed) | 5.8525 | 5.4656 | 6.5975 | 19.3% | yes |
| base134 (PR #135) | 6.0652 | 5.8685 | 6.2167 | 5.7% | yes |
| fix2 | 5.9416 | 5.5796 | 5.9420 | 6.1% | yes |
| fix4 (full rework) | 6.2335 | 6.1692 | 6.7154 | 8.8% | yes |

Between-arm spread is 6.5%; within-arm spread is 6–19%. **Nothing here is resolvable.**

This is the expected result, not a disappointment. JobPromoter is one CTA on one SM of 96.
Its pre-#136 scan was 32 KB per ScoreBoard per round; under #135's 1 ms saturating backoff
that is on the order of 0.06% of L20X HBM bandwidth. A change to its per-round byte count
cannot move end-to-end prefill by 5% in either direction — which also means the original
report's +5.45% and −7.09% were reading node drift, not the code.

`rel_rms` was `0.003859081` for every arm and every repeat.

## 4-token and 64-token prefill

Same protocol, interleaved, 3 rounds each, one reservation per token count.

**4 tokens** — all three arms land within 0.6% of each other, against 6–12% spread:

| arm | median (s) | min | max | spread |
|---|---:|---:|---:|---:|
| anchor (#136 as landed) | 5.5621 | 5.0703 | 5.7457 | 12.1% |
| base134 (PR #135) | 5.5863 | 5.4646 | 5.8191 | 6.3% |
| fix4 (full rework) | 5.5979 | 5.4952 | 5.8170 | 5.7% |

**64 tokens** — the rework's median is 10.5% below baseline, but `base134`'s own range
(6.4024–7.1931) contains `fix4`'s entire range, so the arms are **not separated**. Reported
as suggestive, not as a win:

| arm | median (s) | min | max | spread |
|---|---:|---:|---:|---:|
| fix4 (full rework) | 6.3656 | 6.3465 | 6.4382 | 1.4% |
| anchor (#136 as landed) | 6.6726 | 6.4865 | 6.7451 | 3.9% |
| base134 (PR #135) | 7.1114 | 6.4024 | 7.1931 | 11.1% |

Note this is the same token count where the landed #136 claimed −7.09%. Here the landed
candidate sits *between* baseline and rework with overlapping ranges — consistent with that
figure having been drift.

### Numerics

`rel_rms` is identical across every arm at every token count, so the rework is numerically
indistinguishable from both the baseline and the landed candidate:

| tokens | `rel_rms` (all arms) |
|---:|---|
| 4 | `0.003905655` |
| 32 | `0.003859081` |
| 64 | `0.004228615` |
| 1024 | `0.01922715` |

## 1024-token prefill — the result that matters

Interleaved, 2 rounds, 900 s hard bound per arm.

| arm | round 0 | round 1 | verdict |
|---|---|---|---|
| base134 (PR #135) | 59.6536 s | 58.6469 s | **2/2 complete**, median 59.150 |
| anchor (#136 as landed) | killed at 900 s | killed at 900 s | **0/2 — hang** |
| fix2 (Fix 1 + Fix 2) | killed at 900 s | killed at 900 s | **0/2 — still hangs** |
| fix4 (full rework) | 58.9001 s | 59.6206 s | **2/2 complete**, median 59.260 |

- The reported 1024 hang **reproduces deterministically** and is not a timeout artefact:
  the wedged arms never print a warmup line at all, while healthy arms finish the whole
  warmup + repeat in ~180 s including checkpoint load.
- The rework restores 1024 at **parity**: +0.19% against baseline, inside the 1.2–1.7%
  spread. `correct=true`, `rel_rms 0.01922715`, identical between baseline and rework.
- **Fixes 1–3 do not cure it, individually or cumulatively.** A follow-up run pinned this:

  | arm | round 0 | round 1 | verdict |
  |---|---|---|---|
  | base134 | 58.6079 s | 57.3928 s | 2/2 complete, median 58.000 |
  | fix3 (Fix 1 + Fix 2 + Fix 3) | killed at 900 s | killed at 900 s | **0/2 — hang** |

  So **Fix 4 is necessary and sufficient** among the four. The idle-backoff coupling in
  Fix 1, the atomic-RMW-as-load in Fix 2 and the HBM mirror in Fix 3 are all real defects
  and all worth removing, but none of them is the wedge.

### The wedge is the snapshot promoter itself

The cleanest possible control, because it varies exactly one thing. Same commit, same
prompt, same reference, `--profile-mode off` for both:

| build from `ee19503` | JobPromoter | 1024-token |
|---|---|---|
| production (`libtapid_py.so`) | barrier-free, live prefilter | **62.4443 s, correct** |
| profile (`libtapid_profile_py.so`) | block-uniform shared snapshot | **killed at 900 s** |

The only difference between those two binaries in this path is which `JobPromoter` the
`#ifdef` selects. That localises the defect to the block-uniform shared-snapshot promoter
introduced by #136 — not to the sidecars, the bitmap, or the direct-index enqueue, all of
which the production build still uses.

The wedged logs stop immediately after `MoveOut thread started`, with **no**
`DAEMON ENQUEUE FAILURE` printed, so the first prefill request never completes and no job is
being rejected — the promoter simply never drains the WaitList. The exact mechanism inside
the snapshot promoter is **not yet isolated**; the candidates are the per-stage
re-snapshot-and-rescan loop (only one `WaitCounterPlane` is materialised at a time, so the
full 1024-slot scan repeats once per distinct prev-stage) and the round-stale occupancy and
key hints being used where the production path now reads live state.

> **Consequence for profiling: the profile build cannot run 1024 tokens.** Any per-SOP or
> core-profile capture at 1024 is blocked until the profile `JobPromoter` gets the same
> treatment. Captures at 4/32/64 are unaffected.
>
> *Resolved by `37ca4d7` — see below.*

## Fix 5 (`37ca4d7`): one promoter, and the snapshot deleted

The finding above is really a measurement-validity bug: profiling `JobPromoter` was
profiling a **structurally different** `JobPromoter`. The split existed for one reason, and
it is a cascade rather than a choice:

> the probe accumulates into a `__shared__ CorePromotionProbe` (a per-thread probe cannot
> take atomics — CUDA has no atomics on local memory) → shared accumulation needs
> `__syncthreads()` to publish → every barrier must be reached by all 256 threads → but this
> loop's `continue` on `in_use` is per-thread → so the loop must go block-uniform.

"Add timers" therefore became "different loop shape", which #127 measured at ~15% of prefill
and #136 shipped into production.

Cut at the root: `CoreSbwAtomicAccumulatePromotion` flushes a **thread-local** probe straight
into `CoreSbwProfile` with device atomics, once per round. No shared state → no barriers → no
block-uniform predicates → `PromoteReadyWaitingJobs` and `JobPromoter` are each **one body
that both builds compile**. There is deliberately no warp shuffle in the flush: threads leave
the poll loop independently, so a full-mask `__shfl_down_sync` there would be unsound.

Two probe semantics shift, both for the better: `slots_scanned` is counted per actual visit
instead of seeded as `wl->capacity` by thread 0 (the seed only existed because the probe was
shared), and `promotion_scan` is timed by thread 0 over its own pass per active ScoreBoard.

With production already snapshot-free, that left the snapshot dead in both builds, so it is
gone: `WaitListScanSnapshot`, `WaitCounterPlane`, `ReadyFromSnapshot`,
`ReadyFromWaitListSnapshot`, `WaitListSnapshotStageValid`, `WAITLIST_STAGE_MASK_WORDS`,
`PrepareWaitListSnapshot`, `SnapshotWaitCounterPlane`, `JobWaitingList::snapshot_counter`,
and a now-unused `ScoreBoard` forward declaration. What survives is what `JobPromoter`
actually reads — the 8 B `WaitKey`, the 128 B occupancy bitmap, and the direct-index enqueue
claim, all consumed live.

### 1024 tokens, both builds

Interleaved, 2 rounds, 900 s bound. All `correct=true`, `rel_rms 0.01922715` for every arm.

| arm | median (s) | min | max | spread |
|---|---:|---:|---:|---:|
| base134 (PR #135) | 58.1106 | 57.8250 | 58.3963 | 1.0% |
| **merge — production build** | **56.4403** | 55.8285 | 57.0521 | 2.2% |
| **merge — profile build** | **58.2078** | 57.7994 | 58.6163 | 1.4% |

The profile build went from **hangs every time** to completing, and now sits **+3.1%** off
production — probe overhead, which is what a profile build is supposed to cost. Per-SOP and
core-profile capture at 1024 tokens is unblocked.

### Gate follow-through

`waitlist_snapshot_contracts` is renamed `waitlist_sidecar_contracts` — it no longer covers a
snapshot. Its two snapshot-only cases are replaced by the invariant the live prefilter now
rests on: `WaitKey` packing must be lossless across **every** declared dependency value, not
just at the maximum, because a truncated field makes the prefilter *stricter* than
`IsWaitingJobReady` and loses a promotion rather than wasting a CAS. 7/7 pass.

The source contract now pins the rework invariants directly: exactly one `JobPromoter` body
and one `PromoteReadyWaitingJobs` body; the promoter holds no `__shared__` state and no
`__syncthreads()`; the probe is thread-local (atomics on it would be the #128 bug); every
deleted snapshot symbol stays deleted (comment lines stripped before the check, so the
narration above does not self-trip); and `StageDependencySatisfied` remains the single live
readiness body behind both `IsWaitingJobReady` and `IsWaitKeyReady`.

## The hang is not confined to 1024 tokens

During the first interleaved sweep, the `fix2` arm **wedged at 32 tokens**: 48 minutes on a
~75 s run, GPU pinned at 100%, no report. `py-spy` put the host in
`tapid/bench/session.py:284 fetch` — the harness was waiting on the device, so the device
job graph was stuck, not the client. The same arm completed 32 tokens cleanly eight other
times, so the pre-Fix-3/4 code is **intermittently** wedge-prone at small token counts and
**deterministically** wedge-prone at 1024. That reframes the earlier 4/32/64 "green" runs:
they were sampling a race, which is also the most likely explanation for the landed
candidate's 19.3% spread at 32 tokens versus base134's 5.7%.

## Gates

Full sweep on the rework branch (`ee19503`), `sm_89`, 4 GPUs, loadavg 29.5,
`scripts/run_gates.sh --no-build`.

**18 of 19 runtime gates PASS, all 12 source-contract gates PASS.**

```
 datablock          PASS  18 passed, 0 failed        pipeline    PASS  40 passed, 0 failed
 workerop           PASS   5 passed, 0 failed        sop         PASS  36 passed, 0 failed
 waitlist_snapshot  PASS   9 passed, 0 failed        sop_unsup.  PASS  36 passed, 0 failed
 expert_ffn         PASS  max err within tol         runtime_api PASS  23 passed, 0 failed
 model_format       PASS   4 passed, 0 failed        denseweight PASS  19 passed, 0 failed
 sdk_layer_shape    PASS  14 passed, 0 failed        sop_gate    PASS   8 passed, 0 failed
 sdk_workerop       PASS   6 passed, 0 failed        wheel       PASS  23/0/0
 sdk_sop            PASS   8 passed, 0 failed        movement    FAIL  23/2/1
 sdk_coord          PASS   9 passed, 0 failed        step6p5     PASS  31 passed, 0 failed
                                                     coord       PASS  15 cases
```

`waitlist_snapshot 9/9` and `test-issue136-waitlist-source-contracts` are running here for
the first time — before `ee19503` the sweep did not reference either target, so #136's own
gate had never executed in a sweep.

### movement 23/2/1 is pre-existing, not this branch

#### coord `granter-urgency-serving` is a pre-existing flake

The post-merge sweep showed `coord` FAIL on `granter-urgency-serving`
("layer 0 (FaultControl) claimed before layer 2 (Background) despite higher slot"), which the
pre-merge sweep had passed. Same control as for `movement` — build both trees, alternate in
one reservation:

| round | `ee19503` (pre-merge) | `37ca4d7` (merged) |
|---|---|---|
| 1 | **FAIL** granter-urgency-serving | pass 15/15 |
| 2 | pass 15/15 | pass 15/15 |
| 3 | pass 15/15 | pass 15/15 |
| 4 | **FAIL** granter-urgency-serving | pass 15/15 |

Across every run this session: pre-merge 2 failures in 4, merged 3 failures in 8. Flaky on
**both** trees at a statistically indistinguishable rate, so the single-shot sweep result was
sampling, not a regression. Unlike `movement` this one is intermittent, and it is new since
the 12/12 era recorded for #48 — it wants its own issue.

#### movement

`movement` fails `T3.2d` (fast sequence's cohort emits before the slow sequence's) and
`T3.2e` (mixed sink: same combine window, fast emit precedes slow arrival). Because Fix 4
changes promotion cadence, this needed a control rather than an assumption. Both gates were
built from their own trees and alternated inside one reservation:

| round | `15cb9b7` (PR #135 baseline) | rework |
|---|---|---|
| 1 | 23/2/1 — T3.2d, T3.2e | 23/2/1 — T3.2d, T3.2e |
| 2 | 23/2/1 — T3.2d, T3.2e | 23/2/1 — T3.2d, T3.2e |
| 3 | 23/2/1 — T3.2d, T3.2e | 23/2/1 — T3.2d, T3.2e |

Identical, and **deterministic** — 3/3 on both arms, not a load flake. These are the two
cases #64 recalibrated rotation-aware at `916d8b0` (then 25/0/1). They regressed somewhere
on `vllm_qwen3-6-27B_dev` between that recalibration and PR #135, and want their own issue;
nothing in #136 or this rework touches them.

## Reproduction

```bash
# build one library per arm, unreserved
scripts/bench/buildlib.sh <tag> <commit>

# interleaved A/B, per-arm hard timeout, full per-arm logs
ARMTMO=420 scripts/bench/runint.sh <group> <prompt-idx> <rounds> \
  base134=<lib> anchor=<lib> fix4=<lib>

# 1024 uses the same runner with the larger prompt/reference set
PROMPTS=$TAPID_ARTIFACTS/prompts-1024.json REFDIR=$TAPID_ARTIFACTS/reference-1024 \
  ARMTMO=900 scripts/bench/runint.sh tok1024 0 2 <arms...>
```

The harness is tracked in `scripts/bench/` (see its README for the protocol and the
machine-path overrides); the captured artifacts it consumes are not.

Artifacts live in the ignored `/data/ljy/issue136-rework-bench/` tree on gpu_node; every
arm keeps its full `run.log` beside its JSON report.

## What is still open

- **The profile build still wedges at 1024.** Same defect, and the fix has the same shape:
  drop the shared snapshot from the profile `JobPromoter` too and keep barriers only for the
  `CorePromotionProbe` accumulation. Until then, profiling is capped at 64 tokens.
- **The mechanism inside the snapshot promoter is not isolated**, only localised to it.
  Worth device-side instrumentation before anyone tries to revive that structure.
- **The original premise remains dead.** #122's evidence for JobPromoter being the
  bottleneck was `waitlist-nonempty idle +19%` and `readiness_to_promotion +72%` — latency
  metrics — and #136 optimised bytes. The remaining JobPromoter cost after #135 is wake
  latency (up to 1 ms per dependency-satisfaction event, ×129 steps × stages). The payload
  is a doorbell that resets the promoter's backoff from `MarkJobFinished`, not a cheaper
  sweep. Re-profile on the #135 baseline before designing it.
- **Wall-clock on this node is only comparable inside one reservation, and only when
  interleaved.** Any future #136-scale claim needs the interleaved protocol and a reported
  spread, or it is measuring tenants.
