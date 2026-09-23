# Issue #172 issuer source handoff doorbell — results: REFUTED

**Date:** 2026-09-21
**Branch:** `codex/issue-172-issuer-handoff` (PR #181), base `codex/issue-172-non-gemm-tiling` (PR #180)
**Node:** gpu_node, 1× L20X `sm_89`
**Plan:** [`2026-09-20-issue172-prefill-optimization-stack-design.md`](2026-09-20-issue172-prefill-optimization-stack-design.md) PR 3
**Outcome:** the PR is closed without merging. The target metric did not move, and the
mechanism it proposed was never measured.

---

## 1. The change

`DaemonStatus` (`include/core/shared/auxiliary.cuh`) gains a device-scope atomic
`source_epoch`, `cuda::atomic<uint64_t, cuda::thread_scope_device>`, initialised to 0 with the
status allocation. `CleanupTail` (`src/core/device_side/daemon/scheduler_daemons.cu`)
`fetch_add`s it (`memory_order_release`) once, after the loop that writes every local
continuation block `B_READY`, guarded by `ready_n > 0 && d_config.ds != nullptr`.

`FetchHighestPcReady` keeps the full highest-PC candidate scan but wraps it in a small gate
(`observed_source_epoch` / `fallback_polls` / `scan_pending`):

- first use, or an epoch change, forces a scan;
- an unchanged epoch performs only the doorbell load and `continue`s, unless
  `fallback_polls` reaches `kSourceEpochFallbackPolls = 64`, which forces a scan and resets
  the counter;
- a stale-positive that fails the authoritative claim sets `scan_pending = true` so the
  next poll re-scans.

Everything that decides *which* job to issue is untouched: highest-PC selection, the gather
readiness check (`FetchCandidateReady`), the authoritative claim (`TryClaimReadyBlock`), the
stale-positive exclusion (Fix 6), the terminal-mirror reconciliation (Fix 2b), and the #34
combine-window "return to the issuer" exit. The gate only decides *when* the scan runs.

## 2. The hypothesis

PR #180's 4-token aggregate profile reported a median `last_job_to_park_publish_ns` of
24,128 and `ready_to_next_issue_ns` of 76,608, with `source_poll_misses == 0`. Summed over
~130 SOPs per request the stamp+gap path is about 16% of 4-token wall time (issue #172
step 4). The hypothesis was that `FetchHighestPcReady` was burning that gap on repeated full
scans of the terminal and work pools, and that gating the scans behind a publish-time
doorbell would recover it.

## 3. The target metric did not move

Medians over the four aggregate repeats, PR #180 → PR #181, from the PR's own evidence doc:

| tokens | last job → park | park → next issue | last job → next issue | wall |
|---:|---:|---:|---:|---:|
| 4 | 24,216 → 24,240 | 76,368 → **78,272** | 100,448 → 101,856 | 0.129162 → 0.129164 s |
| 32 | 24,360 → 24,352 | 81,456 → 80,896 | 105,840 → 105,552 | 0.416171 → 0.416488 s |
| 64 | 24,256 → 24,272 | 87,664 → 87,368 | 111,816 → 112,128 | 0.752368 → 0.753754 s |

The metric the change existed to shrink — `park -> next issue` — went **up** at 4 tokens,
from 76,368 to 78,272 ns, by 1,904 ns (+2.5%). At 32 and 64 tokens it is essentially flat.

An independent interleaved A/B on production (non-profile) builds, n=4, median wall seconds
on gpu_node, PR #181 against PR #180 immediately beneath it, run on **both** the original
base and after rebasing the whole stack onto `dev a349311` (PR #178 merged):

| base | 4 tok | 32 tok | 64 tok | 1024 tok |
|---|---:|---:|---:|---:|
| old base `0f5f1d5` | +0.67% | +0.25% | +0.31% | +0.26% |
| new base `a349311` | +0.24% | −0.22% | −0.03% | +0.22% |

Run-to-run spread within a cell was of the same order, so every one of these is inside noise.
Wall time does not move on two independent bases, and `rel_rms` stayed bit-identical
throughout — the change is numerically inert, as designed.

**Conclusion 1:** the target metric did not move. `park -> next issue` at 4 tokens went up,
and wall time is inside noise at every token count on two independent bases.

## 4. The mechanism was never measured

The claim attached to this change is that it "removes redundant full-pool scans". Nothing in
the instrumented build counts scans, so the claim rests on nothing. The one proxy that
exists — total issuer `source_poll` time — did not fall. In the 4-token aggregate repeat 0,
`source_poll` went from 110,375,648 ns on PR #180 to 110,606,496 ns on PR #181, a +0.21%
increase.

So there is no evidence the change does the thing it was built to do, independent of whether
that thing would have helped. The doorbell splits the fetch loop into a cheap load and an
occasional full scan, but whether scans actually became rarer, and whether that hourly scan
traffic was ever the source of the gap in the first place, is unmeasured.

**Conclusion 2:** the mechanism was never measured at all. The PR claims it removes redundant
full-pool scans, but nothing counts scans, and the only proxy — total `source_poll` time —
did not fall.

## 5. Secondary finding: the doorbell stretches the #164 Fix 2b cadence

`g_fetch_reconcile_round` is incremented only on the scan branch, and Fix 2b's authoritative
terminal-mirror reconciliation fires on every 256th increment (`(...++ & 0xFFu) == 0u`). In
the base loop every poll was a scan, so the round counter — and therefore Fix 2b — advanced
every poll. With the doorbell in front of it, the counter advances only when a scan happens,
and scans are spaced by the epoch change or by up to 64 fallback polls of doorbell-only
loads.

Gating scans behind the doorbell therefore stretches the authoritative terminal-mirror
reconciliation by roughly the fallback factor in wall-clock terms. Fix 2b exists to recover a
lost host→device mirror DMA (a stale-negative mirror wedges the issuer permanently), so this
is a real, if small, change to a correctness backstop rather than to a scheduling hint.

The fetch loop is a zero-delay spin and the absolute stretch is bounded by the loop's issue
rate, so the added delay stays small and this is very unlikely to bite in practice. But the
PR does not mention the interaction at all — a load-bearing reconciliation cadence was
quietly slowed by a change presented as performance-only.

## 6. Prior art: the same failure mode twice

This is the second doorbell. The
[2026-08-24 K-loop staging + promoter doorbell result](2026-08-24-kloop-staging-and-doorbell-results.md)
ran three promoter-wake mechanisms (d1 wake-on-`n_jobs_finished`, d2 16 µs ceiling, d3 sliced
sleep) and every one of them moved its intermediate latency metric — `readiness_to_promotion`
fell 20%, 60%, and 22% respectively — and **none of them reached wall clock**. d2 even halved
all-workers-idle and still made wall worse, because a wake doesn't promote anything until the
promoter's scan runs.

This result is the next step down the same track. The 2026-08-24 arms at least moved their
target metric and only failed to convert it; this one failed one stage earlier. Its target
metric did not move at all — `park -> next issue` went up at 4 tokens — and the mechanism it
was built to deliver ("fewer full scans") was never counted. Both documents record the same
underlying rule, stated plainly in the earlier one: *a metric parked at a suspicious value is
not thereby the constraint*. And both sit on the same side of the finding the earlier doc
closed with — the lever that actually moves wall is raising the number of concurrently-ready
jobs, not making any existing scheduler participant faster or quieter.

## 7. What would change the verdict

The hypothesis was upstream of the evidence. Two numbers would have made it testable:

1. **A counter of full scans performed per issue** — a `g_fetch_full_scans` device counter
   incremented at the top of the scan block would show directly whether the doorbell removed
   scans and by how much.
2. **A breakdown of `source_poll` into scan versus doorbell-load** — timer regions around the
   `FetchCandidateReady`/claim sweep and around the `source_epoch.load` alone, so the effect
   of the gate is visible in the profile instead of folded into one opaque `source_poll`
   total.

A future attempt should start from those two measurements and only then decide whether
`FetchHighestPcReady`'s full scan is actually the cost in the gap — rather than assume it
from `source_poll_misses == 0` and a gap that happens to sit in the issuer phase.

## 8. Disposition

- PR #181 (`perf(issue172): add issuer source handoff doorbell`) is closed without merging,
  and this document is the recorded refutation, following the repository convention that a
  null result is written up rather than silently dropped.
- The `source_epoch` doorbell is not pursued further. If the issuer-scan question is
  revisited, it starts from §7's instrumentation.