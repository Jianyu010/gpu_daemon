# TP2 K=16: what the JobIssuer waits on (issue #187 follow-up)

Branch `claude/tp-k16-wait` (base `claude/tp-rank-order` @ `e783803`). CPU-only trace
analysis — no GPU runs. Inputs are READ-ONLY traces: `/data/ljy/tpsb-k1/prof-tp2-T{1,4}.json`
(K=1, full event set) and `/data/ljy/tpsb-order/tp2-T4-K{2,4,8,16}-p{0,1,2}-prof.json`
(K=2..16, `Issue/BudgetAdmit/BoundaryLeave/BoundaryArrive` only). Analysis:
`scripts/benchmark/tp2_wait_attribution.py` (runs with plain `python3`, evidence dir
`/data/ljy/tpsb-k16wait/`).

## TL;DR

The K=16 own-partial→sum-issue heavy tail is **not** a per-sum transfer stall and **not** a
priority choice (both already refuted). It is an **admission convoy**: the single
JobIssuer admits a *new* request (pc=0) only when it has nothing higher-pc ready, so the two
ranks diverge at admission — rank 0 admits requests 3..15 back-to-back within ~111 ms while
rank 1 admits them one-at-a-time every ~300–500 ms, the last request ~5.1 s in. rank 0 then
races up to **5 s ahead** of rank 1, and rank 0's first-node sums wait seconds for rank 1's
late partials. Both issuers are simultaneously idle (in `source_poll`) **99.1 % of the time**
— a mutual-wait: each is waiting for the other's bcast partial, and neither has work.

## 1. Per-rank clock offset (Task 1)

Each GPU's `%globaltimer` starts at process/context launch, so the cross-rank offset is
**per-file**, not a hardware constant. We estimate it from matched cross-device events (both
directions) and confirm it is stable *within* a file to ~2 µs but differs *across* files by
milliseconds.

Primary estimator (the task's method): for every remote `BoundaryArrive` on rank r (src =
partner p, pc = sum pc), the partner's bcast `LastJobEnd` at (batch, pc−1) must precede it.
Take the minimum of `arrive_local − partner_lastjob` over many events; the two directions
bracket the offset, so `o1−o0 = (min d1 − min d0)/2`, where `dr = arrive(rank r) − partner_event`.

| file (K=1) | anchor | o1−o0 | uncertainty (±) | d0 min | d1 min | floor |
|---|---|---:|---:|---:|---:|---:|
| `prof-tp2-T1.json` | LastJobEnd | **+3.321262 ms** | 56 µs | −3321206 µs | +3321318 µs | 56 µs |
| `prof-tp2-T1.json` | bcast Issue | +3.321265 ms | 232 µs | −3321032 µs | +3321497 µs | 232 µs |
| `prof-tp2-T4.json` | LastJobEnd | +3.321304 ms | 56 µs | −3321248 µs | +3321360 µs | 56 µs |

- In the K=1 runs, rank 1's clock is **+3.3213 ms ahead** of rank 0's (the two anchors agree
  to <3 µs; the "uncertainty" is the residual transfer+claim floor that does not cancel
  between directions, 56 µs for LastJobEnd, 232 µs for bcast-Issue which folds in the ~170 µs
  bcast body).
- In the K=16 file (different process, and the file we attribute below) the offset is
  **o1−o0 = −2.025784 ms** (rank 1 *behind* rank 0), estimated with the bcast-Issue anchor
  (identical `(batch, pc)` keys, no ring matching) and stable across the 3 repeats to ±3 µs.
  `LastJobEnd` is absent from the K=2..16 traces, so the K=16 file can only use the
  bcast-Issue anchor — hence the K=1 LastJobEnd numbers are the *primary* calibration.

Consequence: every cross-rank comparison below aligns both ranks to rank 0's clock via
`t_rank0 = t − off` for rank 1 events.

## 2. Attribution of the own-partial→sum wait (Task 2)

For each sum (batch, pc) on each rank we reconstruct, on rank 0's clock: local compute Issue
(pc−2), local bcast Issue (pc−1), local sum Issue (pc), partner compute/bcast Issue (pc−2/pc−1),
and the local `BoundaryArrive`. The wait is `sum_issue − own_bcast_issue` (the cross-rank
dependency window; equal to the prior doc's `own-partial→sum` minus the ~170 µs local bcast
body, so identical ranking for the ms-scale tail).

K=16 policy A, wave 0 (n = 4096 sums): wait **p50 1.23 ms, p90 4.8 ms, p99 16.2 ms,
max 5.02 s, mean 13.7 ms**.

| category | n | % of sums | wait time | % of total wait | mean |
|---|---:|---:|---:|---:|---:|
| (a) partner compute **not yet issued** | 449 | 11.0 % | 49.81 s | **88.7 %** | 110.9 ms |
| (b) partner compute ran, **bcast issued late** | 1595 | 38.9 % | 2.85 s | 5.1 % | 1.78 ms |
| (c) both partials landed, **local claim/sum late** | 2052 | 50.1 % | 3.51 s | 6.3 % | 1.71 ms |
| (d) baseline | 0 | — | — | — | — |

Steady-state (pc > 20, n = 3872) is an even split of the *non-tail* cost: (a) 9.8 % / 35.8 %,
(b) 40.1 % / 26.0 %, (c) 50.1 % / 38.2 % — i.e. ~half the median wait is the local side
(§4), and the cross-rank skew only dominates the tail.

**Top 50 waits are 46/50 = 92 % category (a).** The per-sum timeline (µs relative to own
bcast Issue; `p_bcast` = partner bcast Issue, `p_comp` = partner compute Issue, `arrive` =
local claim, `sum` = local sum Issue):

```
 r  b  pc      wait  p_bcast   p_comp   arrive src      sum  cat
 0 15   2   5018721  5018083  5015527  5018617   0  5018720  a
 0 13   2   4740754  4739998  4738597  4740602   0  4740754  a
 0 14   2   4736983  4735626  4731235  4736860   0  4736983  a
 0 12   2   4543203  4542460  4541375  4543089   0  4543202  a
 0 11   2   4332135  4331472  4330076  4332043   1  4332135  a
 0 10   2   4069630  4068679  4066521  4069483   0  4069630  a
 0  9   2   3781604  3780336  3777920  3781459   0  3781604  a
 ...
 0  2   5    748148   745107   739262  ...         0   748148  a
 1  2   2    762059       59    -3753  ...         0   762059  b
 1 14   2    191537 -4735626 -4745331  ...         0   191537  c
```

For every top wait, `p_comp ≈ p_bcast ≈ wait`: the partner (rank 1) had not issued its
**compute** for this request/pc until the local rank's sum was already seconds overdue — the
partner was issuing older requests (b=0..14) instead. `arrive` here is the *self*-lane claim
(src=0); it fires only once the gather is complete, i.e. ~500 µs after the partner's partial
finally lands, so it marks the end of the wait, not the start.

## 3. Mechanism — admission convoy (Task 3)

The evidence chain:

1. **Both issuers are idle together 99.1 % of the time.** Measured as "both ranks in an
   issue gap > 200 µs simultaneously": 5.363 s of a 5.412 s span (rank 0 idle 99.3 %, rank 1
   99.5 %). This is not two busy issuers contending; it is two idle issuers each waiting for
   the other's bcast partial.
2. **The two ranks diverge at request admission.** First-Issue per request (rank-0 clock, µs):

   ```
    batch  rank0  rank1   rank1−rank0
        0      0    −79        −79
        1    363    296        −67
        2    770    715        −55     <- lockstep (rank 1 slightly ahead)
        3  33802 1258426   1224624     <- flip: rank 0 admits b=3 at 33.8 ms, rank 1 at 1.26 s
        4  39282 1794144   1754863
        ...
       15 111307 5129075   5017768     <- rank 0 at 111 ms, rank 1 at 5.13 s
   ```

   Requests 0–2 are admitted in lockstep (~50 µs apart). Then rank 0 admits requests 3..15
   back-to-back (all by 111 ms) while rank 1 admits them one-at-a-time every ~300–500 ms,
   reaching request 15 only at 5.13 s. rank 0 is therefore up to **5.0 s ahead** of rank 1 on
   the last request.
3. **Why the flip is at admission, not at issue priority.** A *new* request enters through
   `FetchHighestPcReady` as a term-in block at `pc = 0` — the **lowest** priority. It is
   admitted only when the issuer has nothing higher-pc ready (its in-flight frontier is
   blocked on the partner's bcasts). So admission is a *fallback*, and how often each issuer
   falls back depends on its own `source_poll` cadence, which is a self-reinforcing race:
   the rank that happens to hit a "nothing ready" moment first admits the next request and
   gets more work; the other rank, whose next sum's partner partial arrives just a little
   sooner, stays busy draining and never falls back. The lead then compounds (rank 0 leads
   b=3 by 1.2 s, b=15 by 5.0 s). This is a timing race, not a tie-break: rank-consistent
priority B/C changed the *tie-break* but not this, which is exactly why that experiment
    was null (see the verdict of `2026-09-28-tp2-rank-consistent-priority.md`).
4. **The 5 s waits are the convoy's symptom.** rank 0's first-node sums for the late requests
   wait 1.2–5.0 s for rank 1 to even *start* their compute; those are the top 50 waits (92 %
   category a) and the source of the "few enormous waits" (mean 25 ms ≫ p95 11 ms).

Mutual-wait check (Task 3 wording): yes — rank 0 waits for rank 1 on request 15's node while
rank 1's issuer is busy with requests 0–14 (and both are in `source_poll` for most of the
overlap). The convoy is not a 2-cycle on adjacent requests but a *runaway rank* (rank 0) ahead
of a *laggard* (rank 1) by an amount that grows linearly with request index.

## 4. Landed blocks sit un-admitted (Task 4)

Claim latency = `BoundaryArrive − partner_bcast_Issue` (aligned), a proxy for "partial
produced → local issuer actually claims it" (includes ~170 µs bcast body; n = 2464):

**p50 1.28 ms, p90 7.7 ms, p99 22.0 ms, max 5.05 s; 60.5 % of landed partials wait > 1 ms.**

Why they sit (from `scheduler_daemons.cu`):
- The dominant reason is the **gather gate, not the scan**: `FetchCandidateReady` requires
  `CountReadySameGatherKey ≥ tp_degree` (2), so a landed partial is *not claimable* until its
  partner partial also lands. The partner partial is itself the thing the convoy delays (§3),
  so "landed but un-claimed" is the local face of the cross-rank barrier.
- The scan itself is secondary: `FetchHighestPcReady` walks `term_in` then the 66-slab work
  pool (~0.4 µs/cold-block ⇒ ~26 µs/poll), and the highest-pc rule deprioritises low-pc
  blocks; neither explains a 1.3 ms median (it is ~50× the scan cost).
- Fix-6's per-call exclusion list is reset every 256 polls (~16 µs) — bounded and not the
  mechanism here (0 `IssueFail` of any reason, so no claim-retry churn).

## Verdict

The K=16 issuer stall is a **single-issuer admission convoy across the TP cross-rank barrier**.
The wait decomposes into: 88.7 % "partner had not yet issued its compute" (the admission
stagger, §3), ~6 % "both landed, local claim late" (§4), ~5 % "partner bcast issued late".
Rank-consistent priority cannot help because the ranks diverge at *admission* (a fallback,
pc=0, that fires on the issuer's own idle cadence), not at the ready-frontier tie-break.

## Fix direction

1. **Fuse `core_tp_bcast`+`core_tp_sum` into one cross-rank reduction SOP** (marked node = 2
   steps, not 3). This is the highest-leverage change: it removes one issuer round-trip per
   sync *and* removes the "partial parked until the partner's issuer independently issues its
   own bcast" coupling that drives the admission race in §3.2. (Carried forward from
   `2026-09-27-tp2-inflight-profile.md` §Fix direction 1, now with a concrete mechanism.)
2. **Admit requests eagerly / decouple admission from the fallback.** The convoy starts
   because a new request is the lowest-priority term-in block and is only admitted on an idle
   issuer. If admission of a batch is done up-front (or the two ranks share/agree an admission
   order that is *not* gated on the issuer being idle), requests 3..15 start together on both
   ranks and the 5 s stagger collapses. This is a scheduling-policy change, not a kernel one.
3. **Cheap secondary: index the gather lane** so `ClaimGatherInputs` does not rescan the whole
   work pool per attempt (§4), and consider a higher priority for a landed partial whose
   partner has also landed.

**Experiment that would confirm it:** on the same K=16 (4 tok) harness, re-run after fix 1
(and separately after fix 2) and check that (i) the request-admission stagger table (§3) is
flat — request 15 first-issue lands within ~ms of request 0 on *both* ranks, (ii) the
own-partial→sum p50 and max drop toward the ~1 ms local floor, (iii) the "both issuers idle
simultaneously" fraction falls well below 99 %, and (iv) throughput rises from 12 tok/s toward
the single-card 74 tok/s. The single-card control (flat 74 tok/s at K=16, already measured)
is the null: it has no cross-rank barrier, so no admission convoy.

## Artifacts (gpu_node)

- `/data/ljy/tpsb-k16wait/attribution-wave0.log` — full script output (offset, attribution,
  top-50 timeline, stagger table, convoy, claim latency).
- `scripts/benchmark/tp2_wait_attribution.py` — analysis script (CPU-only).

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-28 | worktrees + branch | — | laptop `~/wt/tpsb-k16wait` @ `claude/tp-k16-wait` (base `e783803`); gpu_node `/data/ljy/worktrees/tpsb-k16wait`; evidence dir `/data/ljy/tpsb-k16wait/` created |
| 2026-09-28 | analysis script | `21d92b7` `7856538` `0986a3a` `49eb75f` | `tp2_wait_attribution.py` (offset, attribution, stagger, convoy, claim latency); syntax-checked, runs on gpu_node `python3` |
| 2026-09-28 | offset (Task 1) | `49eb75f` | K=1 LastJobEnd anchor o1−o0 = +3.3213 ms ±56 µs (T1/T4 agree <3 µs); K=16 file −2.025784 ms ±3 µs (bcast-Issue anchor). Offset is per-process. |
| 2026-09-28 | attribution (Task 2) | `49eb75f` | K=16 wave 0: wait p50 1.23 ms / max 5.02 s; (a) 11 % sums = 88.7 % wait; top 50 = 92 % (a). Stable across waves 1/2 (88.8 %). |
| 2026-09-28 | mechanism (Task 3/4) | this commit | both issuers idle together 99.1 %; admission stagger rank 1 b=3..15 at 1.26..5.13 s vs rank 0 ≤111 ms; claim latency p50 1.28 ms, 60.5 % >1 ms |

## Correction (2026-09-28)

The admission-stagger mechanism above is **wrong**. The stagger is not a timing race
on the issuer's idle cadence; it is a **deterministic per-rank capacity cap on the
residual owner**, tracked in
[`2026-09-28-tp2-owner-admission-cap.md`](2026-09-28-tp2-owner-admission-cap.md).

The two decisive facts (discriminating runs, branch `claude/tp-admit-cap`):

1. **Admission frees only on completion, and it is the owner that is capped.** Per rank,
   per request, BudgetAdmit at pc=0 vs the request's last Issue: rank 0 admits all K
   requests back-to-back within ~90 ms, while rank 1 (owner) admits requests 3..15
   exactly one-at-a-time, each right after an older request *finishes* (lag of ~2), with
   `free_before` 58-62 of 66 at every rank-1 admission — i.e. the work budget is **not**
   the limit, and there are **0 IssueFail**.
2. **The cap follows the owner, and is not replica-related.** With `--owner 0` the cap
   moves to rank 0 (rank 1 then races ahead); with `VERIFY_REPLICAS` off (`flags=0`) the
   cap is unchanged. Host-feed tracing (`TAPID_HOST_FEED_DEBUG`) shows both ranks publish
   all 16 requests `B_READY` into their term_in pools within ~1 ms — the feeder is not
   blocked, and the `g_inflight` quota (K) is never approached.

That pins the cause to the ranking in which the single JobIssuer admits a new batch, not to
any admission *gate*, and not to rank-consistent priority (the tpsb-order A/B/C result
stands, but it changed the wrong thing). The exact mechanism and the fix are in the linked
doc: new-request admission is the lowest-priority fallback of `FetchHighestPcReady`, so the
rank whose issuer is always a hair behind (the residual owner, one extra residual add per
partial) never falls back, while the other rank falls back constantly and admits everything.
That is why this doc's "fix direction 1" (fuse bcast+sum) and "fix direction 3" (index the
gather) are off-target — they do not touch the admission ordering.

(End of file)
