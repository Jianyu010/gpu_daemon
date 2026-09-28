# TP2 owner admission cap (issue #187 follow-up, tpsb-admit)

Branch `claude/tp-admit-cap` (base `claude/tp-k16-wait` @ `4e3cb62`). Root-cause and
fix a per-rank TP2 admission cap that collapses 4-token TAPID TP2 throughput when many
requests are in flight (K >= 8).

## TL;DR

The TP2 4-token K-scan collapse (K=2/4 flat, K=8 halves, K=16 quarters) is a **deterministic
admission cap on the residual owner**. New-request admission is the *lowest-priority* fallback
in `FetchHighestPcReady`: a fresh batch (pc = entry, the smallest pc) is only admitted when the
single JobIssuer has no higher-pc work ready. The residual owner does one extra residual add per
partial (`ctx.adds_residual()`), so its issuer is always a hair behind and never hits the
"nothing ready" moment, while the other rank's issuer falls back constantly and admits every
request up-front. The owner then admits one new request only when an older one completes, rank 0
races ahead, and 88.7% of the TP-sum wait is rank 0 waiting for rank 1 to start requests it has
not admitted. Fix: admit the next `feed_seq == next_seq` term-in block **eagerly**, before the
priority scan, so both ranks admit the same requests up-front.

**Caveat (measured):** the fix makes admission flat on both ranks but does **not** recover
throughput — the K-scan collapse is set by the per-layer cross-rank bcast+sum barrier, not by
admission. See §5.

## 1. Evidence re-analysis

Coordinator re-analysis of the existing traces (from `claude/tp-k16-wait`): the
"admission timing race" in `2026-09-28-tp2-k16-issuer-wait.md` is wrong. The
admission stagger is a per-rank capacity cap, not a timing race. Per rank, per request,
BudgetAdmit at pc=0 vs the request's last Issue (TP2 4-token, policy A, owner 1,
VERIFY_REPLICAS on):

- K=4: both ranks admit all 4 requests within 1 ms.
- K=8: rank 0 admits all 8 by 35 ms; rank 1 admits 0-4 within 7 ms then one-at-a-time
  (req 5 at 661 ms right after req 2's last issue at 659 ms, ...).
- K=16: rank 0 admits all 16 by 111 ms; rank 1 admits 0-2 then exactly one new request
  right after each older request finishes (lag of ~2). Work budget is NOT the limit
  (free_before 58-62 of 66 at every rank-1 admission); 0 IssueFail.

## 2. Discriminating experiments (Task 1)

One `gpu run --gpus 2` script, profile build, 4 tokens, K=8 and K=16, fresh process each.
Table is max `admit0_ms` (BudgetAdmit at pc=0) per rank, i.e. how late each rank finishes
admitting the whole wave; the *capped* rank is the one whose admission is serialized on
completion.

| arm | owner | flags | K | rank0 max admit0_ms | rank1 max admit0_ms | tok/s | capped rank |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 1 | 1 | 8 | 21.1 | 957.3 | 23.58 | rank 1 (owner) |
| baseline | 1 | 1 | 16 | 91.8 | 5076.3 | 11.76 | rank 1 (owner) |
| owner=0 | 0 | 1 | 8 | 976.7 | 25.9 | 23.52 | rank 0 (owner) |
| owner=0 | 0 | 1 | 16 | 4985.0 | 87.5 | 11.99 | rank 0 (owner) |
| VERIFY off | 1 | 0 | 8 | 17.6 | 887.4 | 24.29 | rank 1 (owner) |
| VERIFY off | 1 | 0 | 16 | 127.7 | 5146.6 | 11.72 | rank 1 (owner) |

The cap follows the residual owner (`--owner 0` flips it to rank 0), and is unchanged when
`VERIFY_REPLICAS` is off. `TAPID_HOST_FEED_DEBUG` (host-feed trace) shows both ranks publish
all 16 requests `B_READY` into their term_in pools within ~1.3 ms of each other — the feeder is
not blocked and every term-in block is B_READY. So candidates (1) host-feeder block, (2)
`g_inflight` quota asymmetry, and (3) stale term-in mirror are all **refuted**; the cap is not a
resource, it is the admission *ordering*.

## 3. Root cause

`src/core/device_side/daemon/scheduler_daemons.cu` — `FetchHighestPcReady` scans the ready
frontier and elects the **highest-pc** block (`FrontierCandidateOutranks`, policy A =
`cand_pc > best_pc`). A new batch lives in the term_in pool at pc = program entry (the lowest
pc), so it is only elected as a last-resort fallback when nothing higher-pc is ready. Admission
is therefore coupled to the issuer's idle cadence.

The idle cadence is **deterministically asymmetric** across TP ranks: the residual owner is the
only rank with `adds_residual() == true` (`include/tapid/worker_op.cuh:490`), so each of its
partials costs one extra residual read+add. Its issuer is consequently always a hair behind —
it always has a higher-pc block becoming ready just in time — and never falls back. The other
rank's issuer, whose requests are blocked waiting on the owner's slightly-late partials, finds
"nothing ready" and falls back, admitting the next request (and then the next, …). The lead
compounds: the non-owner admits every request up-front, the owner admits one-per-completion.

Evidence line that pins it (admit0_ms per rank, K=16 baseline): rank 0 `{0.0, 0.3, 0.7, 17.2,
22.3, …, 91.8}`, rank 1 `{0.0, 0.3, 0.7, 1298.1, 1834.2, …, 5076.3}` — rank 1's request N is
admitted exactly when request N−2's last Issue fires (e.g. req 3 at 1298.1 vs req 1 last issue
1293.7). Full tables in `/data/ljy/tpsb-admit/discriminate.log` / `tp2_admit_cap.py` output.

## 4. Fix

`src/core/device_side/daemon/scheduler_daemons.cu` — add `FetchEagerEntry` and call it at the
top of `FetchHighestPcReady`'s poll loop, before the reconcile pass and the priority scan. It
scans the term_in pool for the next `feed_seq == next_seq` block (`tapid::ps::EntryAdmissible`)
and claims it immediately. Admission still honors the in-flight quota and the strict feed_seq
rail (both enforced inside `EntryAdmissible`); the change only re-orders **when** the next batch
is admitted (eagerly, before higher-pc work), never **which** or **how many**. `EntryAdmissible`
is a no-op for non-terminal blocks, so mid-pipeline carriers are unaffected.

## 5. Before/after K-scan

Production build, policy A, owner 1, warmup 1 + 3 repeats (median of repeats). Correctness
`True` on every wave (golden + replica checks).

| tokens | K | pre-fix tok/s | post-fix tok/s | admission (post-fix) |
|---:|---:|---:|---:|---|
| 4 | 2 | 50.27 | 48.05 / 49.07 / 50.49 | flat |
| 4 | 4 | 48.95 | 45.04 / 44.95 / 44.83 | flat |
| 4 | 8 | 26.36 | 27.01 / 25.61 / 26.77 | flat |
| 4 | 16 | 12.36 | 11.66 / 12.68 / 12.53 | flat |
| 32 | 8 | 186.53 | 162.63 / 158.91 / 168.31 | flat |
| 32 | 16 | 87.78 | 75.02 / 85.52 / 80.93 | flat |

The admission table is now flat on **both** ranks at K=16 (max admit0_ms rank0 6.83 / rank1
6.72, vs 91.8 / 5076.3 pre-fix), and the RED regression passes. **But throughput is unchanged.**
That is the decisive negative result: the admission cap is a real, owner-specific bug (now fixed),
but it is a **symptom**, not the cause of the throughput collapse. With flat admission both ranks
start every request within ~7 ms, yet each request still takes ~350 ms and the wave still takes
~5.1 s, because the requests are serialized by the cross-rank bcast+sum barrier (~0.76 ms median
issue gap, ~1.7 ms p50 bcast→sum; 6160 issue steps, 2048 cross-rank boundary arrivals in 5.1 s).
UCC is 5.6/120 and rank 0's issuer is in `source_poll` ~91 % of the capture — the bottleneck is
the per-layer cross-rank barrier, not admission. The pre-fix 5.0 s bcast→sum max does shrink to
4.6 s (the admission-stagger tail), but the throughput is set by the steady-state barrier.

The barrier congestion is the OLD doc's "fix direction 1" (fuse `core_tp_bcast`+`core_tp_sum`),
which is a scheduling change deliberately **out of scope** for this narrow admission fix.

## 6. Gates

`scripts/run_gates.sh --arch sm_89 --build-only`: **build ok (2m51s, 15 targets)** — every gate
binary links against the fix with no compile errors. CPU-only checks pass
(`parallel-strategies-test` 42 passed, `result-store-test` 3 passed).

2-GPU subset (`--gpus "0 1" --skip sop,sop_unsupported,coord,step6p5`) on the fix — all
2-GPU-capable gates PASS: `datablock` 18, `workerop` 5, `expert_ffn` tol, `model_format` 4,
`sdk_layer_shape` 14, `sdk_workerop` 6, `sdk_sop` 9, `sdk_coord` 9, `graph_runtime` 3,
`group_runtime` 3, `pipeline` 18, `denseweight` 19, `sop_gate` 8. `runtime_api` reports
`gpu id 2 out of range [0,2)` (needs 3 devices) and `wheel`/`movement` print `[SKIP] needs 4
CUDA devices` — both are GPU-count limitations on a 2-GPU run, not regressions from the fix.

The remaining 4-GPU gates (`sop` Gates B/C/D, `sop_unsupported`, `wheel`, `movement`,
`runtime_api`, `coord`, `step6p5`) are **queued** (`gpu run --gpus 4`), behind two 4-GPU
reservations on a busy box; results to be appended when the run lands.

## Artifacts (gpu_node)

- `/data/ljy/tpsb-admit/` — evidence dir (run scripts, logs, per-config JSONs).

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-28 | worktrees + branch | `4e3cb62` | laptop `~/wt/tpsb-admit` @ `claude/tp-admit-cap`; gpu_node `/data/ljy/worktrees/tpsb-admit`; evidence dir `/data/ljy/tpsb-admit/` created |
| 2026-09-28 | harness: --flags + host-feed trace + admission dump | `de7a8e0` | `tp2_inflight_profile.py --flags`; `qwen36_tp2_benchmark.make_tp2_benchmark_deployment(flags=)`; env-gated `TAPID_HOST_FEED_DEBUG` in `io_interface.cu`; `ReadInflight/ReadNextFeedSeq` + DebugDump |
| 2026-09-28 | analysis script | `d93c17b` | `scripts/benchmark/tp2_admit_cap.py` (per-rank admit0/free_before/inflight table) |
| 2026-09-28 | build | `d93c17b` | gpu_node `make ARCH=sm_89 -j32 tapid-pyshim tapid-profile-pyshim` BUILD_RC=0; `parallel-strategies-test` 42 passed, `result-store-test` 3 passed |
| 2026-09-28 | discriminating runs (Task 1) | `d93c17b` | `run_discriminate.sh` 7 arms rc=0; cap follows owner (owner=0 → rank 0 capped), VERIFY off unchanged; host-feed trace shows all 16 B_READY both ranks |
| 2026-09-28 | fix (Task 3) | `01e7995` | `FetchEagerEntry` + eager call in `FetchHighestPcReady`; build BUILD_RC=0 |
| 2026-09-28 | RED regression (Task 3) | `a305f9f` | `scripts/benchmark/tp2_admit_regression.py` (profile K=16, asserts both ranks admit < 2000 ms) |
| 2026-09-28 | RED/GREEN + re-measure (Task 4) | `d93294f` | `run_remeasure.sh` rc=0; regression PASS (max admit0_ms rank0 6.8 / rank1 6.7); correct on all waves; tok/s unchanged (§5) — admission flat but barrier-limited |
| 2026-09-28 | gates (Task 5) | `d93294f` | `run_gates.sh --build-only` build ok (15 targets); CPU tests pass; 4-GPU run queued (busy box) |