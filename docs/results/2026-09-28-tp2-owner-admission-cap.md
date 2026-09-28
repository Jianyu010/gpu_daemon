# TP2 owner admission cap (issue #187 follow-up, tpsb-admit)

Branch `claude/tp-admit-cap` (base `claude/tp-k16-wait` @ `4e3cb62`). Root-cause and
fix a per-rank TP2 admission cap that collapses 4-token TAPID TP2 throughput when many
requests are in flight (K >= 8).

## TL;DR

(TBD — filled after the discriminating runs and the fix.)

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

## 2. Discriminating experiments

(TBD — results of owner=0 / flags=0 / host-feed trace.)

## 3. Root cause

(TBD.)

## 4. Fix

(TBD.)

## 5. Before/after K-scan

(TBD.)

## 6. Gates

(TBD.)

## Artifacts (gpu_node)

- `/data/ljy/tpsb-admit/` — evidence dir (run scripts, logs, per-config JSONs).

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-28 | worktrees + branch | `4e3cb62` | laptop `~/wt/tpsb-admit` @ `claude/tp-admit-cap`; gpu_node `/data/ljy/worktrees/tpsb-admit`; evidence dir `/data/ljy/tpsb-admit/` created |
| 2026-09-28 | harness: --flags + host-feed trace + admission dump | `de7a8e0` | `tp2_inflight_profile.py --flags`; `qwen36_tp2_benchmark.make_tp2_benchmark_deployment(flags=)`; env-gated `TAPID_HOST_FEED_DEBUG` in `io_interface.cu`; `ReadInflight/ReadNextFeedSeq` + DebugDump |
| 2026-09-28 | analysis script | `d93c17b` | `scripts/benchmark/tp2_admit_cap.py` (per-rank admit0/free_before/inflight table) |
| 2026-09-28 | build | `d93c17b` | gpu_node `make ARCH=sm_89 -j32 tapid-pyshim tapid-profile-pyshim` BUILD_RC=0; `parallel-strategies-test` 42 passed, `result-store-test` 3 passed |