# Issue #187 TP post-merge review fixes

> **Branch:** `codex/issue187-tp-review-fixes` from `vllm_qwen3-6-27B_dev` @ `53ec813` (merged PR #192)
> **Worktrees:** hp-laptop `~/wt/mc-tp-fixes`; gpu_node `/data/ljy/worktrees/mc-tp-fixes`
> **PR:** draft, **never merge** — human review first.

PR #192 merged with three Codex P1 findings posted on its last commit (`6f0df6a`) still open.
A 2026-09-26 source review on `53ec813` confirmed each one. The G1.x gates did not
catch them: the gates rarely hit a transient claim failure, and G1.3 fetches every
result before it reloads.

## F1 (P1) — admission bookkeeping is not rolled back on a retried issue

- `scheduler_daemons.cu:2489` calls `tapid::ps::NoteEntryAdmitted` as soon as
  `TryReserveWorkBudget` succeeds. That advances `g_next_feed_seq` (TP) and
  increments `g_inflight` (quota) (`parallel_strategies.cuh:398`).
- Later claims can still fail transiently: the sink claim (~2558), the tile plan, the
  scoreboard, `BindEntryReservedSet`, `BindNodeWorkSlabs`, and the masked-fanout claim
  (~2750–2797, ~3513). Each failure calls `ReleaseIssueClaims` (`:1887`), which
  returns the work budget and republishes the entry block `B_READY`, but **does not
  undo `g_next_feed_seq` / `g_inflight`**.
- Consequences:
  - Under TP, the retried block has `feed_seq < g_next_feed_seq`, so
    `EntryAdmit` (`feed_seq == next_seq`) is false forever. The request hangs, and
    every later request hangs behind it.
  - Under a quota, the in-flight slot leaks. After `quota` leaks, admission stops
    for good.
- Fix: one admission commit point. Either call `NoteEntryAdmitted` only after every
  failure-prone claim has succeeded (just before the scoreboard is published), or
  roll back exactly what was noted inside `ReleaseIssueClaims` for an entry source
  with `budget_admitted`. Prefer the single commit point. Say why in the commit body.
- Regression (RED first): a device test that forces one transient post-budget claim
  failure on a TP (or quota) plan, for example by exhausting the sink or slab pool
  for one attempt. Assert the batch is retried, admitted, and completed, and that
  `g_inflight` returns to 0. It must fail on `53ec813` and pass after the fix. Put it
  next to the existing admission tests (`tests/ut/core/parallel_strategies_test.cu`
  or `tests/st/core/sop_test.cu`, whichever can drive the issuer).

## F2 (P1) — plan swapped under already-issued work

- `set_program` quiesces admission only (`BlockInputAdmission` +
  `WaitAcceptedInputDrained`). By its own comment (`host_scheduler.cuh:138-146`),
  this ignores `B_INUSE` blocks, job queues, and scoreboards.
- `ApplySetProgram` then overwrites `g_plan_installed` (`coordinate_daemons.cu:77`).
  Later stages of an older batch read the live plan (`worker_op.cuh:484`,
  `scheduler_daemons.cu:505,530`). A batch admitted under plan A can therefore finish
  under plan B. For example, after single→TP the owner-only residual add is dropped
  for the single-card batch.
- Fix: make `set_program`/`load_program` drain fully before installing, meaning
  every scoreboard idle and no `B_INUSE` work blocks, bounded by the existing
  timeout. This also closes the same documented hazard for weight rebinding. Only
  snapshot the plan per batch if a full drain proves impossible; if so, say why in
  the doc.
- Regression: submit a request, then call `load_program` with a different plan
  before fetching. The result must equal the original-plan golden, or the call must
  wait or time out cleanly. It must never produce a mixed-plan result.

## F3 (P1) — `ResultStore` replica policy is global, not per request

- `SetProgram` calls `result_store_.SetReplicaPolicy(...)` (`host_scheduler.cu:868`),
  which rewrites `copies_`, `owner`, and `verify_` for **every retained entry**.
  - Single-card result unfetched → reload to TP2 → `Fetch` waits for a second copy
    that never comes (timeout).
  - TP2 → single → replica verification is silently skipped for the old request.
- Fix: capture the policy per request (at submit or feed time) and store it with the
  entry. `Fetch` uses the entry's policy.
- Regression: a host-only `ResultStore` unit test with no GPU: put under
  policy {1}, `SetReplicaPolicy(2, ...)`, then fetch succeeds. The converse case keeps
  verification.

## D1 (doc) — the G1.1 tolerance wording does not match the gate

The #187 spec and issue say G1.1 is "strict rel_rms". The TP gate actually uses a 1%
relative rel_rms tolerance against the HF golden. That is correct, because
partitioned accumulation reorders FP32 sums; the worst measured delta is 0.047%.
Update the spec/plan text to state the real tolerance and the reason. Do **not**
loosen it further.

## Out of scope

EP (#188 / PR #193), the benchmark (PR #194), BF16 transport, and performance work.

## Acceptance (all through `gpu run`, never `gpu reserve`)

1. Each fix: regression RED on `53ec813` → GREEN, with the log tail in 进度记录.
2. `parallel-strategies-test`, `sop_test`, and the new tests pass.
3. G1.0: 27B one-card strict `rel_rms=0.003905662999636448`, relative delta 0.
4. TP2 golden check at 4/32/64/1024 (`tests/st/real_weights/qwen36_tp_2card_golden_check.py`)
   with replica verification, plus the G1.2 quota=2 K=2 case and the G1.3 reload
   sequence.
5. Full `scripts/run_gates.sh` on 4 GPUs. List any known-flaky case separately with
   its base-commit result.

## 进度记录

| 日期 | 步骤 | commit | 证据 |
|---|---|---|---|
| 2026-09-26 | spec | — | Source review of `53ec813`: F1–F3 confirmed, D1 noted |
| 2026-09-26 | F1 RED | 50fab36 | sop_test Gate B new unit: `B15` PASS, `B16 [FAIL]`, `B17 [FAIL]`, `=== sop gate: 44 passed, 2 failed ===` (log `/data/ljy/issue187-fixes/f1-red-sop.log`) |
| 2026-09-26 | F1 GREEN | 8e31866 | sop_test `B15/B16/B17` all PASS, `=== sop gate: 46 passed, 0 failed ===` (log `/data/ljy/issue187-fixes/f1-green-sop.log`) |
| 2026-09-26 | F3 fix | 5de21d1 | `result_store_test` `3 passed, 0 failed`; `parallel_strategies_test` `42 passed, 0 failed` |
| 2026-09-26 | F3 RED | — | mutation (PolicyFor → global-only): `result_store_test: 1 passed, 2 failed` (`F3 single→TP2` and `F3 TP2→single` FAIL); restored → `3 passed, 0 failed` |
| 2026-09-26 | F2 fix | 8e9c5d4 | `WaitAcceptedInputDrained` now also waits for scoreboards idle + work_pool_free==work_slabs; builds clean, sop_test still `46/0` |
| 2026-09-26 | F2/F3 RED | 794e42d | reload-race on base `53ec813` .so: `ERROR: fetch timed out with no result …` (log `/data/ljy/issue187-fixes/f2f3-red-reload.log`) |
| 2026-09-26 | D1 doc | 794e42d | spec/plan G1.1 wording corrected to 1% relative rel_rms tolerance (reason: partitioned FP32 sum reorder, worst 0.047%) |
| 2026-09-26 | F2/F3 GREEN | fe83dad | reload-race on branch .so: `scenario=reload-race-single token=1024 rel_rms=0.019233004852520413 rel_rms_relative_delta=0.0 ok=true` (strict) → `RESULT: PASS` (log `/data/ljy/issue187-fixes/acceptance-branch.log`) |
| 2026-09-26 | G1.0 | fe83dad | `prefill_core_profile` strict: `rel_rms 0.003905662999636448`, `rel_rms_relative_delta 0.0`, `rel_rms_identity_ok true`, `correct true` |
| 2026-09-26 | G1.1 TP2 golden | fe83dad | 4/32/64/1024 all `ok=true` with VERIFY_REPLICAS, `RESULT: PASS` |
| 2026-09-26 | G1.2/G1.3 | fe83dad | runtime-sequence: single-before/single-after `rel_rms_relative_delta 0.0` (strict), tp2 + quota-pair + quota-reused `ok=true`, `RESULT: PASS` |
| 2026-09-26 | G1.4 full gates | fe83dad | `run_gates.sh --arch sm_89 --gpus "0 1 2 3"`: 19/20 PASS; `coord` FAIL (1) under loadavg 20.97 — re-run PASS on branch (`ALL PASS`) AND on base 53ec813 (`ALL PASS`), i.e. pre-existing flaky, not this change |
