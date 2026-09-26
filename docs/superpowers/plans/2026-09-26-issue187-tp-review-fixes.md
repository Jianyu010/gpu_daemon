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

## F4 (P1) — reception-ring credit pinned to slot `claimed % depth`

Found by the TP2 K-scan on 2026-09-26. K=8 (quota 8, ring depth 16) deadlocks on
the first wave. On the measurement branch `codex/issue187-kscan-f1` (#194 + this
PR, with F1 fixed) it still deadlocks, so **F1 is not the cause**.

- Evidence (`/data/ljy/tp2-bench-k-scan-f1/k8-diag.log`, `k8_diag.json`):
  - gpu0 prints `no ring credit dst=0 claimed=149 slot_released=8 want=9`. With
    depth 16 that is self-ring slot 5 (`work[39]`), which holds
    `pc=2 req=…156` (B_READY).
  - The other 13 slots of that ring are free.
  - The partner partial from gpu1 (`work[53]`, `pc=2 req=…156`) has already
    landed. Other complete pairs are waiting too, e.g. `pc=11 req=…155` in
    `work[36]` and `work[55]`.
  - gpu0's trace ring is 4096/4096 `IssueFail` on a single frontier
    (`src=work[3] pc=25 req=…153`). gpu1 is idle, waiting for gpu0's partials.
- Root cause:
  - `PeerRingHasCredit` / `ClaimPeerRecvSlot` pin claim *i* to slot
    `i % depth`.
  - Receivers release slots out of order, because a TP-sum partial stays until
    its partner rank's partial lands.
  - So one parked slot blocks every later send from that sender. Because the
    masked fan-out needs credit on every destination, the two ranks can block
    each other.
  - I2 (`depth ≥ 2·quota`) bounds the *number* of held slots. It does not
    guarantee that the *specific* slot `i % depth` is free.
- Fix:
  - `PeerRingFreeSlot` takes any slot whose release count has caught up with
    this sender's claims of it, starting at the round-robin position, so
    in-order consumption picks the same slot as before.
  - `slot_epoch` becomes the slot's own prior claim count, which is what the
    receiver's release-driven epoch equals when the slot is free.
- Regression: `sop_test` Gate B `B18`–`B20` (`RingCreditUnit`). It fills the self
  ring, checks a full ring refuses, releases every slot except the first, and
  requires the next claim to succeed on another slot with a matching epoch.
- Follow-up (not fixed here): after a credit failure the JobIssuer re-picks the
  same frontier every round instead of issuing other ready work, such as the
  gathers that would free the slot. With F4 a credit failure means every slot
  is genuinely held, which I2 is meant to rule out. So this should cost
  throughput, not liveness; the K=8–16 scan is the check.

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
| 2026-09-27 | F4 diag | — | K=8 on `codex/issue187-kscan-f1` (F1 fixed) still deadlocks: `no ring credit dst=0 claimed=161 slot_released=9 want=10` (`/data/ljy/tp2-bench-k-scan-f1/k8-hang-f1fixed.log`); slot dump shows parked slot 5 with its partner landed, 13/16 slots free, gpu0 issuer 4096/4096 `IssueFail` on one frontier (`k8-diag.log`, `k8_diag.json`) |
| 2026-09-27 | F4 RED | 5b3244e | sop_test on 4 GPUs: `B18 PASS`, `B19 [FAIL]`, `B20 PASS`, `=== sop gate: 48 passed, 1 failed ===` (`/data/ljy/issue187-fixes/f4-red-sop.log`) |
| 2026-09-27 | F4 GREEN | 9957ce7 | sop_test on 4 GPUs: `B18/B19/B20 PASS`, `=== sop gate: 49 passed, 0 failed ===` (`/data/ljy/issue187-fixes/f4-green-sop.log`) |
| 2026-09-27 | F4 acceptance | 9957ce7 | G1.0 strict `rel_rms 0.003905662999636448`, `rel_rms_relative_delta 0.0`, `identity_ok true`; TP2 golden 4/32/64/1024 + VERIFY_REPLICAS + quota pair/reuse: 7/7 `ok`, `RESULT: PASS` (`/data/ljy/issue187-fixes/f4-accept/`) |
| 2026-09-27 | F4 K-scan | ef4a57a (kscan-f1) | TP2 K=8/10/12/14/16 (quota=K, work_slabs=4K+2, depth=2K) all complete, rc=0, no ring-credit stall; correctness 45/55/65/75/85 checks, 0 failed, worst `rel_rms_relative_delta` 0.047% (`/data/ljy/tp2-bench-k-scan-f1/tapid-K*.json`, `k-rest.log`). Before F4 K=8 deadlocked on the first wave |
| 2026-09-27 | F4 full gates | 3b259c7 | `run_gates.sh --arch sm_89 --gpus "0 1 2 3" --no-build` (4 GPUs, loadavg 11.75): **ALL GATES PASS** 20/20 — sop 49/0, sop_unsupported 49/0, pipeline 42/0, wheel 23/0, movement 25/0 (1 blocked, same as #192), step6p5 31/0, coord 16 cases; all source contracts + Python unit PASS (`/data/ljy/issue187-fixes/f4-gates.log`) |
