# TP2 rank-consistent frontier priority (issue #187 follow-up)

Branch `claude/tp-rank-order` (base `447f4f3` = `codex/issue187-tp-kscan-profile`:
PR #194 harness + PR #195 F1–F4 fixes + profiling instrumentation). This tests the
unproven mechanism from
[`2026-09-27-tp2-inflight-profile.md`](2026-09-27-tp2-inflight-profile.md): that
`FetchHighestPcReady`'s rank-**local** tiebreak (highest pc, ties -> lowest pool
index) makes the two TP ranks elect *different* requests from a tied frontier, so
each `core_tp_sum` waits on a partner rank busy with another request — and more
in-flight requests means more room to drift apart.

## TL;DR

_(filled once measured)_

## 1. Audit — every place the JobIssuer chooses among ready candidates

All in `src/core/device_side/daemon/scheduler_daemons.cu` unless noted. The
benchmark runs in `SchedMode::T` (default), so the *hot* path is
`FetchHighestPcReady`; the other sites are audited for completeness and to bound
where a rank-consistent order does / does not apply.

| # | site | file:line | order it imposes | rank-consistent today? |
|---|---|---|---|---|
| 1 | `FetchHighestPcReady` — main scan (pool_a = `term_in`, then pool_b = `work_pool`) | `scheduler_daemons.cu:1133-1163` | highest `pc`, strict `>` (ties -> first scanned = lowest pool index) | **no** — pool index is rank-local slot allocation |
| 2 | `FetchHighestPcReady` — Fix-2b reconcile pass (pool_a only, every 256th poll) | `scheduler_daemons.cu:1110-1123` | highest `pc`, strict `>` | **no** |
| 3 | Mode L/P traced path (`ClaimPipelineSourceTraced`) — idle state | `scheduler_daemons.cu:1318` (calls `FetchHighestPcReady`) | same as #1 | **no** |
| 4 | Mode L/P — `AWAIT_RETURN` re-lock scan (work pool, traveling label) | `scheduler_daemons.cu:1285-1316` | first `recv_src_device != 0xFFFFFFFF` slot with `request_id == g_mode_l_seq`, pool-index order | n/a (single labeled request) |
| 5 | Mode L/P — `TRACING` state | `scheduler_daemons.cu:1303-1313` | polls the one traced block `g_mode_l_block` | n/a (no choice) |
| 6 | Non-program path (`ClaimPipelineSource` before `SetProgram`) | `scheduler_daemons.cu:1330-1374` | round-robin cursor over `term_in`, first B_READY mirror | n/a (pre-program; not the TP wave path) |
| 7 | Combine-window cohort emission (`FindReadyCohort`) | `scheduler_daemons.cu:907-913` (driven from `CombineWindowHasWork` at `919` / `1174` / `2281`) | first sequence index `s` with all rows ready | n/a (within one window / one combine pc) |
| 8 | Gather source collection (`ClaimGatherInputs`) | `scheduler_daemons.cu:1692-1710` | first `expected` work-pool blocks with `SameGatherKey` (pc + request_id), pool-index order | n/a (within one request's operands) |

Sites 3–8 either inherit #1 (3), operate on a single labelled request (4, 5, 6
round-robin, 7 within-window), or collect operands *within one request* (8), so
they do not introduce an additional cross-request ordering decision. The
cross-request drift mechanism is #1 (and its mirror #2).

## 2. Implementation — runtime-switchable rank-consistent order

- New `RuntimeConfig::frontier_priority_policy` (uint32, default 0) +
  `ConfigField::FrontierPriorityPolicy = 10`
  (`include/core/shared/buffer_types.cuh`), seeded to 0 in
  `DeviceAgent::DeviceMemAlloc` (`src/core/host_side/device_agent.cu`), applied in
  `ApplyUpdateConfig` (`src/core/device_side/daemon/coordinate_daemons.cu`), read
  back in `tapid_read_config` (`src/core/host_side/pyshim.cu`).
- `FrontierCandidateOutranks` (`scheduler_daemons.cu:1048`) folds the policy into
  the three candidate comparisons in `FetchHighestPcReady` (reconcile pass + both
  main-scan loops). Policy 0 (A) is byte-identical to the historical `pc > best_pc`.
- "Request order" key = `request_id` (host-stamped, **monotone and identical on
  every rank under TP** — verified in `RouteToDevice` /
  `src/core/host_side/io_interface.cu:218-219,488-493`), so this is a **zero
  DataBlock ABI change**. No new field, no `feed_seq` reuse, no ctypes mirror
  edits. Limitation documented below.
- Policies:
  - **A (0, default)** — highest `pc`, ties -> first scanned (unchanged).
  - **B (1)** — highest `pc`, ties -> `request_id` ascending.
  - **C (2)** — `request_id` ascending first (oldest request), then `pc` descending.

### Limitation (documented)

Policy B/C rely on `request_id` being monotone in request order and identical on
both ranks. That is true for the benchmark harness (`tp2_inflight_profile.py`
submits `next_id + i` and `RouteToDevice` fans the same id to both ranks) but is
**not a runtime guarantee**: a client that reuses / non-monotone request_ids, or
feeds different ids per rank, would break the total order. A production-hardening
step would propagate the host `feed_seq` (already present, `#187 I3`) into a NEW
`DataBlock` field so the order key is explicit; that is deliberately out of scope
here (would change `sizeof(DataBlock)` + the ctypes mirrors), so the single-binary
A/B/C experiment could stay zero-ABI.

## 3. Measurement matrix (production + profile build)

_(filled once measured — A/B/C table, commands + log paths)_

## 4. Regression gates

_(filled once measured — `run_gates.sh` with switch OFF, TP gates with winning policy ON)_

## Verdict

_(filled once measured — confirmed / refuted / partial, with numbers; if a policy
wins, the recommendation on making it the default for TP plans)_

## Artifacts (gpu_node)

- `/data/ljy/tpsb-order/` — evidence dir (run scripts, logs, per-config JSONs).

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-28 | worktree + build | `3c3ce28` | laptop worktree `~/wt/tpsb-order` @ `447f4f3`; gpu_node worktree `/data/ljy/worktrees/tpsb-order`; `make ARCH=sm_89 -j32 tapid-pyshim tapid-profile-pyshim` BUILD_RC=0 (no warnings), `test-phase4-contracts` passes, `pytest -q tests/ut/python` 224 passed |
| 2026-09-28 | policy switch (code) | `3c3ce28` | `frontier_priority_policy` + `ConfigField::FrontierPriorityPolicy=10` + `FrontierCandidateOutranks`; policy 0 bit-identical to historical scan |
| 2026-09-28 | harness | `3c3ce28` | `tp2_inflight_profile.py --policy` + tolerates production lib; run scripts `run_tp2.sh` / `run_single.sh` |
| 2026-09-28 | analysis | `7abf24d` | `tp2_policy_analyze.py` (tok/s, order-match %, leave->sum p50/mean/p95, UCC, issue rate, correctness) |
| 2026-09-28 | smoke | — | _(queued / pending)_ |
