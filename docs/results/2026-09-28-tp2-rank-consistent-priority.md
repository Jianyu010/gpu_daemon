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

**Refuted.** Making both ranks use the same priority does not change the order they issue
requests in, and does not change throughput. At 4 tokens, K=16: policy A 12.36 tok/s, B 11.90,
C (oldest request first) 12.28 (production build); order-match stays 52–57% for every policy at
K ≥ 4 (98–99% at K=2), and own-partial→sum-issue keeps its heavy tail (mean ≈ 25 ms, p50 ≈ 1.1 ms
at K=16). The priority only decides between candidates that are ready at the same moment, but at
K=16 the JobIssuer spends 75% of the capture in `source_poll` with **nothing ready**: the ranks
diverge because each waits on something, not because they choose differently. No regression:
single-card 4 tok K=16 A 75.69 / C 75.83 tok/s; TP2 1024 tok K=4 A 593.0 / C 591.7 tok/s.
**Recommendation:** do not merge the switch (no benefit); keep this branch as evidence. The next
step is to find *what* the issuer waits on at K ≥ 8 (see Verdict).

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

All runs `rc=0`, correctness `True` for every wave (golden + replica checks). Production build
gives tok/s; profile build gives the trace metrics. Median of 3 repeats.

| tokens | K | policy | prod tok/s | prof tok/s | UCC (of 120) | issue rate SOP/ms | source_poll s | order-match % | own-partial→sum p50 / mean / p95 µs |
|---:|---:|:-:|---:|---:|---:|---:|---:|---:|---|
| 4 | 2 | A | 50.27 | 45.47 | 36.8 | 4.49 | 0.097 | 98 | 133 / 140 / 215 |
| 4 | 2 | B | 50.77 | 44.50 | 36.9 | 4.51 | 0.096 | 99 | 131 / 134 / 197 |
| 4 | 2 | C | 49.55 | 45.36 | 36.9 | 4.49 | 0.098 | 99 | 126 / 132 / 194 |
| 4 | 4 | A | 48.95 | 44.52 | 36.5 | 4.49 | 0.111 | 52 | 339 / 735 / 2610 |
| 4 | 4 | B | 48.94 | 44.62 | 37.0 | 4.53 | 0.110 | 52 | 251 / 628 / 2338 |
| 4 | 4 | C | 48.84 | 44.87 | 36.6 | 4.51 | 0.109 | 53 | 304 / 704 / 2314 |
| 4 | 8 | A | 26.36 | 24.93 | 13.7 | 1.73 | 0.325 | 55 | 800 / 4781 / 2456 |
| 4 | 8 | B | 26.64 | 25.87 | 14.4 | 1.82 | 0.299 | 55 | 840 / 4988 / 2601 |
| 4 | 8 | C | 25.26 | 25.21 | 13.4 | 1.70 | 0.330 | 55 | 852 / 5109 / 3175 |
| 4 | 16 | A | 12.36 | 11.72 | 5.4 | 0.68 | 0.746 | 57 | 1102 / 25101 / 11348 |
| 4 | 16 | B | 11.90 | 11.83 | 5.4 | 0.68 | 0.747 | 55 | 1056 / 25210 / 11303 |
| 4 | 16 | C | 12.28 | 11.80 | 5.4 | 0.67 | 0.748 | 52 | 1062 / 24981 / 10960 |
| 32 | 8 | A | 186.53 | 176.84 | 49.3 | 1.57 | 0.482 | 45 | 999 / 5487 / 10758 |
| 32 | 8 | B | 172.23 | 181.97 | 52.5 | 1.67 | 0.451 | 40 | 765 / 4431 / 9164 |
| 32 | 8 | C | 183.61 | 175.74 | 48.0 | 1.53 | 0.500 | 44 | 838 / 4943 / 8927 |
| 32 | 16 | A | 87.78 | 78.66 | 20.7 | 0.65 | 0.967 | 45 | 2196 / 26491 / 14376 |
| 32 | 16 | B | 86.97 | 84.69 | 18.3 | 0.59 | 1.055 | 46 | 2323 / 27415 / 12834 |
| 32 | 16 | C | 89.85 | 83.45 | 20.5 | 0.65 | 0.976 | 42 | 2199 / 24340 / 16416 |
| 1024 | 4 | A | 593.00 | 588.23 | 108.9 | 0.28 | 4.577 | 70 | 1250 / 2802 / 9899 |
| 1024 | 4 | C | 591.66 | 577.27 | 109.0 | 0.28 | 4.566 | 72 | 1136 / 2504 / 9567 |
| single 4 | 16 | A | 75.69 | 74.11 | 109.3 | 2.40 | 0.500 | — | — |
| single 4 | 16 | C | 75.83 | 74.37 | 109.4 | 2.41 | 0.499 | — | — |

Commands: `/data/ljy/tpsb-order/run_tp2.sh` (`gpu run --gpus 2`), `run_single.sh`
(`gpu run --gpus 1`); summaries `/data/ljy/tpsb-order/policy-summary-{prod,prof}-claude.txt`
(`python3 scripts/benchmark/tp2_policy_analyze.py <jsons>`).

## 4. Regression gates

**Not run.** The hp-laptop job stopped (API budget exhausted at 00:40) before queuing
`run_gates.sh`. With the switch off, policy A is the historical comparison byte for byte
(`FrontierCandidateOutranks` returns `cand_pc > best_pc`), and since the recommendation is not
to merge, the gate run was not re-queued.

## Verdict

**Hypothesis refuted.** Evidence: (1) policy B (deterministic tie-break) and C (oldest request
first) leave order-match at 52–57% for K ≥ 4 — the same as A — so rank-local tie-breaking and
per-rank "highest pc" choice were not what separated the ranks; (2) throughput, UCC, issue rate and
the own-partial→sum tail are unchanged within repeat spread at every K and token count.

What the numbers do say: from K=4 to K=16 at 4 tokens, `source_poll` (issuer blocked in
`FetchHighestPcReady` with no admissible, gather-complete candidate) grows from 0.11 s to 0.75 s
of the capture while UCC falls to 5 of 120 workers, and the own-partial→sum wait has mean ≫ p95
(25 ms vs 11 ms), i.e. a few sums wait tens to hundreds of ms. Neither filter in
`FetchCandidateReady` gates landed partials (`EntryAdmissible` passes every non-terminal block),
so the long waits are on the *arrival* side: a partner partial that has not been produced or
has not landed. Next experiment: take the longest own-partial→sum waits at K=16, estimate the
cross-GPU clock offset from K=1 pairs (min of arrive − partner LastJobEnd), and reconstruct on
the partner rank what its issuer and workers were doing between the partner's compute and its
bcast issue for that request.

This matters for prefill concurrency (many independent requests in flight). For decode-style
small batch (a vLLM step is one TAPID request, K ≈ 1–2) the relevant costs are the K=1 ones in
[`2026-09-28-tp-small-batch-k1-decomposition.md`](2026-09-28-tp-small-batch-k1-decomposition.md).

## Artifacts (gpu_node)

- `/data/ljy/tpsb-order/` — evidence dir (run scripts, logs, per-config JSONs).

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-28 | worktree + build | `3c3ce28` | laptop worktree `~/wt/tpsb-order` @ `447f4f3`; gpu_node worktree `/data/ljy/worktrees/tpsb-order`; `make ARCH=sm_89 -j32 tapid-pyshim tapid-profile-pyshim` BUILD_RC=0 (no warnings), `test-phase4-contracts` passes, `pytest -q tests/ut/python` 224 passed |
| 2026-09-28 | policy switch (code) | `3c3ce28` | `frontier_priority_policy` + `ConfigField::FrontierPriorityPolicy=10` + `FrontierCandidateOutranks`; policy 0 bit-identical to historical scan |
| 2026-09-28 | harness | `3c3ce28` | `tp2_inflight_profile.py --policy` + tolerates production lib; run scripts `run_tp2.sh` / `run_single.sh` |
| 2026-09-28 | analysis | `7abf24d` | `tp2_policy_analyze.py` (tok/s, order-match %, leave->sum p50/mean/p95, UCC, issue rate, correctness) |
| 2026-09-28 | smoke | — | `smoke.log`: TP2 4 tok K=2 policies 0/1/2 rc=0, correctness ok |
| 2026-09-28 | A/B/C matrix | — | `tp2.log` 40 configs rc=0 (01:33 `TP2 ALL DONE`), `single.log` 4 configs rc=0 |
| 2026-09-28 | hp-laptop job stopped (API budget); Claude analysed | this commit | `policy-summary-{prod,prof}-claude.txt`; verdict refuted |
