# H6 — memoize the JobIssuer's static per-step issue plan (sb-plan-memo)

Branch `claude/sb-plan-memo` (from `origin/claude/sb-thin-staged16` `ea7f0c1`). One card,
Qwen3.6-27B, TAPID.

## Goal

At K=1 a SOP boundary costs ~190 us; 122 us of it is the JobIssuer's thread-0 serial work.
Three of the serial blocks are a pure function of the successor step's `(pc, grid_rows,
input_cols, program version, weight-pool desc_epoch)`:

| block | cost (sb-issmark) |
|---|---:|
| SopFor + SopTilingFor lookups | ~4.8 us |
| per-stage tile-plan loop (`WorkerDescFor`/`ComputeStageExtent`/tiling/`ResolveStageShape`) | ~15.7 us |
| per-stage prototype DenseWeight `ResolveWeight` chain | ~15.3 (stage 0) + 7–8 per later stage |

H6 memoizes those results so a warm request re-visiting the same step skips the recomputation.
Prediction (small-batch doc §"Line 3 — SOP boundary"): ≥ 30 us off each of 129 boundaries
(≈ 4 ms per T=1 request); **refuted if T=1 improves < 2 ms.**

## Design (implemented exactly)

A device-global `IssuePlanMemoEntry g_issue_plan_memo[MAX_PROGRAM_STEPS]` (one entry per
program pc) in `src/core/device_side/daemon/scheduler_daemons.cu`, gated by
`TAPID_ISSUE_PLAN_MEMO` (default ON; `-DTAPID_ISSUE_PLAN_MEMO=0` builds the old code).

Entry key = `{pc, grid_rows, input_cols, program->version (even seqlock snapshot),
weight_pool->desc_epoch}`. Entry value = `n_jobs_total` and, per stage: `rows / cols /
inner_dim`, `TileChoice`, `RuntimeStageShape` (= `stage_n_tiles`), and for DenseWeight
stages the resolved `pool.base`-relative `wt_offset[]` + `wt_dtype[]` +
`primary_weight_stride` (what the stamp's `ResolveWeight` chain computes). Nothing derived
from this request's `DataBlock`s is cached — the RoutedExpert/SharedExpert weight path (which
reads per-request `expert_id`) still runs every issue.

Issue path: after the source is claimed, thread 0 probes the entry for `pc`. On a HIT it
copies the entry into `__shared__ memo_entry`, re-derives only `SOP*` (the registry is static
per binary), skips the SOP validation + tile-plan loop + DenseWeight `ResolveWeight` chain,
and restores the cached values into the existing `__shared__` stage arrays. On a MISS the
existing code runs unchanged and threads the STAGED plan into `memo_entry`; after a
successful non-hit issue thread 0 commits it (values → key → `__threadfence()` → `valid=1`),
so a reader that observes `valid==1` never sees a torn entry.

Invalidation: the key carries the program seqlock version (bumped by `set_program`) and the
weight-pool `desc_epoch` (bumped by weight re-bind). The memo is restricted to the
single-card program path (`tp_degree<=1`, `pp_stages<=1`) with no combine window; TP/PP and
`EmitPerSequence` firings never consult it. Hit/miss counters report at shutdown.

## Evidence / runs

- gpu_node worktree `/data/ljy/worktrees/sb-planmemo`, evidence `/data/ljy/sb-planmemo/`.
- Baseline A/B arm: `/data/ljy/worktrees/sb-h5b` (commit `e0c5c05`, read-only, prebuilt).
- Build (no GPU): `make ARCH=sm_89 -j32 tapid-pyshim tapid-profile-pyshim op-body-bench`
  → 0 errors (`/data/ljy/sb-planmemo/build.log`, `rebuild.log`).
- Boundary lints: `core_model_boundary.sh` OK, `sdk_boundary_lint.sh` OK.

## A/B (planmemo vs h5b) — bit-identical, no speedup

`gpu run --gpus 1` (GPU 5, 2026-09-29 04:11–04:28, loadavg 16–118 during the run), arms
interleaved planmemo-1, h5b-2, h5b-3, planmemo-4, planmemo-5, h5b-6, each a fresh process
`sb_bench.py --lib <wt>/build/libtapid_py.so --ref-dir /data/ljy/sb/base/ref
--k4-repeats 5` (ref dir read-only). **Every output of every arm `bit=True` and
`all_bit_identical=True`, `max_rel_rms_relative_delta=0.0`** — the memo is bit-for-bit.

K=1 latency (median ms, n=5):

| | T=1 | T=4 | T=16 | T=64 | T=1024 |
|---|---:|---:|---:|---:|---:|
| h5b medians (3 arms) | 67.18 / 67.44 / 67.53 | 86.63 / 86.75 / 86.79 | 173.60 / 173.65 / 173.91 | 568.52 / 569.52 / 570.88 | 2925.9 / 2931.5 / 2934.3 |
| planmemo medians (3 arms) | 68.08 / 68.22 / 68.30 | 86.36 / 86.68 / 86.83 | 174.61 / 174.64 / 174.99 | 569.74 / 569.79 / 570.02 | 2955.4 / 2963.4 / 2964.7 |
| Δ (planmemo − h5b) | **+1.1 %** | ~0 % | +0.5 % | ~0 % | +1.0 % |

K=4 throughput (median tok/s, n=5):

| | T=4 | T=32 | T=64 | T=1024 |
|---|---:|---:|---:|---:|
| h5b medians | 87.80 / 87.84 / 87.98 | 149.37 / 149.75 / 149.87 | 139.33 / 139.44 | 411.55 / 414.41 / 414.43 |
| planmemo medians | 88.30 / 88.36 / 88.46 | 149.34 / 149.45 / 149.66 | 139.55 / 139.59 / 139.70 | 407.17 / 409.61 / 412.49 |
| Δ | +0.6 % | ~0 % | ~0 % | −1 % |

The memo adds a thread-0 probe (`LoadPlan` + key reads + `__threadfence`) on every issue and
is otherwise flat: no measurable improvement anywhere, and a ~1 % slowdown at T=1/T=1024
consistent with probe overhead on a zero-hit path.

## Why no speedup (VERIFIED with hit/miss counters)

The per-device hit/miss counters (`g_issue_plan_memo_hits/misses`, printed at shutdown) were
read in a one-GPU diagnostic run (`/data/ljy/sb-planmemo/diag-{k1,k4}.log`,
`run_diag.sh`):

| phase | hits | misses | hit rate |
|---|---:|---:|---:|
| K=1 only (5 T interleaved round-robin, 3 reps) | **0** | 2580 | **0 %** |
| K=4 only (4 same-T requests per wave, 3 reps) | 4644 | 5418 | 46 % |

Two independent mechanisms defeat the hypothesis:

1. **K=1 — thrashing, never hits.** `sb_bench.py` measures K=1 latency at T∈{1,4,16,64,1024}
   INTERLEAVED round-robin, one request per T. `grid_rows == token_row_n == T`, so the key's
   `grid_rows` differs per T, and the single-entry-per-pc table can only remember ONE T's
   plan at a time. Consecutive K=1 requests always have a different T, so every issue is a
   cold miss (hits = 0). The recomputation the memo was meant to skip is never reached twice
   with the same key.
2. **K=4 — hits, but not on the critical path.** Within one K=4 wave the 4 requests share the
   same T, so the 2nd–4th request hit (~75 % within-wave). But with 4 blocks in flight the
   issuer's serial plan work overlaps worker compute, so skipping it does not reduce
   throughput (issuer is not the throughput bottleneck).

The H6 premise — that the K=1 scale the ~122 us thread-0 recomputation sits on the latency
critical path and can be removed by memoization at K=1 — is therefore **REFUTED** by the
interleaved benchmark protocol: the memo is never exercised at K=1, and at K=4 it is off the
critical path.

## Gates

Full 4-GPU `scripts/run_gates.sh --arch sm_89 --gpus "0 1 2 3" --no-build` on `7f0d720`
(`/data/ljy/sb-planmemo/gates-run.log`, `/data/ljy/sb-planmemo/gates-gpu.log`, loadavg 64–77).
ALL GATES PASS (20/20):

```
 GATE               STATE      DETAIL
 datablock          PASS       18 passed, 0 failed
 workerop           PASS       5 passed, 0 failed
 expert_ffn         PASS       max err within tol
 model_format        PASS       4 passed, 0 failed
 sdk_layer_shape     PASS       14 passed, 0 failed
 sdk_workerop        PASS       6 passed, 0 failed
 sdk_sop             PASS       9 passed, 0 failed
 sdk_coord           PASS       9 passed, 0 failed
 graph_runtime       PASS       3 passed, 0 failed
 group_runtime       PASS       3 passed, 0 failed
 pipeline            PASS       42 passed, 0 failed
 sop                 PASS       49 passed, 0 failed
 sop_unsupported     PASS       49 passed, 0 failed
 runtime_api         PASS       23 passed, 0 failed
 denseweight         PASS       19 passed, 0 failed
 sop_gate            PASS       8 passed, 0 failed
 wheel               PASS       23 passed, 0 failed, 0 blocked
 movement            PASS       25 passed, 0 failed, 1 blocked
 step6p5             PASS       31 passed, 0 failed
 coord               PASS       16 cases
 ALL GATES PASS
```

## Verdict

- **VERIFIED**: correctness — every A/B and diagnostic output is bit-identical to the dev
  reference (`bit=True`, `all_bit_identical=True`, `max_rel_rms_relative_delta=0.0`).
- **VERIFIED**: the memo mechanism works exactly as designed — it hits precisely when the
  same `(pc, grid_rows, input_cols, version, epoch)` recurs (0 % K=1 interleaved, 46 % K=4),
  and a hit reproduces the miss bit-for-bit.
- **REFUTED (measurement)**: no end-to-end improvement; T=1 is +1.1 % (worse), K=1/T=4/T=64
  and K=4 are flat. The H6 speedup does not materialize because the interleaved-T benchmark
  never re-hits a K=1 entry (thrashing) and K=4 issuer work is overlapped.
- **LIMITATION (HYPOTHESIS for a follow-up)**: a single entry per pc keyed by `grid_rows`
  cannot survive the round-robin T interleaving. A working H6 would need either (a) one entry
  per (pc, grid_rows) — e.g. a small set-associative or 2–3-way table — or (b) measurement
  that repeats each T back-to-back, or (c) keying the TILE PLAN by `node_kind` (shared across
  the 64 layers, which differ only in `layer_idx`→weights) while keying only the weight
  resolution by pc.

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-29 | IssuePlanMemo: device-global table, key/probe/hit/miss/commit, compile switch | `3ec744f` | — |
| 2026-09-29 | build (pyshim + profile-pyshim + op-body-bench) on gpu_node | — | `/data/ljy/sb-planmemo/build.log` (0 errors) |
| 2026-09-29 | boundary lints OK (core_model_boundary, sdk_boundary_lint) | — | run output |
| 2026-09-29 | A/B planmemo×3 vs h5b×3 (one `gpu run`) — all bit-identical, no speedup | — | `/data/ljy/sb-planmemo/{planmemo,h5b}-?.json/.log` |
| 2026-09-29 | hit/miss counters + diagnostic (K=1 hits=0/2580, K=4 hits=4644/5418) | `7f0d720` | `/data/ljy/sb-planmemo/diag-{k1,k4}.log` |
| 2026-09-29 | full 4-GPU gates ALL PASS 20/20 on `7f0d720` | `7f0d720` | `/data/ljy/sb-planmemo/gates-run.log` |