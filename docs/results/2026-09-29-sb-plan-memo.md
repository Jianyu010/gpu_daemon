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

H6 memoizes those results so a warm K=1 request skips the recomputation. Prediction
(from small-batch doc §"Line 3 — SOP boundary"): ≥ 30 us off each of 129 boundaries
(≈ 4 ms per T=1 request); refuted if T=1 improves < 2 ms.

## Design (implemented exactly)

A device-global `IssuePlanMemoEntry g_issue_plan_memo[MAX_PROGRAM_STEPS]` (one entry per
program pc), in `src/core/device_side/daemon/scheduler_daemons.cu`, gated by
`TAPID_ISSUE_PLAN_MEMO` (default ON; `-DTAPID_ISSUE_PLAN_MEMO=0` builds the old code).

Entry key = `{pc, grid_rows, input_cols, program->version (even seqlock snapshot),
weight_pool->desc_epoch}`. Entry value = `n_jobs_total` and, per stage: `rows / cols /
inner_dim`, `TileChoice`, `RuntimeStageShape` (= `stage_n_tiles`), and for DenseWeight
stages the resolved per-weight `pool.base`-relative `wt_offset[]` + `wt_dtype[]` +
`primary_weight_stride` (the `ResolveWeight` result the stamp uses). Nothing derived from
this request's `DataBlock`s (source/sink/work slabs, scoreboard, request id, reserved
sets, `expert_id`) is cached — the RoutedExpert/SharedExpert weight path still runs per
request.

Issue path: after the source is claimed, thread 0 probes the entry for `pc`. On a HIT it
copies the entry into `__shared__ memo_entry`, re-derives only the `SOP*` (the registry is
static per binary), skips the SOP validation + tile-plan loop + DenseWeight
`ResolveWeight` chain, and restores the cached values into the existing `__shared__` stage
arrays. On a MISS the existing code runs unchanged and threads the STAGED plan into
`memo_entry`; after a successful non-hit issue thread 0 commits it (values → key →
`__threadfence()` → `valid=1`), so a reader that observes `valid==1` never sees a torn
entry.

Invalidation: the key carries the program seqlock version (bumped by `set_program`) and the
weight-pool `desc_epoch` (bumped by weight re-bind), so both invalidate old entries. The
memo is restricted to the single-card program path (`tp_degree<=1`, `pp_stages<=1`) with no
combine window (`sop->has_combine==0` fall through to a normal miss); TP/PP and
`EmitPerSequence` firings never consult it. Multi-device and TP paths are therefore
untouched.

## Evidence / runs

- gpu_node worktree `/data/ljy/worktrees/sb-planmemo`, evidence `/data/ljy/sb-planmemo/`.
- Baseline A/B arm: `/data/ljy/worktrees/sb-h5b` (commit `e0c5c05`, read-only, ALREADY BUILT).
- Build (no GPU): `make ARCH=sm_89 -j32 tapid-pyshim tapid-profile-pyshim op-body-bench`
  → 0 errors (`/data/ljy/sb-planmemo/build.log`).
- Boundary lints: `core_model_boundary.sh` OK, `sdk_boundary_lint.sh` OK (step-8 self-
  containment skipped — no nvcc on the CPU-only lint run).

## A/B (planmemo vs h5b)

`gpu run --gpus 1 --wait 1d --timeout 3h` (TBD GPU/date), arms interleaved
planmemo, h5b, h5b, planmemo, planmemo, h5b, each a fresh process
`sb_bench.py --lib <wt>/build/libtapid_py.so --ref-dir /data/ljy/sb/base/ref
--k4-repeats 5` (ref dir read-only). Full A/B table + bit-identity below.

(TBD — filled after the run.)

## Gates

(TBD — filled after the 4-GPU run.)

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-29 | IssuePlanMemo: device-global table, key/probe/hit/miss/commit, compile switch | `3ec744f` | — |
| 2026-09-29 | build (pyshim + profile-pyshim + op-body-bench) on gpu_node | — | `/data/ljy/sb-planmemo/build.log` (0 errors) |
| 2026-09-29 | boundary lints OK (core_model_boundary, sdk_boundary_lint) | — | run output |