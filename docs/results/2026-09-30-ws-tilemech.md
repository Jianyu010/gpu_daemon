# ws-tilemech — is the T=16/T=64 gain of 240 workers a TILING effect, and does it transfer to production?

Branch `claude/ws-tilemech` (cut from `origin/claude/worker-size` @ `f440627`). Session prompt:
`docs/superpowers/prompts/2026-09-30-hplaptop-ws-tilemech.txt`. Job `ws-tilemech` (hp-laptop).

## Summary

- **Status:** DONE
- **H-M (mechanism)** — the T=16/T=64 gain of `lb2w240` is a tiling effect: **REFUTED**. Feeding
  `n_workers=240` to a 120-worker 128-register build (arm A) recovered only **17.2% (T=16)** and
  **9.8% (T=64)** of the lb2w240 gain (vs lb2w120), far below the <30% refutation bar. The gain
  requires the extra CTAs (240 real workers) executing the finer tiles concurrently, not just the
  tile choice.
- **H-P (production transfer)** — feeding `n_workers=240` to production (arm B, 255 regs, 120
  workers): **REFUTED** — no gain; a loss: T=1 +8.9%, T=4 **+39.3%**, T=16 +13.4%, K=4 T=4
  **−34.8%**, K=4 T=32 −9.3%; only T=64 (−1.9%) and T=1024 (+0.2%) are flat. No candidate change is
  recommended.
- Branch `claude/ws-tilemech` (tip = this commit; substantive work + verdicts in `3f9913a`).
  Evidence: `/data/ljy/ws-tilemech/`.

## Facts (from `docs/results/2026-09-29-worker-size.md`, `/data/ljy/ws/w2b/summary.md`)

With identical 128-register code (same `--maxrregcount=128`), 240 workers vs 120 workers at
K=1: T=16 179.07 vs 286.48 ms (−37.5%), T=64 579.53 vs 826.05 ms (−29.8%); production (255 regs,
120 workers) is 173.95 / 568.07 ms. T=1 is the opposite: lb2w240 is +10.9% slower than lb2w120
(82.36 vs 74.27 ms). T=1024 still regresses (+182% vs dev).

The cost-driven GEMM tiling `CostDrivenGemmTiling` (models/sop/qwen3_6_27b_dense/qwen_tiling.cuh:149)
picks `tm` (thin row extent ∈ {1,2,4,8,16}) or the staged 128×128 tile by
`argmin(waves × cost_table_time)` with `waves = ceil(jobs / n_workers)`. `n_workers` enters the
`TileQuery` at BOTH construction sites:
- host: `include/core/host_side/graph_builder.cuh:321` `ResolveSopChoicesAtRows`
- device: `src/core/device_side/daemon/scheduler_daemons.cu:2700`
both write `(uint32_t)N_WORKERS_PER_DEVICE` (== `tapid::capacity::kWorkersPerDevice`, shipped 120).

The cost table (`GemmTimesUs10`) is the 2026-09-18 measurement at 120 workers and is NOT re-derived
with the worker count — the note at qwen_tiling.cuh:216 records that a re-measured table made things
worse at the shipped 120-worker setting and is tracked in issue #184.

W1/W2 register facts (worker-size doc): the 128-register code collapses on 16-row thin jobs (+216%,
gate_up 16×256 710→2244 µs) and on the gate_up 128×128 micro-tile (×6.8); the staged (≤64-col) bodies
fit 128 registers (≤ +7%).

## Hypotheses

### H-M (mechanism)

> The T=16/T=64 gain of `lb2w240` comes from the tile choices `n_workers=240` produces (smaller row
> tiles / thin instead of 128×128), not from the extra CTAs. Prediction: a 120-worker 128-register
> build whose tiling is FED n_workers=240 reproduces ≥ 70% of the lb2w240 gain at T=16 and T=64.
> Refuted if it recovers < 30%.

Mechanism in detail: with n_workers=240, `waves = ceil(jobs/240)`. For a stage whose 128×128 staged
tile would otherwise win at 120 workers (waves=1 because jobs<120), feeding 240 can flip the argmin
toward a thin tile (tm ∈ {1,2,4,8,16}) that now also fits in one wave but costs less per the cap-255
cost table — and at cap 128 the thin ≤16-row body is cheap while the 128×128 staged body (esp. gate_up
micro, ×6.8) is ruinously expensive. The T=16/T=64 shapes sit exactly at this crossover. T=1024 stays
regressed because the list-group cap (120) forces large row tiles regardless.

### H-P (production transfer, the valuable one)

> If H-M holds, feeding n_workers=240 to the PRODUCTION build (255 regs, 120 workers) may also help at
> mid T, because the cost table would then favour more, smaller jobs. Prediction: none — measure. Any
> gain must come with no loss at T=1/4 and T=1024 beyond spread.

## Plan

1. Doc with facts, hypotheses, plan (this file). Commit + push. ✓
2. Offline tile dump (CPU): a tiny host program that prints, for every Qwen GEMM and non-GEMM stage,
   the TileChoice / jobs / waves at rows ∈ {1,4,16,64,1024} and n_workers ∈ {120,240}. Table in this doc.
   Tool committed under scripts/benchmark/ with a make target.
3. Add measurement-only macro `TAPID_TILING_N_WORKERS` (default `N_WORKERS_PER_DEVICE`) used for the
   `n_workers` field of BOTH TileQuery constructions (host + device must agree). Shipped behaviour
   unchanged (default = 120). Commit + push.
4. Builds (CPU, no GPU needed): (A) lb2w120 + `-DTAPID_TILING_N_WORKERS=240`; (B) production flags +
   `-DTAPID_TILING_N_WORKERS=240`; (C) production + `-DTAPID_TILING_N_WORKERS=180`. References:
   `/data/ljy/worktrees/ws-base/build-c255` (prod), `ws-w2/build-lb2w120`, `ws-w2/build-lb2w240g`.
5. One `gpu run --gpus 1` reservation, interleaved ×3, `sb_bench` `--k1-tokens 1 4 16 64 --k1-repeats 5
   --k4-tokens 4 --k4-repeats 5`, arms: prod(c255), B, lb2w120, A, lb2w240g. Then one process each of
   prod and B at `--k1-tokens 1024 --k1-repeats 3 --k4-tokens 32 64 1024 --k4-repeats 3`. All outputs
   bit-identical or the arm is FAILED. Tables via sb_summary.py.
6. Verdicts H-M and H-P. If H-P shows a gain at some T with no loss elsewhere, state the exact candidate
   change (a cost-table/waves rule, not a hack) as a RECOMMENDATION only — do not change production
   defaults.

### Arm matrix (build flags)

| arm | build | workers | CTAs/SM | reg cap | tiling n_workers |
|---|---|---|---:|---|---:|
| prod | ws-base `build-c255` | 120 | 1 | 255 | 120 (shipped) |
| B | build-… `-DTAPID_TILING_N_WORKERS=240` | 120 | 1 | 255 | **240** |
| C | build-… `-DTAPID_TILING_N_WORKERS=180` | 120 | 1 | 255 | 180 |
| lb2w120 | ws-w2 `build-lb2w120` | 120 | 1 | 128 | 120 |
| A | build-… `--maxrregcount=128 -DTAPID_OMNI_MIN_BLOCKS_PER_SM=2 -DTAPID_TILING_N_WORKERS=240` | 120 | 1 (126≤132) | 128 | **240** |
| lb2w240 | ws-w2 `build-lb2w240g` | 240 | 2 | 128 | 240 (real) |

## Offline tile dump (CPU, step 2)

Tool `scripts/benchmark/tile_dump.cu` (`make tile-dump`, runs with no GPU; host registry mirrors fill at
static-init). It reproduces the host-side extent + tiling resolution of
`graph_builder.cuh::ResolveSopChoicesAtRows` exactly, sweeping only the `TileQuery.n_workers` field
over {120, 240} with `kListGroupCap` and the cost table held at shipped values. Full raw dump:
`/data/ljy/ws-tilemech/tile_dump.txt` (commit `33fb7a2`). Below, the tile **changes** between
n_workers 120 → 240 at rows 16 and 64 (the rows with the W2 gain); rows 1/4/1024 differ only where noted.

### rows = 16 (the −37.5% W2 gain row)

| stage | nw=120 | nw=240 | change at cap 128 |
|---|---|---|---|
| gate_up | 16×256 thin (68 jobs, 1 wave) | 8×256 thin (136 jobs, 1 wave) | **16-row thin → 8-row**: the 16-row thin chain collapses +216% at 128 regs (W1) |
| qkv_proj | 8×256 thin (112 jobs) | 16×64 staged (224 jobs) | thin 8-row → **staged 16-row 64-col** (staged fits 128 regs, ≤ +7%) |
| gdn_input_proj | 4×256 thin (260 jobs, 3 waves) | 8×256 thin (130 jobs, 1 wave) | 3 waves → 1 wave; 4→8 rows |
| down_accum | 16×48 staged (107 jobs) | 16×24 staged (214 jobs) | staged narrower (no reg cost either way) |
| out_proj_accum | 16×48 staged (107 jobs) | 16×24 staged (214 jobs) | staged narrower |

### rows = 64 (the −29.8% W2 gain row)

| stage | nw=120 | nw=240 | change at cap 128 |
|---|---|---|---|
| down_accum | 4×256 thin (320 jobs, 3 waves) | 8×256 thin (160 jobs, 1 wave) | 4-row thin → 8-row thin; 3→1 wave |
| out_proj_accum | 4×256 thin (320 jobs, 3 waves) | 8×256 thin (160 jobs, 1 wave) | 4-row thin → 8-row thin; 3→1 wave |
| fa_out_proj | 4×256 thin (320 jobs, 3 waves) | 8×256 thin (160 jobs, 1 wave) | 4-row thin → 8-row thin; 3→1 wave |
| gate_up | 8×256 (544 jobs, 5 waves) | 8×256 (544 jobs, 3 waves) | same tile, fewer waves (extra-CTA effect) |
| qkv_proj | 8×256 (448 jobs, 4 waves) | 8×256 (448 jobs, 2 waves) | same tile, fewer waves |

### rows = 1 / 4 / 1024 (no tile change, or a change that hurts at T=1)

- rows=1: every GEMM tile is IDENTICAL at 120 vs 240 (the 240 build only narrows the *staged* tiles
  down/out_proj/fa_out/qkv 48→24 cols, which W2 measured as wall-neutral); the T=1 +10.9% loss of lb2w240
  is therefore NOT a tiling effect — consistent with the W2 "unexplained T=1 loss" note and with
  `ws-t1prof` (a separate job).
- rows=4: gate_up 4×256→2×256, gdn_input 4→2 rows, qkv 2×256→4×64 staged; down/out_proj staged narrower.
- rows=1024: every GEMM tile is 128×128 at BOTH 120 and 240 (only waves halve) — so feeding n_workers=240
  cannot rescue T=1024 at 128 regs; the +182% regression is a real 128-reg cost, not a tiling artifact.

### Reading (offline, no GPU)

Feeding `n_workers=240` changes the cost-driven GEMM choices exactly where W2 measured the gain: at T=16
the collapse-prone 16-row thin bodies (gate_up) and 4-row-thin gdn_input are replaced by 8-row thin /
16-row staged; at T=64 the 4-row thin down/out_proj/fa_out become 8-row thin and drop from 3 waves to 1.
This is precisely the set of bodies W1 showed collapsing at 128 registers. The offline mechanism is
consistent with H-M; the A/B (step 5) now tests whether a 120-worker 128-reg build fed n_workers=240
reproduces the gain (i.e. the tile choice, not the extra CTAs, is the cause).

## A/B measurements (step 5)

One `gpu run --gpus 1` (GPU 7, 2026-09-30 14:02:59 → 14:30:18, loadavg 40–94 during the run; the box
was busy). `run_ws_tilemech.sh`, 5 arms interleaved ×3, fresh process each, then prod+B at T=1024 /
K=4 32/64/1024. **Every output of every process bit-identical to `/data/ljy/sb/base/ref`
(`all_bit_identical` true, `max_rel_rms_relative_delta` 0.0).** References reproduce W2 within 0.3%
(lb2w120 T=16 286.46 vs 286.48, lb2w240 178.89 vs 179.07).

Table = median of the 3 per-process medians [per-process medians], `sb_summary.py`, `--ref prod`
(`/data/ljy/ws-tilemech/summary-vs-prod.txt`):

| arm | K=1 T=1 ms | T=4 | T=16 | T=64 | K=4 T=4 tok/s | bit-identical |
|---|---:|---:|---:|---:|---:|---|
| prod | 67.34 [67.52/67.34/67.01] | 86.57 | 173.97 | 570.29 | 88.03 | yes |
| **B** (prod + nw=240) | 73.33 (**+8.9%**) | 120.58 (**+39.3%**) | 197.35 (**+13.4%**) | 559.64 (−1.9%) | 57.41 (**−34.8%**) | yes |
| lb2w120 | 74.59 (+10.8%) | 96.78 (+11.8%) | 286.46 (+64.7%) | 827.19 (+45.0%) | 77.22 (−12.3%) | yes |
| **A** (lb2w120 + nw=240) | 80.07 (+18.9%) | 128.78 (**+48.8%**) | 267.94 (+54.0%) | 803.00 (+40.8%) | 53.53 (−39.2%) | yes |
| lb2w240 | 82.41 (+22.4%) | 97.34 (+12.4%) | 178.89 (+2.8%) | 581.49 (+2.0%) | 82.57 (−6.2%) | yes |

Big-T (`/data/ljy/ws-tilemech/big/summary.txt`): K=1 T=1024 prod 2935.43 vs B 2940.63 (+0.2%, flat);
K=4 T=32 149.33 vs 135.43 (−9.3%); T=64 139.45 vs 148.65 (+6.6%); T=1024 413.84 vs 412.26 (−0.4%).
Bit-identical.

### H-M verdict — REFUTED

Recovery of the lb2w240 gain by A (fed n_workers=240, 120 real workers, 128 regs), vs lb2w120:

| metric | lb2w120 | A | lb2w240 | A recovery of the gain |
|---|---:|---:|---:|---:|
| T=16 ms | 286.46 | 267.94 | 178.89 | (286.46−267.94)/(286.46−178.89) = **17.2%** |
| T=64 ms | 827.19 | 803.00 | 581.49 | (827.19−803.00)/(827.19−581.49) = **9.8%** |

A recovers 9.8–17.2% of the gain, below the 30% refutation bar (and nowhere near 70%). A is actually
WORSE than lb2w120 at T=1 (+7.3%) / T=4 (+33.1%) / K=4 T=4 (−30.7%): the finer tiles the tiler picks
(8×256 gate_up = 136 jobs, 16×64 qkv = 224 jobs, etc.) were chosen under `waves = ceil(jobs/240)`, but
with only 120 real workers they fall into 2 waves, so the cheaper-per-job tiles just queue. The gain of
lb2w240 is **not a tiling effect**: it needs the 240 extra CTAs to execute the finer tiles concurrently.
The cost model's `waves = ceil(jobs/n_workers)` is coherent only when the tiler's `n_workers` equals the
launched worker count — lying to it (the whole point of the macro) produces sub-optimal tilings at the
real worker count.

### H-P verdict — REFUTED (no gain, a loss)

Arm B (production, 255 regs, 120 workers, tiler fed n_workers=240) is slower than production at every
small/mid T and at K=4: T=1 +8.9%, T=4 +39.3%, T=16 +13.4%, K=4 T=4 −34.8%, K=4 T=32 −9.3%; flat only
at T=64 (−1.9%) and T=1024 (+0.2%). At 255 regs there is no 128-reg collapse for the tiler to avoid, so
feeding n_workers=240 only distorts the wave count and makes the cost model pick sub-optimal (finer, more
numerous) tiles at 120 workers. The valuable direction is not "feed a different n_workers to the tiler"
but "grow the real worker count" (already measured, W2, and separately profiled by `ws-t1prof`). No
candidate change is recommended; production defaults stay unchanged.

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-30 | branch `claude/ws-tilemech`; doc with facts + H-M/H-P + plan | (this commit) | — |

| 2026-09-30 | step 2 offline tile dump (tile_dump.cu): tile choices at nw 120/240; mechanism consistent with H-M | `33fb7a2` | `/data/ljy/ws-tilemech/tile_dump.txt` |
| 2026-09-30 | step 3 TAPID_TILING_N_WORKERS macro (host graph_builder.cuh + device scheduler_daemons.cu), default unchanged | `26fc146` | — |
| 2026-09-30 | step 4 builds A/B/C complete (reg confirmed: A omni_entry 128 / PersistentCore 126, B omni_entry 255 / PersistentCore 205); run queued | `d7154cf` | `/data/ljy/ws-tilemech/build-{A,B,C}.log` |
| 2026-09-30 | step 5 one `gpu run` (GPU 7, 14:02:59–14:30:18, loadavg 40–94): 5 arms ×3 interleaved + big-T, all bit-identical; H-M REFUTED (A recovers 9.8–17.2%), H-P REFUTED (B loses up to −39%/−35%) | this commit | `/data/ljy/ws-tilemech/{summary-vs-prod.txt,summary-vs-lb2w120.txt,big/summary.txt}` |
