# ws-tilemech — is the T=16/T=64 gain of 240 workers a TILING effect, and does it transfer to production?

Branch `claude/ws-tilemech` (cut from `origin/claude/worker-size` @ `f440627`). Session prompt:
`docs/superpowers/prompts/2026-09-30-hplaptop-ws-tilemech.txt`. Job `ws-tilemech` (hp-laptop).

## Summary

- **Status:** RUNNING
- **H-M (mechanism)** — the T=16/T=64 gain of `lb2w240` is a tiling effect (fed n_workers=240), not
  extra CTAs: **pending** (offline tile dump done; A/B measurement queued).
- **H-P (production transfer)** — feeding n_workers=240 to the production build (255 regs, 120 workers)
  helps mid-T without loss elsewhere: **pending** (measurement queued).
- Branch + final commit: TBD. Evidence dir: `/data/ljy/ws-tilemech/`.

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

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-30 | branch `claude/ws-tilemech`; doc with facts + H-M/H-P + plan | (this commit) | — |

| 2026-09-30 | step 2 offline tile dump (tile_dump.cu): tile choices at nw 120/240; mechanism consistent with H-M | `33fb7a2` | `/data/ljy/ws-tilemech/tile_dump.txt` |
| 2026-09-30 | step 3 TAPID_TILING_N_WORKERS macro (host graph_builder.cuh + device scheduler_daemons.cu), default unchanged | `26fc146` | — |
| 2026-09-30 | step 4 builds A/B/C complete (reg confirmed: A omni_entry 128 / PersistentCore 126, B omni_entry 255 / PersistentCore 205); run queued | `d7154cf` | `/data/ljy/ws-tilemech/build-{A,B,C}.log` |
