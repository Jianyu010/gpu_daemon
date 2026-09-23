# Issue #172 — GEMM cost-table re-measurement (post-#178)

**Date:** 2026-09-21
**Branch:** `perf/regen-gemm-cost-table` (based on `dev` @ `a349311`)
**Node:** gpu_node, NVIDIA L20X (`sm_89`), CUDA 13.0. Run under `gpu run --gpus 1`.
**Commit measured:** `a349311` — PR #178, "GEMM WorkerOP 全量 cp.async K 循环流水线".

## Why this exists

`models/sop/qwen3_6_27b_dense/qwen_tiling.cuh` carries a per-op cost table
(`GemmTimesUs10`) that `CostDrivenGemmTiling` uses to pick between thin row tiles
(1/2/4/8/16 rows × 256 cols) and the staged 128×128 kernel. The 2026-09-18 numbers
priced the five GEMM bodies **before** PR #178 rewrote them with a cp.async
double-buffered K loop and raised `kWorkerSmemBytes` 40960 → 57344. PR #178 did not
touch `qwen_tiling.cuh`, so `r128c128` (and several thin entries) priced the bodies at
their pre-#178 cost and the thin/staged crossover was selected from stale data.

## Field semantics (confirmed against the source)

`GemmTimesUs10 { r1, r2, r4, r8, r13, r16, r128c128 }` holds the per-job body time in
**tenths of a microsecond** (`Us10` = µs × 10). The units are relative in the cost
expression (`waves * per-job-time`, see `CostDrivenGemmTiling`), but the benchmark
`op_body_bench` prints `us_job_med` in µs, so each table entry is
`round(median_µs × 10)`.

- `r1 … r16` price the thin jobs at **rows 1 / 2 / 4 / 8 / 13 / 16 × 256 cols**
  (`ThinTimeUs10` maps `realized_rows` to the nearest bucket; `kThinRows` =
  `{1,2,4,8,16}`).
- `r128c128` prices the staged **128 × 128** job.

Both are "one job per worker": one column tile of one row tile, 80 workers
(`kListGroupCap = kWorkersPerDevice = 80`), BF16 weights / F32 activations. The
production `TileQuery` feeds `rows` = token count, `cols` = N dim, `n_workers = 80`.

## Measurement protocol

```
export PATH=/usr/local/cuda/bin:$PATH
make ARCH=sm_89 op-body-bench
gpu run --gpus 1 -- ./build/op_body_bench \
  --ops gate_up,down_accum,gdn_input_proj,out_proj_accum,qkv_proj,fa_out_proj_accum \
  --shapes 1x256,2x256,4x256,8x256,13x256,16x256,128x128 \
  --rounds 5 --label a349311 --ctas 80 --window-ms 1200
```

Notes:

- The benchmark has **no `--list-ops` / `--help` flags**; the op list is the fixed
  `kOps[]` catalog in `scripts/benchmark/op_body_bench.cu` and the flags are
  `--gpu --ops --shapes --ctas --rounds --window-ms --label`. (`op_body_catalog.cuh`
  / `op_body_report.py` named in the issue are not present in the tree; the catalog
  and report are inlined in `op_body_bench.cu`.)
- Five rounds per (op, shape); the table takes the **median across rounds**.
- Intra-round spread was ≤ ~1% (see the log); no op failed (`failed == 0` for all 210
  cells).

## Raw CSV

On gpu_node:

- `/data/ljy/worktrees/t8-costtable/issue172-remesure/op_body_bench_a349311.csv` (211
  lines: header + 6 ops × 7 shapes × 5 rounds)
- `/data/ljy/worktrees/t8-costtable/issue172-remesure/op_body_bench_a349311.log`
  (full stdout incl. the per-op median summary)

## Old vs new table

Units are tenths of a microsecond (`Us10`). `old → new`.

| tiling fn / op | r1 | r2 | r4 | r8 | r13 | r16 | r128c128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GateUpTiling (gate_up) | 2093→2116 | 2394→2451 | 2935→3284 | 3858→4160 | 7091→7385 | 7103→7389 | 17971→13594 |
| DownTiling (down_accum) | 3708→3792 | 5357→4875 | 7515→7232 | 11595→12020 | 33072→34085 | 33227→34175 | 37725→24351 |
| GdnInputTiling (gdn_input_proj) | 1498→1319 | 1772→1728 | 2597→2594 | 4071→3926 | 10761→15682 | 10768→15707 | 26007→7145 |
| OutProjTiling (out_proj_accum) | 1506→1304 | 2020→1952 | 2732→2731 | 4038→4550 | 12570→14023 | 12608→14041 | 22201→8633 |
| QkvTiling (qkv_proj) | 1765→1270 | 2093→1683 | 2447→2540 | 4077→3816 | 12028→15641 | 12053→15666 | 26018→7131 |
| FaOutTiling (fa_out_proj_accum) | 1515→1286 | 1998→1717 | 2957→2828 | 4753→4408 | 13454→12646 | 13494→12665 | 22065→8711 |

Median µs measured this session (rounds → median → `Us10`):

| op | r1 | r2 | r4 | r8 | r13 | r16 | r128c128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| gate_up | 211.6 | 245.1 | 328.4 | 416.0 | 738.5 | 738.9 | 1359.4 |
| down_accum | 379.2 | 487.5 | 723.2 | 1202.0 | 3408.5 | 3417.5 | 2435.1 |
| gdn_input_proj | 131.9 | 172.8 | 259.4 | 392.6 | 1568.2 | 1570.7 | 714.5 |
| out_proj_accum | 130.4 | 195.2 | 273.1 | 455.0 | 1402.3 | 1404.1 | 863.3 |
| qkv_proj | 127.0 | 168.3 | 254.0 | 381.6 | 1564.1 | 1566.6 | 713.1 |
| fa_out_proj_accum | 128.6 | 171.7 | 282.8 | 440.8 | 1264.6 | 1266.5 | 871.1 |

The staged `r128c128` collapses for the five rewritten bodies (gate_up / gdn_input_proj
/ out_proj_accum / qkv_proj / fa_out_proj_accum): −24% … −73%. `down_accum` — the one
body that already used the pipelined K loop before #178 — also drops (−35%), but its
thin entries move less, so its crossover barely shifts (see below). Thin `r13`/`r16`
rise for the rewritten bodies (e.g. gdn_input_proj r13 +46%), which is the cp.async
staging overhead showing up at small row counts.

## Decision-change analysis

The production token counts are **4 / 32 / 64 / 1024 / 10000**. Old → new rectangle,
with changes marked:

| op | 4 | 32 | 64 | 1024 | 10000 |
|---|---|---|---|---|---|
| gate_up | 4x256 | 16x256 | **8x256→128x128** | 128x128 | 128x128 |
| down_accum | 1x256 | 8x256 | 8x256 | 128x128 | 128x128 |
| gdn_input_proj | 4x256 | **8x256→128x128** | **8x256→128x128** | 128x128 | 128x128 |
| out_proj_accum | 1x256 | 8x256 | **8x256→128x128** | 128x128 | 128x128 |
| qkv_proj | 4x256 | 8x256 | **8x256→128x128** | 128x128 | 128x128 |
| fa_out_proj_accum | 1x256 | 8x256 | **8x256→128x128** | 128x128 | 128x128 |

**Six production decisions change**, all thin → staged:

- `gate_up` @ 64 tokens: `8x256 → 128x128`
- `gdn_input_proj` @ 32 and 64 tokens: `8x256 → 128x128`
- `out_proj_accum`, `qkv_proj`, `fa_out_proj_accum` @ 64 tokens: `8x256 → 128x128`
- `down_accum`: **no production decision changes**.

The changes are all in the same direction — the rewritten staged 128×128 kernel got so
much cheaper that its crossover with the thin row tiles moved down. First row count at
which the staged candidate is chosen, old → new:

| op | old first-staged | new first-staged |
|---|---:|---:|
| gate_up | 81 | 57 |
| down_accum | 97 | 65 |
| gdn_input_proj | 113 | 25 |
| out_proj_accum | 161 | 49 |
| qkv_proj | 217 | 33 |
| fa_out_proj_accum | 129 | 49 |

`down_accum`'s crossover moves (97 → 65) but lands between the production row counts
(64 and 1024), so no production decision is affected. `out_proj_accum` and `qkv_proj`
also show a transient 4-vs-8 thin reordering around rows 9–48 (r8 rose relative to r4
for `out_proj_accum` / `qkv_proj`); this is a small-row effect and touches no production
row count.

These are cost-model selections only — this task does **not** run the end-to-end
prefill A/B (that is a separate job). The table and the decision analysis are the
deliverable.
