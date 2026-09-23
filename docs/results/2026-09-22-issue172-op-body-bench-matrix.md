# Issue #172 — `op_body_bench` measurement matrix: two dimensions + occupancy (D7/B3)

**Date:** 2026-09-22
**Branch:** `work/xf` (HEAD `41d2a92`)
**Node:** gpu_node, 1× NVIDIA L20X (`sm_89`, 132 SMs), CUDA 13.0
**Run:** `gpu run --gpus 1 --timeout 2h --idle-timeout 0`

## Why this exists

The design doc requires every non-GEMM op to record "rows and columns per job …
active-worker count or occupancy proxy". The `op_body_bench` runs checked in so far
measured only `4x5120, 32x5120, 64x5120` — **one column width** (and a width, 5120,
that is *not* any production tile width; production is 256 / 128 / 2048), **no
occupancy column**. This has already bitten twice:

1. PR #180 picks `PointwiseRows == 8` with no fitted evidence; the existing matrix
   cannot distinguish 8 from 4 or 16.
2. Upstream priced the staged 128×128 GEMM tile with a single **M-independent**
   `r128c128` (`GemmTimesUs10`). Feeding the post-#178 re-measurement into the
   header made 64-token prefill **+20.66% worse** because three ops flipped on a
   table that cannot represent "a half-full 128-row tile costs nearly as much as a
   full one".

This task measures the matrix that was missing. It changes no tiling or cost-table
value — it only produces the data.

## What `op_body_bench` supports

CLI (read from source, `scripts/benchmark/op_body_bench.cu`):

```
--ops a,b,c  --shapes RxC,RxC  --ctas N  --rounds N  --window-ms N  --label L  --list-ops
```

`--list-ops` (host-only) reports the catalog contract. Recorded on gpu_node:

| operation | kind | in | wt | K | N | max_rows | col_align | constraint |
|---|---|---:|---:|---:|---:|---:|---:|---|
| gate_up | gemm | 1 | 2 | 5120 | 17408 | 128 | 1 | |
| down_accum | gemm | 2 | 1 | 17408 | 5120 | 128 | 1 | |
| gdn_input_proj | gemm | 1 | 2 | 5120 | 16480 | 128 | 1 | |
| out_proj_accum | gemm | 2 | 1 | 6144 | 5120 | 128 | 1 | |
| qkv_proj | gemm | 1 | 3 | 5120 | 14336 | 128 | 1 | |
| fa_out_proj_accum | gemm | 2 | 1 | 6144 | 5120 | 128 | 1 | |
| rmsnorm | rmsnorm | 1 | 1 | 5120 | 5120 | 128 | 5120 | full-row |
| gdn_conv_silu | gdn_conv | 1 | 1 | 16480 | 16480 | 128 | 1 | |
| gdn_scan_prep | gdn_scan_prep | 1 | 2 | 16480 | 16484 | 128 | 1 | |
| gdn_scan | gdn_scan | 1 | 0 | 16484 | 12288 | 10240 | 128 | row_beg=0 |
| gdn_gate_norm | gdn_gate_norm | 1 | 1 | 12288 | 6144 | 128 | 128 | |
| qk_norm_rope | qk_norm_rope | 1 | 2 | 14336 | 14336 | 128 | 256 | |
| full_attn_prefill | full_attn | 2 | 0 | 14336 | 6144 | 128 | 256 | |

Production tile widths for the non-GEMM stages (from
`models/sop/qwen3_6_27b_dense/qwen_tiling.cuh`):

| stage | tiling fn | production `tile_cols` |
|---|---|---|
| rmsnorm | `D1Tiling` (RowReduce) | 5120 (full row) |
| gdn_conv_silu | `PointwiseTiling` | 256 |
| gdn_scan_prep | `PointwiseTiling` | 256 |
| gdn_scan | `GdnScanTiling` | 128 (one value head) |
| gdn_gate_norm | `ReductionTiling(128)` | 128 |
| qk_norm_rope | `ReductionTiling(8·256)` | 2048 |
| full_attn_prefill | `D1Tiling` (Uniform) | 256 |

`PointwiseRows` (`qwen_tiling.cuh:43`) feeds `gdn_conv_silu`, `gdn_scan_prep`
(via `PointwiseTiling`) **and** `gdn_gate_norm`, `qk_norm_rope` (via
`ReductionTiling`). It returns `min(rows, 8)` clamped up to
`ceil(rows / kListGroupCap)`, so **8 is the chosen rows-per-job at 32 and 64 tokens**.

## Current matrix vs new matrix

| axis | current (checked-in) | new (this task) |
|---|---|---|
| non-GEMM rows | `{4, 32, 64}` | `{1, 2, 4, 8, 16, 32, 64}` |
| non-GEMM cols | single `{5120}` (a shared "comparison width", not a production tile) | per-op production set: `128 / 256 / 2048` + each op's full width + intermediates |
| GEMM | `{1,2,4,8,13,16}×256` + `128×128` (cost table only) | staged M-curve `{8,16,32,64,128}×128` |
| rounds | 3 | 5 |
| occupancy column | absent | present (`occupancy_ctas`, `peak_concurrent_ctas`) |
| workers | 80 | 120 (`--ctas 120`, matches `kWorkersPerDevice`) |

Column sets measured per op (all validated against `col_align` / `full_width`):

| op | columns measured |
|---|---|
| rmsnorm | 5120 (full-width only) |
| gdn_conv_silu | 128, 256, 512, 2048, 16480 |
| gdn_scan_prep | 128, 256, 512, 2048, 16484 |
| gdn_scan | 128, 256, 512, 2048, 12288 |
| gdn_gate_norm | 128, 256, 512, 2048, 6144 |
| qk_norm_rope | 256, 512, 1024, 2048, 14336 |
| full_attn_prefill | 256, 512, 1024, 2048, 6144 |

## Occupancy

Added to the benchmark (`scripts/benchmark/op_body_bench.cu`): for each run it
queries `cudaOccupancyMaxActiveBlocksPerMultiprocessor` on the body kernel at its
fixed 40960-byte dynamic-smem reservation, multiplies by `multiProcessorCount`, and
prints both that ceiling and a device-measured `peak_concurrent_ctas` (an atomic
count of resident CTAs entering the persistent body loop).

```
meta,registered_shared_memory_bytes,40960
meta,worker_cta_geometry,16x16
meta,requested_ctas,120
meta,occupancy_blocks_per_sm,1
meta,multi_processor_count,132
meta,occupancy_ctas,132
```

- The body kernel fits **1 CTA/SM** at 256 threads × 40960 B smem (register-bound),
  so the theoretical residency ceiling is **132 CTAs** on this L20X.
- `peak_concurrent_ctas` is therefore `min(jobs, 120, 132)`; it equals `jobs` when
  the stage has fewer than 120 jobs and 120 when it has more.
- Consequence for "can this tile fill the machine": a stage is machine-limited only
  once `jobs ≥ 120`; below that, `peak_concurrent_ctas == jobs` and the 12 CTAs of
  headroom (132 − 120) are never used.

## Full 2-D results — median `us/job` over 5 rounds

Zero failures across all 247 cells × 5 rounds (1235 samples). Spread is the
min..max of the 5 per-round medians.

### Non-GEMM ops (rows × columns)

**rmsnorm** (full width only):

| rows | 5120 |
|---:|---:|
| 1 | 5.8 |
| 2 | 7.3 |
| 4 | 9.1 |
| 8 | 10.5 |
| 16 | 18.8 |
| 32 | 35.0 |
| 64 | 68.8 |

**gdn_conv_silu**:

| rows | 128 | 256 | 512 | 2048 | 16480 |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.7 | 2.7 | 3.1 | 5.5 | 31.7 |
| 2 | 2.7 | 3.2 | 4.1 | 9.5 | 67.7 |
| 4 | 3.4 | 4.4 | 6.6 | 19.5 | 165.1 |
| 8 | 4.7 | 7.1 | 11.9 | 44.6 | 368.9 |
| 16 | 7.3 | 12.4 | 22.5 | 97.2 | 793.5 |
| 32 | 12.6 | 23.1 | 47.3 | 197.3 | 1605.4 |
| 64 | 23.5 | 47.5 | 98.5 | 394.2 | 3306.0 |

**gdn_scan_prep**:

| rows | 128 | 256 | 512 | 2048 | 16484 |
|---:|---:|---:|---:|---:|---:|
| 1 | 10.0 | 10.0 | 10.2 | 11.5 | 31.4 |
| 2 | 14.1 | 14.4 | 15.0 | 17.2 | 55.4 |
| 4 | 16.3 | 16.7 | 17.8 | 25.8 | 99.5 |
| 8 | 22.7 | 23.9 | 26.4 | 41.5 | 183.3 |
| 16 | 40.4 | 42.9 | 48.0 | 78.1 | 366.8 |
| 32 | 77.2 | 82.3 | 92.3 | 151.6 | 721.2 |
| 64 | 151.1 | 161.2 | 181.1 | 301.5 | 1457.0 |

**gdn_scan**:

| rows | 128 | 256 | 512 | 2048 | 12288 |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.4 | 10.2 | 17.6 | 60.3 | 351.4 |
| 2 | 8.9 | 15.4 | 27.5 | 100.4 | 596.1 |
| 4 | 14.1 | 25.0 | 47.8 | 185.9 | 1083.6 |
| 8 | 24.0 | 45.4 | 88.0 | 343.2 | 2099.2 |
| 16 | 44.8 | 86.0 | 169.5 | 694.0 | 4027.6 |
| 32 | 86.3 | 168.8 | 336.2 | 1380.8 | 8046.6 |
| 64 | 169.9 | 338.1 | 674.7 | 2719.8 | 16442.8 |

**gdn_gate_norm**:

| rows | 128 | 256 | 512 | 2048 | 6144 |
|---:|---:|---:|---:|---:|---:|
| 1 | 4.4 | 4.8 | 7.4 | 22.6 | 63.3 |
| 2 | 4.8 | 7.4 | 12.4 | 43.0 | 174.4 |
| 4 | 7.4 | 12.4 | 22.6 | 84.9 | 392.4 |
| 8 | 12.5 | 22.6 | 43.1 | 247.3 | 782.1 |
| 16 | 22.7 | 43.1 | 93.7 | 521.8 | 1589.3 |
| 32 | 45.7 | 97.8 | 247.8 | 1063.5 | 3148.1 |
| 64 | 100.1 | 243.1 | 528.6 | 2109.6 | 6387.6 |

**qk_norm_rope**:

| rows | 256 | 512 | 1024 | 2048 | 14336 |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.8 | 6.3 | 6.7 | 8.2 | 24.6 |
| 2 | 9.4 | 10.4 | 12.3 | 14.7 | 54.2 |
| 4 | 26.3 | 28.3 | 32.4 | 40.7 | 109.6 |
| 8 | 62.5 | 65.4 | 69.7 | 82.0 | 218.2 |
| 16 | 123.8 | 128.5 | 139.4 | 164.1 | 439.6 |
| 32 | 243.8 | 254.6 | 276.7 | 321.6 | 867.6 |
| 64 | 486.1 | 507.2 | 551.4 | 652.0 | 1753.6 |

**full_attn_prefill**:

| rows | 256 | 512 | 1024 | 2048 | 6144 |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.2 | 8.5 | 15.0 | 28.0 | 85.8 |
| 2 | 5.6 | 9.3 | 16.5 | 32.9 | 112.7 |
| 4 | 6.3 | 10.7 | 19.5 | 44.8 | 133.2 |
| 8 | 8.0 | 15.0 | 29.0 | 57.0 | 166.7 |
| 16 | 16.3 | 32.5 | 63.5 | 124.5 | 370.3 |
| 32 | 43.2 | 84.4 | 165.9 | 332.1 | 987.0 |
| 64 | 128.9 | 255.3 | 508.2 | 1011.6 | 3038.8 |

### Spread

Round-to-round spread (min..max of the 5 per-round medians) is ≤ ~3% for nearly
every cell. The exceptions are the longest jobs, where GPU clock/throttle noise
shows up: `gdn_gate_norm` 2048 (17.8%) and 6144 (7.1%), `full_attn_prefill` 256
(8.8%), `qk_norm_rope` 512/2048 (~6%), `gdn_scan_prep` 16484 (4.8%). The
production-width cells relevant to the analysis below are tight: `gdn_conv_silu`
256 ≤0.2%, `gdn_scan_prep` 256 ≤0.6%, `gdn_gate_norm` 128 ≤0.4%,
`qk_norm_rope` 2048 ≤6.1%.

## `PointwiseRows` — is 8 right?

Metric: for a stage of `T` tokens × `N` columns, tile columns at the production
width, then `jobs = ceil(T/R) · ceil(N/tile_cols)`, `waves = ceil(jobs / 120)`,
`cost(R) = waves · us_per_job(R, tile_cols)`. Candidate rows-per-job
`R ∈ {1,2,4,8,16,32}`. `*` marks the argmin. Values in µs.

Production token counts are 4 / 32 / 64 / 1024 / 10000 (`kListGroupCap = 120`).
At `T ≥ 1024` the capacity floor `ceil(T/120)` is 9 / 84, so any `R < 9` is
infeasible (it would need more than 120 row lists); the feasible candidates at
T=1024 are the measured `{16, 32}`.

**gdn_conv_silu** (tile_cols 256, col_tiles 65):

| T | R1 | R2 | R4 | R8 | R16 | R32 | argmin |
|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 8.1 | 6.4 | 4.4* | 7.1 | 12.4 | 23.1 | **4** |
| 32 | 48.6 | 28.8 | 22.0 | 21.3* | 24.8 | 23.1 | **8** |
| 64 | 94.5 | 57.6 | 39.6 | 35.5* | 37.2 | 46.2 | **8** |
| 1024 | — | — | — | — | 434.0 | 415.8* | **32** (floor 9) |

**gdn_scan_prep** (tile_cols 256, col_tiles 65):

| T | R1 | R2 | R4 | R8 | R16 | R32 | argmin |
|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 30.0 | 28.8 | 16.7* | 23.9 | 42.9 | 82.3 | **4** |
| 32 | 180.0 | 129.6 | 83.5 | 71.7* | 85.8 | 82.3 | **8** |
| 64 | 350.0 | 259.2 | 150.3 | 119.5* | 128.7 | 164.6 | **8** |
| 1024 | — | — | — | — | 1501.5 | 1481.4* | **32** (floor 9) |

**gdn_gate_norm** (tile_cols 128, col_tiles 48):

| T | R1 | R2 | R4 | R8 | R16 | R32 | argmin |
|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 8.8 | 4.8* | 7.4 | 12.5 | 22.7 | 45.7 | **2** |
| 32 | 57.2 | 33.6 | 29.6 | 25.0 | 22.7* | 45.7 | **16** |
| 64 | 114.4 | 62.4 | 51.8 | 50.0 | 45.4* | 45.7 | **16** |
| 1024 | — | — | — | — | 590.2* | 594.1 | **16** (floor 9) |

**qk_norm_rope** (tile_cols 2048, col_tiles 7):

| T | R1 | R2 | R4 | R8 | R16 | R32 | argmin |
|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 8.2* | 14.7 | 40.7 | 82.0 | 164.1 | 321.6 | **1** |
| 32 | 16.4 | 14.7* | 40.7 | 82.0 | 164.1 | 321.6 | **2** |
| 64 | 32.8 | 29.4* | 40.7 | 82.0 | 164.1 | 321.6 | **2** |
| 1024 | 492.0 | 441.0* | 610.5 | 656.0 | 656.4 | 643.2 | **2** (floor 9) |

### Answer

**8 is correct for exactly two of the four ops, and only at 32/64 tokens.**

- `gdn_conv_silu`, `gdn_scan_prep` (the two true pointwise ops, 256-col tiles):
  argmin is **8** at T=32 and T=64 (and 4 at T=4, which `PointwiseRows` already
  returns via `min(rows, 8)`). **8 is right here.**
- `gdn_gate_norm` (128-col reduction): argmin is **16**, not 8, at T=32 and T=64.
- `qk_norm_rope` (2048-col reduction): argmin is **2**, not 8, at T=32 and T=64
  (and 1 at T=4). Its pass-1 recomputes the full-row RMS over every head regardless
  of tile width, so per-job cost is dominated by a fixed term and the optimal
  rows-per-job collapses to the smallest batch that still hides the wave overhead.

Where 8 is wrong, the (op, col) pairs are: `(gdn_gate_norm, 128) → 16` and
`(qk_norm_rope, 2048) → 2`. At T≥1024 the capacity floor already forces >8, so "8"
only governs the 4/32/64-token regime.

## GEMM staged M-curve (item 6)

`op_body_bench` **can** measure the GEMM bodies. `--shapes Mx128` at M =
8/16/32/64/128 drives the same body the production cost table prices: M ≤ 32 at
128 columns is thin-streaming (`ThinGemmEligible`), M ≥ 33 is the staged 128-col
shared-memory micro-tile. Median `us/job` over 5 rounds:

| op | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|
| gate_up | 323.9 | 472.2 | 808.2 | 1779.4 | 1802.7 |
| down_accum | 880.9 | 1465.9 | 3467.3 | 3644.5 | 3774.9 |
| gdn_input_proj | 293.4 | 461.8 | 1113.0 | 2125.0 | 2605.9 |
| out_proj_accum | 308.6 | 492.7 | 1318.0 | 2144.9 | 2217.3 |
| qkv_proj | 275.2 | 515.0 | 1222.6 | 2128.7 | 2604.8 |
| fa_out_proj_accum | 333.1 | 547.7 | 1402.1 | 2131.3 | 2204.1 |

M=128 cross-checks the production `r128c128` table (`qwen_tiling.cuh:184`) to
within 0.4% (e.g. gdn_input_proj 2605.9 vs 2600.7; qkv_proj 2604.8 vs 2601.8),
which confirms this is the same body/code path.

Relative to the M=128 full tile (this is the "M-dependence" the cost table lacks):

| op | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|
| gate_up | 0.18 | 0.26 | 0.45 | 0.99 | 1.00 |
| down_accum | 0.23 | 0.39 | 0.92 | 0.97 | 1.00 |
| gdn_input_proj | 0.11 | 0.18 | 0.43 | 0.82 | 1.00 |
| out_proj_accum | 0.14 | 0.22 | 0.59 | 0.97 | 1.00 |
| qkv_proj | 0.11 | 0.20 | 0.47 | 0.82 | 1.00 |
| fa_out_proj_accum | 0.15 | 0.25 | 0.64 | 0.97 | 1.00 |

A **64-row** staged tile costs **82–99%** of a full 128-row tile (not 50%), and a
**32-row** 128-col tile costs **43–92%** (the `down_accum` K-loop dominates, so
even M=32 is 92% of M=128). This is exactly the shape that a single
M-independent `r128c128` mis-prices: `CostDrivenGemmTiling` charges every staged
tile — including a half-empty 64-row one — at the full `r128c128` rate, and the
error is not a constant offset (it ranges from ~1% for `gate_up` to ~18% for
`gdn_input_proj`/`qkv_proj`).

## Reproduction

```
export PATH=/usr/local/cuda/bin:$PATH
make -j24 ARCH=sm_89 op-body-bench op-body-catalog-test
./build/op_body_catalog_test          # 0 failures
./build/op_body_bench --list-ops
gpu run --gpus 1 --timeout 2h --idle-timeout 0 -- bash run_bench.sh
```

`run_bench.sh` (gpu_node scratch `/data/ljy/xf-6302510/`) invokes the benchmark
once per op group with `--ctas 120 --rounds 5 --window-ms 1200 --label 41d2a92`:

- `gemm_mcurve`: 6 GEMM ops × `8x128,16x128,32x128,64x128,128x128`
- `rmsnorm`: rows `1,2,4,8,16,32,64` × `5120`
- each of `gdn_conv_silu`, `gdn_scan_prep`, `gdn_scan`, `gdn_gate_norm`,
  `qk_norm_rope`, `full_attn_prefill`: rows × its legal column set (above)

Raw logs (CSV + meta) are retained on gpu_node under
`/data/ljy/xf-6302510/results/`; the concatenated row-level CSV is
`all.csv` (1243 lines). Zero failures.

## Files changed

- `scripts/benchmark/op_body_bench.cu` — benchmark v2: occupancy query + `meta`
  (`occupancy_blocks_per_sm`, `multi_processor_count`, `occupancy_ctas`),
  device-measured `peak_concurrent_ctas`, two new CSV columns, default `--ctas`
  80→120, residency clamp.
- `scripts/benchmark/op_body_report.py` — schema + aggregate for the two new fields.
- `tests/ut/python/test_op_body_bench.py` — schema + aggregate assertions.
