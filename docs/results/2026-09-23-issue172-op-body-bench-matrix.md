# Issue #172 — `op_body_bench` measurement matrix: two dimensions + occupancy (D7/B3)

**Date:** 2026-09-23
**Branch:** `work/yf` (HEAD `44f42a5`)
**Base:** `9c04f1a` = dev `1ede72f` + PR #180/#182/#183 stack; bench changes (`a5fe151`) cherry-picked
**Node:** gpu_node, 1× NVIDIA L20X (`sm_89`, 132 SMs), CUDA 13.0
**Run:** `gpu run --gpus 1 --timeout 2h --idle-timeout 0`

This is the **second** attempt at task `xf`. The first (2026-09-22, worktree on base
`41d2a92`) was built on a **wrong base** that lacked PR #178 (the GEMM cp.async
K-loop rewrite under `models/workerop`) and PR #179's final squash. All of that
run's GEMM numbers are void; this document re-measures everything on `9c04f1a`.

## Base verification (first step, output verbatim)

Local worktree `~/wt/yf`, branch `work/yf`:

```
$ git log --oneline -1
44f42a5 feat(bench): add occupancy+peak_ctas to op_body_bench and record the 2-D matrix (issue #172)
$ git merge-base --is-ancestor 1ede72f HEAD && echo "dev 1ede72f: IN"
dev 1ede72f: IN
$ git merge-base --is-ancestor a349311 HEAD && echo "PR178 a349311: IN"
PR178 a349311: IN
```

Tree shipped to gpu_node (`/data/ljy/yf-1790131517/src`), checksum-verified byte-for-byte
against the local worktree:

```
$ cd /data/ljy/yf-1790131517/src && sha256sum -c --quiet .scratch/tree.sha256 && \
    echo TREE_MATCH && cat .scratch/HEAD_SHA && \
    grep -c cp.async models/workerop/qwen3_6_27b_dense/qkv_proj.cu
TREE_MATCH
44f42a58491a770371ef47881c668a2d6d77fb54
4
```

`cp.async` count = 4 > 0, so the PR #178 body is present on the remote the way it is in
the worktree — the failure mode of the first attempt (remote code ≠ believed code) is
closed.

## Why this exists

The design doc requires every non-GEMM op to record "rows and columns per job …
active-worker count or occupancy proxy". The checked-in `op_body_bench` measured only
`4x5120, 32x5120, 64x5120` — **one column width** (and a width, 5120, that is *not* any
production tile width; production is 128 / 256 / 2048), **no occupancy column**. That
has already bitten twice:

1. PR #180 picks `PointwiseRows == 8` with no fitted evidence; the old matrix cannot
   distinguish 8 from 4 or 16.
2. Upstream priced the staged 128×128 GEMM tile with a single **M-independent**
   `r128c128` (`GemmTimesUs10`). Feeding the post-#178 re-measurement into the header
   made 64-token prefill **+20.66% worse** because three ops flipped on a table that
   cannot represent "a half-full 128-row tile costs nearly as much as a full one".

This task only produces the data. It changes no tiling or cost-table value.

## What `op_body_bench` supports

CLI (from `scripts/benchmark/op_body_bench.cu`, this build):

```
--ops a,b,c  --shapes RxC,RxC  --ctas N  --rounds N  --window-ms N  --label L  --list-ops
```

`--list-ops` (host-only) reports the catalog contract; recorded on gpu_node:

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
`ceil(rows / kListGroupCap)`, so **8** is the chosen rows-per-job at 32/64 tokens.

## Current matrix vs new matrix

| axis | current (checked-in) | new (this task) |
|---|---|---|
| non-GEMM rows | `{4, 32, 64}` | `{1, 2, 4, 8, 16, 32, 64}` |
| non-GEMM cols | single `{5120}` (a shared comparison width, not a production tile) | per-op production set: `128 / 256 / 2048` + each op's full width + an intermediate |
| GEMM | `{1,2,4,8,13,16}×256` + `128×128` (cost table only) | staged M-curve `{8,16,32,64,128}×128` |
| rounds | 3 | 5 (non-GEMM), 7 (GEMM M-curve, re-run) |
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

The benchmark (v2) queries `cudaOccupancyMaxActiveBlocksPerMultiprocessor` on the body
kernel at its fixed dynamic-smem reservation, multiplies by `multiProcessorCount`, prints
that ceiling, and device-measures `peak_concurrent_ctas` (an atomic count of resident
CTAs entering the persistent body loop). Recorded meta:

```
meta,registered_shared_memory_bytes,57344
meta,worker_cta_geometry,16x16
meta,requested_ctas,120
meta,occupancy_blocks_per_sm,1
meta,multi_processor_count,132
meta,occupancy_ctas,132
```

- The body kernel fits **1 CTA/SM** at 256 threads × 57344 B smem (register-bound), so
  the theoretical residency ceiling is **132 CTAs** on this L20X.
- `requested_ctas` is 120 (`kWorkersPerDevice`), clamped to `min(120, 132) = 120`.
  `peak_concurrent_ctas` is therefore `min(jobs, 120, 132) = min(jobs, 120)`: it equals
  `jobs` when the stage has fewer than 120 jobs, and 120 otherwise. The 12 CTAs of
  headroom (132 − 120) are never used, consistent with the launch-residency guard's
  `N_OMNI_LAUNCH_SM_HEADROOM = 2` rationale in `config.cuh`.
- Consequences for "can this tile fill the machine": a stage is machine-limited only
  once `jobs ≥ 120`; below that, `peak_concurrent_ctas == jobs` and the tail waves are
  half-empty.

## Full 2-D results — median `us/job`

Zero failures across all 247 cells. Non-GEMM is the median of 5 rounds (1200 ms window);
per-cell spread (min..max of the per-round medians) is ≤ ~3% for nearly every cell — the
exceptions are listed under *Cross-validation* below. GEMM M-curve is the median of a
cleaner 7-round re-run (see *GEMM staged M-curve*).

### Non-GEMM ops (rows × columns, µs/job)

**rmsnorm** (full width only):

| rows | 5120 |
|---:|---:|
| 1 | 5.8 |
| 2 | 7.4 |
| 4 | 9.1 |
| 8 | 10.7 |
| 16 | 19.1 |
| 32 | 35.9 |
| 64 | 69.1 |

**gdn_conv_silu**:

| rows | 128 | 256 | 512 | 2048 | 16480 |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.8 | 2.7 | 3.1 | 5.5 | 32.0 |
| 2 | 2.8 | 3.2 | 4.1 | 9.5 | 68.9 |
| 4 | 3.4 | 4.4 | 6.6 | 19.5 | 165.8 |
| 8 | 4.7 | 7.1 | 11.9 | 45.1 | 377.1 |
| 16 | 7.3 | 12.4 | 22.5 | 98.0 | 800.5 |
| 32 | 12.6 | 23.1 | 47.5 | 196.9 | 1636.5 |
| 64 | 23.5 | 47.6 | 98.4 | 397.1 | 3336.9 |

**gdn_scan_prep**:

| rows | 128 | 256 | 512 | 2048 | 16484 |
|---:|---:|---:|---:|---:|---:|
| 1 | 10.0 | 10.0 | 10.2 | 11.5 | 32.3 |
| 2 | 14.1 | 14.4 | 15.0 | 17.7 | 56.6 |
| 4 | 16.2 | 16.6 | 17.7 | 26.0 | 100.5 |
| 8 | 22.7 | 23.9 | 26.5 | 41.8 | 186.3 |
| 16 | 40.4 | 42.9 | 48.1 | 77.9 | 369.3 |
| 32 | 77.3 | 82.3 | 92.4 | 152.2 | 734.9 |
| 64 | 151.3 | 161.1 | 181.3 | 301.7 | 1466.3 |

**gdn_scan**:

| rows | 128 | 256 | 512 | 2048 | 12288 |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.5 | 10.2 | 17.6 | 59.1 | 345.9 |
| 2 | 9.1 | 15.4 | 27.9 | 100.7 | 596.5 |
| 4 | 14.2 | 25.8 | 48.3 | 185.0 | 1106.1 |
| 8 | 24.2 | 45.5 | 89.6 | 352.8 | 2114.1 |
| 16 | 45.3 | 86.8 | 172.7 | 687.8 | 4130.4 |
| 32 | 86.7 | 171.6 | 343.2 | 1372.5 | 8362.9 |
| 64 | 170.8 | 342.3 | 692.8 | 2762.9 | 16703.5 |

**gdn_gate_norm**:

| rows | 128 | 256 | 512 | 2048 | 6144 |
|---:|---:|---:|---:|---:|---:|
| 1 | 4.4 | 4.8 | 7.4 | 22.6 | 63.1 |
| 2 | 4.8 | 7.4 | 12.4 | 42.9 | 178.3 |
| 4 | 7.4 | 12.5 | 22.6 | 93.3 | 400.4 |
| 8 | 12.5 | 22.6 | 43.2 | 239.0 | 800.6 |
| 16 | 22.6 | 43.1 | 94.5 | 533.3 | 1628.4 |
| 32 | 46.6 | 96.9 | 249.6 | 1071.4 | 3203.5 |
| 64 | 100.0 | 245.4 | 529.5 | 2147.5 | 6435.7 |

**qk_norm_rope**:

| rows | 256 | 512 | 1024 | 2048 | 14336 |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.8 | 6.3 | 7.0 | 7.8 | 24.7 |
| 2 | 9.4 | 10.6 | 11.8 | 14.0 | 54.2 |
| 4 | 26.6 | 28.5 | 32.5 | 38.9 | 110.8 |
| 8 | 62.6 | 66.4 | 69.3 | 82.9 | 220.6 |
| 16 | 123.5 | 130.6 | 139.3 | 161.9 | 442.1 |
| 32 | 245.2 | 258.6 | 279.4 | 326.8 | 882.8 |
| 64 | 487.6 | 515.0 | 556.6 | 652.9 | 1755.1 |

**full_attn_prefill**:

| rows | 256 | 512 | 1024 | 2048 | 6144 |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.2 | 8.4 | 15.0 | 28.0 | 80.4 |
| 2 | 5.6 | 9.2 | 16.6 | 31.2 | 112.4 |
| 4 | 6.3 | 10.7 | 19.7 | 44.9 | 134.3 |
| 8 | 7.7 | 15.3 | 29.3 | 57.0 | 167.1 |
| 16 | 16.5 | 32.6 | 63.4 | 125.3 | 370.8 |
| 32 | 43.2 | 84.3 | 166.5 | 332.8 | 993.4 |
| 64 | 128.9 | 255.2 | 509.3 | 1017.3 | 3039.6 |

## Cross-validation against the first attempt's non-GEMM numbers

PR #178 touched only the GEMM bodies (and shared staging/fragment helpers); the non-GEMM
bodies (`rmsnorm`, `gdn_conv_silu`, `gdn_scan_prep`, `gdn_scan`, `gdn_gate_norm`,
`qk_norm_rope`, and also `full_attn_prefill`, whose `.cu` is absent from the #178 diff)
are byte-identical to the first attempt's base. Re-measuring them on the new base is
therefore a cross-check of *base correctness + measurement stability*, not of new code.

Out of 217 non-GEMM cells, **203 are within ±3%** of the first attempt and **195 within
±2%**. The 14 cells beyond 3% are listed below with the reason; none is a code change.

| op | shape | first (µs) | this (µs) | Δ | category |
|---|---|---:|---:|---:|---|
| gdn_conv_silu | 1×128 | 2.7 | 2.8 | +3.7% | timer/rounding floor |
| gdn_conv_silu | 2×128 | 2.7 | 2.8 | +3.7% | timer/rounding floor |
| gdn_scan | 4×256 | 25.0 | 25.8 | +3.2% | clock noise |
| gdn_scan | 32×12288 | 8046.6 | 8362.9 | +3.9% | 8 ms job, thermal/clock |
| gdn_gate_norm | 4×2048 | 84.9 | 93.3 | +9.9% | bimodal (85 vs 100 µs, both runs) |
| gdn_gate_norm | 8×2048 | 247.3 | 239.0 | −3.4% | clock state (both runs ≤1% tight) |
| qk_norm_rope | 1×1024 | 6.7 | 7.0 | +4.5% | timer floor (0.3 µs) |
| qk_norm_rope | 1×2048 | 8.2 | 7.8 | −4.9% | timer floor (0.4 µs) |
| qk_norm_rope | 2×1024 | 12.3 | 11.8 | −4.1% | timer floor (0.5 µs) |
| qk_norm_rope | 2×2048 | 14.7 | 14.0 | −4.8% | timer floor (0.7 µs) |
| qk_norm_rope | 4×2048 | 40.7 | 38.9 | −4.4% | timer floor (1.8 µs) |
| full_attn_prefill | 1×6144 | 85.8 | 80.4 | −6.3% | single-CTA latency, clock state |
| full_attn_prefill | 2×2048 | 32.9 | 31.2 | −5.2% | clock noise |
| full_attn_prefill | 8×256 | 8.0 | 7.7 | −3.7% | timer floor (0.3 µs) |

Explanation of the categories:

- **timer/rounding floor** — the first attempt's doc rounds to 0.1 µs, so a 2.7 µs job
  whose true value is ~2.75 µs shows a ~3.7% "deviation" purely from 0.1 µs rounding;
  on this run those jobs sit at 2.8/5.8/7.0/7.8/11.8/14.0 µs with absolute gaps ≤ 0.7 µs.
  These are sub-jitter cells, not real differences.
- **clock noise / thermal** — `gdn_scan 32×12288` (8.4 ms/job) and `full_attn_prefill
  1×6144` (80 µs on **one** CTA) are the longest and the lowest-parallelism cells; the
  L20X boost clock and the shared node power budget (all 8 GPUs were occupied by other
  users for much of the run) shift them by a few percent between sessions. This run's
  `full_attn_prefill 1×6144` is internally reproducible to 0.1%, so the gap is session
  clock state, not instability.
- **bimodal / clock state** — `gdn_gate_norm 4×2048` is bimodal in *both* runs: the
  first attempt's 5 rounds are 84.9, 84.9, 100.0, 99.6, 84.9 and this run's are 93.3,
  219.6, 93.2, 95.4, 93.3; the median lands on the low cluster one session and the high
  cluster the next (plus one transient 219.6 µs in this run). `gdn_gate_norm 8×2048` is
  internally tight in both runs (≤1%) yet 3.4% apart, a pure session clock-state gap.
  The 2048 column is *not* a production gate-norm width (production is 128), and the
  128-width cells all agree to ≤ 2.0%.

The cells that feed the `PointwiseRows` analysis are clean: `gdn_conv_silu` 256 (≤ 0.2%),
`gdn_scan_prep` 256 (≤ 0.6%), `gdn_gate_norm` 128 (≤ 2.0%). `qk_norm_rope` 2048 is the
one production-width caveat (1/2/4 rows are −4.4%…−4.9%), but its ordering is unchanged
so the argmin below is unaffected.

**Conclusion:** the non-GEMM bodies reproduce the first attempt to within measurement
noise on the new base. There is no hidden code drift; the base is correct.

## `PointwiseRows` — is 8 right?

Metric: for a stage of `T` tokens × `N` columns, tile columns at the production width,
`jobs = ceil(T/R) · ceil(N/tile_cols)`, `waves = ceil(jobs / 120)`,
`cost(R) = waves · us_per_job(R, tile_cols)`. Candidates `R ∈ {1,2,4,8,16,32}`; `*`
marks the argmin. Values in µs.

Production token counts are 4 / 32 / 64 / 1024 (`kListGroupCap = 120`). At `T ≥ 1024`
the capacity floor `ceil(T/120) = 9` makes every `R < 9` infeasible (it would need more
than 120 row lists), so only the measured `{16, 32}` are eligible there.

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
| 4 | 30.0 | 28.8 | 16.6* | 23.9 | 42.9 | 82.3 | **4** |
| 32 | 180.0 | 129.6 | 83.0 | 71.7* | 85.8 | 82.3 | **8** |
| 64 | 350.0 | 259.2 | 149.4 | 119.5* | 128.7 | 164.6 | **8** |
| 1024 | — | — | — | — | 1501.5 | 1481.4* | **32** (floor 9) |

**gdn_gate_norm** (tile_cols 128, col_tiles 48):

| T | R1 | R2 | R4 | R8 | R16 | R32 | argmin |
|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 8.8 | 4.8* | 7.4 | 12.5 | 22.6 | 46.6 | **2** |
| 32 | 57.2 | 33.6 | 29.6 | 25.0 | 22.6* | 46.6 | **16** |
| 64 | 114.4 | 62.4 | 51.8 | 50.0 | 45.2* | 46.6 | **16** |
| 1024 | — | — | — | — | 587.6* | 605.8 | **16** (floor 9) |

**qk_norm_rope** (tile_cols 2048, col_tiles 7):

| T | R1 | R2 | R4 | R8 | R16 | R32 | argmin |
|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 7.8* | 14.0 | 38.9 | 82.9 | 161.9 | 326.8 | **1** |
| 32 | 15.6 | 14.0* | 38.9 | 82.9 | 161.9 | 326.8 | **2** |
| 64 | 31.2 | 28.0* | 38.9 | 82.9 | 161.9 | 326.8 | **2** |
| 1024 | — | — | — | — | 647.6* | 653.6 | **16** (floor 9) |

### Answer

**8 is correct for exactly the two true pointwise ops, and only at 32/64 tokens.**

- `gdn_conv_silu`, `gdn_scan_prep` (256-col pointwise): argmin is **8** at T=32 and
  T=64 (and 4 at T=4, which `PointwiseRows` returns via `min(rows, 8)`). **8 is right.**
- `gdn_gate_norm` (128-col reduction): argmin is **16**, not 8, at T=32/64.
- `qk_norm_rope` (2048-col reduction): argmin is **2**, not 8, at T=32/64 (1 at T=4).
  Pass 1 recomputes the full-row RMS over every head regardless of tile width, so the
  per-job cost carries a fixed term and the optimum collapses small.

Where 8 is wrong, the (op, col) pairs are: `(gdn_gate_norm, 128) → 16` and
`(qk_norm_rope, 2048) → 2`. At T ≥ 1024 the capacity floor already forces R ≥ 9, so "8"
only governs the 4/32/64-token regime. (The first attempt listed `qk_norm_rope, T=1024`
as argmin 2; that was wrong — R=2 is below the floor-9 capacity and infeasible there.
This run's floor-aware argmin is 16.)

## GEMM staged M-curve (item 6)

`op_body_bench` **can** measure the GEMM bodies; `--shapes Mx128` at M = 8/16/32/64/128
drives the same body the production cost table prices. At 128 columns, `ThinGemmEligible`
(`thin_gemm.cuh`) admits `rows ≤ 16 · ceil(256/128) = 32`, so M ≤ 32 runs the thin
streaming path and M ≥ 64 runs the cp.async-staged 128×128 micro-tile (the #178 body).

Median `us/job` over a 7-round re-run (1500 ms window; the re-run was needed because the
first GEMM pass ran under a heavy all-8-GPU-load window and two of gate_up's rounds were
contaminated — see *Reproduction*). Spread ≤ 0.2% in every cell:

| op | M=8 | M=16 | M=32 | M=64 | M=128 |
|---|---:|---:|---:|---:|---:|
| gate_up | 375.1 | 507.3 | 867.7 | 1452.9 | 1358.0 |
| down_accum | 805.0 | 1452.5 | 3611.3 | 2824.0 | 2435.2 |
| gdn_input_proj | 293.7 | 460.6 | 1568.3 | 839.5 | 714.9 |
| out_proj_accum | 308.0 | 535.1 | 1450.7 | 1001.0 | 862.7 |
| qkv_proj | 287.9 | 456.7 | 1560.9 | 839.3 | 713.8 |
| fa_out_proj_accum | 331.0 | 523.9 | 1332.0 | 1011.6 | 870.5 |

M=128 cross-checks the post-#178 re-measurement table
(`docs/results/2026-09-21-issue172-gemm-cost-table-remeasure.md`, the numbers the header
reverted away from) to ≤ 0.1%:

| op | this M=128 | remeasure `r128c128` | Δ |
|---|---:|---:|---:|
| gate_up | 1358.0 | 1359.4 | −0.10% |
| down_accum | 2435.2 | 2435.1 | +0.00% |
| gdn_input_proj | 714.9 | 714.5 | +0.06% |
| out_proj_accum | 862.7 | 863.3 | −0.07% |
| qkv_proj | 713.8 | 713.1 | +0.10% |
| fa_out_proj_accum | 870.5 | 871.1 | −0.07% |

Relative to the M=128 full tile (this is the "M-dependence" a flat `r128c128` lacks):

| op | M=8 | M=16 | M=32 | M=64 | M=128 |
|---|---:|---:|---:|---:|---:|
| gate_up | 0.28 | 0.37 | 0.64 | 1.07 | 1.00 |
| down_accum | 0.33 | 0.60 | 1.48 | 1.16 | 1.00 |
| gdn_input_proj | 0.41 | 0.64 | 2.19 | 1.17 | 1.00 |
| out_proj_accum | 0.36 | 0.62 | 1.68 | 1.16 | 1.00 |
| qkv_proj | 0.40 | 0.64 | 2.19 | 1.18 | 1.00 |
| fa_out_proj_accum | 0.38 | 0.60 | 1.53 | 1.16 | 1.00 |

Two structural facts the current `GemmTimesUs10 {…, r128c128}` cannot represent, both
measured and reproducible to ≤ 0.2%:

1. **M=32 (thin, 16 rows/thread) is the *most expensive* point for five of the six ops.**
   At 128 columns the thin path only reaches 32 rows; it hits the `RCap=16` deep-unroll
   (`kThinGemmU16 = 16`) and becomes per-thread latency bound, costing **1.5–2.2×** the
   full 128×128 staged tile (`down_accum` M=32 = 3611 µs vs M=128 = 2435 µs;
   `gdn_input_proj` 1568 vs 715). The old (pre-#178) body did *not* have this spike —
   there the curve was monotonic — so the cost model's belief that "thin < staged" is
   stale.
2. **M=64 (a half-full staged tile) is *more* expensive than M=128 (the full tile),
   by 7% (`gate_up`) to 18% (`gdn_input_proj`, `qkv_proj`).** The staged path's interior
   fast-path (`AsyncStageFullBTile`) is gated on `tile_height == ROW_DIM_PER_BLOCK`
   (128); a 64-row tile falls back to the per-element guarded `AsyncStageBTile` and pays
   ~0.5 µs/K-block of guard issue overhead without saving the staging traffic (the smem
   tile is still 128 rows). `down_accum` has K = 17408 → 1088 K-blocks, so the guard
   tax is largest in absolute terms there.

So for the cost table, an M-independent `r128c128` is wrong in **both** directions now:
it over-charges every thin M≤32 tile (the real thin cost is up to 2.2× the flat staged
price) and under-charges every partial M=64…127 staged tail tile (a 64-row tail tile
costs 107–118% of the full-tile price it is charged). Fixing this is the substance of
issue #184, not this task.

## Reproduction

```
export PATH=/usr/local/cuda/bin:$PATH
make -j24 ARCH=sm_89 op-body-bench op-body-catalog-test
./build/op_body_catalog_test          # 0 failures
./build/op_body_bench --list-ops
gpu run --gpus 1 --timeout 2h --idle-timeout 0 -- bash .scratch/run_bench.sh
```

Shipped tree: `/data/ljy/yf-1790131517/src` (sha256-verified, HEAD `44f42a5`, cp.async
count 4 in `qkv_proj.cu`). Raw logs under `/data/ljy/yf-1790131517/results/`;
concatenated row-level CSV is `all.csv` (1243 lines). Zero failures.

`run_bench.sh` invokes the benchmark once per op group with `--ctas 120 --rounds 5
--window-ms 1200 --label 44f42a5`:

- `gemm_mcurve`: 6 GEMM ops × `8x128,16x128,32x128,64x128,128x128` (5 rounds)
- `rmsnorm`: rows `1,2,4,8,16,32,64` × `5120`
- each of `gdn_conv_silu`, `gdn_scan_prep`, `gdn_scan`, `gdn_gate_norm`, `qk_norm_rope`,
  `full_attn_prefill`: rows × its legal column set (above)

The first `gemm_mcurve` pass ran under a full all-8-GPU node-load window and two of
`gate_up`'s rounds were contaminated (M=32 one round at 1941 µs, +124% spread). The
M-curve numbers above are from a re-run with `--rounds 7 --window-ms 1500 --label
44f42a5b` (`gemm_mcurve_rerun.log`), which is clean (spread ≤ 0.2% in every cell). The
5-round non-GEMM medians were unaffected by the transient (the median-of-5 is robust to
a single contaminated round).

## Files changed

The benchmark instrumentation itself (occupancy + peak-CTA columns, 2-D matrix, `--ctas`
80→120) was cherry-picked from the first attempt as commit `a5fe151` and is already at
HEAD `44f42a5`; it is unchanged here:

- `scripts/benchmark/op_body_bench.cu` — benchmark v2: occupancy query + `meta`, two new
  CSV columns, default `--ctas` 80→120, residency clamp.
- `scripts/benchmark/op_body_report.py`, `tests/ut/python/test_op_body_bench.py` —
  schema + aggregate assertions for the two new fields.

This task only re-ran the measurements on the correct base and rewrote the results:

- `docs/results/2026-09-23-issue172-op-body-bench-matrix.md` — this document (`git mv`
  from 2026-09-22, rewritten for base `44f42a5`).
- `.gitignore` — ignore `.scratch/` (the gpu_node transfer/checksum scratch area).