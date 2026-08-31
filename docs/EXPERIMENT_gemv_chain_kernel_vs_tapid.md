# Chained-GEMV: kernel launches vs TAPID

Branch `experiment_GEMM_kernel_vs_TAPID`, GEMV variant of the GEMM run. Node
`gpu_node`, one GPU (GPU 7), `ARCH=sm_90` (NVIDIA L20X, 132 SMs).

    y = ((((x · A) · B) · C) · D)   four square FP32 8192-wide GEMVs,
                                    ONE row, FULL barrier between every pair

This is the **decode regime**: `2·K·N = 134 MFLOP` against a 256 MiB weight
read, i.e. arithmetic intensity ~0.5 FLOP/byte, purely bandwidth-bound. The
work per layer drops from ~25.8 ms (the GEMM run) to sub-millisecond.

The GEMM run (issue #155) found TAPID's per-stage overhead at ~48 ms/stage
(8192 rows) and asked the question this run is built to answer: **does that
overhead stay ~constant in absolute terms when the work per stage collapses by
~100×?** The answer is no, but it shrinks far less than the work does, so it
dominates decode.

---

## 1. What makes this controlled

Every rung (except L0) calls the *same* `__device__` function —
`include/kernels/gemv_chain_tile.cuh` — over the *same* column-tile
decomposition. The TAPID WorkerOP (`tests/gemv_chain/gemv_chain_workerop.cu`)
is a 15-line adapter that unpacks `TileCtx` and calls it. Nothing about the
arithmetic differs between rungs.

The tile is a column-parallel GEMV: 256 threads (16×16, matching
`WORKER_BLOCK_X/Y`), each thread owns one output column inside the block's
`[col_beg, col_end)` tile and loops the full `K` reduction in index order.
No shared memory (`x` is one row of K floats, ~32 KiB, served as an L2
broadcast against 4 MiB of `W` reads per 128-column tile). The reduction
order is identical on every rung, so the output is **bit-identical**:

```
check L2 vs L1 : rel_rms=0.000e+00 max|e|=0.000e+00 exact=8192/8192
check L2i vs L1: rel_rms=0.000e+00 max|e|=0.000e+00 exact=8192/8192
check L3 vs L1 : rel_rms=0.000e+00 max|e|=0.000e+00 exact=8192/8192
check L4 vs L1 : rel_rms=0.000e+00 max|e|=0.000e+00 exact=8192/8192
```

L0 (split-K) reduces in a different order and is NOT bit-identical — it is
the roofline, reported separately.

## 2. The rungs

The rungs vary **two independent axes**: grid width (how many CTAs), and what
supplies the barrier between one GEMV and the next. L0 is a separate axis
(split-K) and is not a controlled rung.

| rung | launches for 4 GEMVs | grid width | inter-GEMV barrier | tile index from | blocks co-resident? |
|---|---|---|---|---|---|
| **L0 split-K** | 2·n | `K_blocks` × `Col_blocks` | kernel boundary | `(kb,cb)` + reduce | no — each exits |
| **L1 launch** | 4 | 64, one per tile | kernel boundary | `blockIdx` | no — each exits after one tile |
| **L2 stride** | 4 | `grid_ctas` | kernel boundary | `blockIdx` + grid stride | no — each exits at end of launch |
| **L3 fused** | **1** | `grid_ctas` | `cg::grid_group::sync()` | `blockIdx` + grid stride | **yes, required** |
| **L4 tapid** | 0 — resident since startup | `N_WORKERS_PER_DEVICE` | graph dependency edge | atomic `next_tile.fetch_add` | **yes, required** |

L0 is the roofline: a real split-K GEMV (partial kernel + reduction), the
decomposition TAPID's rect completion ABI cannot express (one producer per
output tile, no K-partition). The gap **L1 − L0** is itself a finding: a
**structural cost of the rect completion contract, independent of
scheduling**. L2−L1 isolates grid width. L3−L2 isolates the barrier (L3 is
the rung shaped like TAPID). L4−L3 is everything else TAPID does.

Three side rungs charge TAPID's other structural differences against L2:
`L2i` (indirect dispatch), `L2d` (polling daemon CTAs), `L2x` (both).

## 3. Headline

Four chained 8192-wide 1-row GEMVs, median of 5, `COL=128` (64 jobs/stage),
80 workers:

| | ms | GB/s | vs L1 | vs L0 |
|---|---|---|---|---|
| L0 split-K (roofline) | **0.355** | 3023 | 0.16× | 1.00× |
| L1, four launches + sync | **2.199** | 488 | 1.00× | 6.19× |
| L3, fused persistent | 2.140 | 502 | 0.97× | 6.02× |
| L4, TAPID graph | **20.04** | 54 | **9.11×** | **56.4×** |

Two headlines, both for decode:

1. **The TAPID-expressible decomposition is 6.2× the split-K roofline.**
   L1 vs L0: a structural bandwidth penalty, paid before any scheduler runs,
   because the rect ABI forbids split-K — so 64 blocks fill 64 of 132 SMs and
   a 128-column tile leaves 128 of 256 threads idle.
2. **TAPID is 9.1× the launch reference, and 56× the roofline.** The
   per-stage overhead is ~4.2 ms against ~0.55 ms of work.

## 4. Where it goes

Per-GEMV slopes and the fixed term, from the four-point fit (1/2/4/8 stages):

| rung | ms per GEMV | fixed ms | GB/s |
|---|---|---|---|
| L0 split-K | 0.089 | 0.000 | 3023 |
| L1 launch | 0.550 | −0.001 | 488 |
| L2 stride | 0.530 | −0.001 | 506 |
| L2d daemon | 0.552 | −0.003 | 486 |
| L2i indirect | 0.927 | −0.001 | 290 |
| L2x both | 0.928 | 0.000 | 289 |
| L3 fused | 0.534 | 0.006 | 502 |
| **L4 tapid** | **4.753** | **4.664** | — |

Reading it as a ladder, per GEMV:

```
  0.089  the work itself, machine saturated (split-K)        L0
  0.461  no split-K: 64/132 SMs + 128 idle threads/tile     -> L1  0.550
 -0.020  grid width (L2 narrower than L1's natural grid)    -> L2  0.530
 +0.004  the in-kernel grid barrier                          -> L3  0.534
 +0.393  indirect WorkerOP dispatch (ABI stack frame)       -> L2i 0.927
 +4.219  graph acquire / retire / FullBarrier                -> L4  4.753
 ──────
  4.753  and once per batch: +4.664 ms of admission / publication
         (the 294 ms GEMM host-API term is gone — see §6)
```

### 4.1 The premise still costs ~0.7 %

**L3 − L2 = 0.004 ms per GEMV** (0.7 %). Replacing a kernel launch + sync
with an in-kernel grid barrier is worth nothing at this granularity either —
the same 0.2 % finding as the GEMM run, now against a 47× smaller body. The
thing the persistent megakernel is designed to eliminate is free; the
machinery that replaces it costs 4.2 ms.

### 4.2 The rect ABI structural cost — 6.2×

**L1 − L0 = 0.461 ms per GEMV, a 6.19× penalty over the split-K roofline.**
L0 fills the GPU with split-K blocks (264+ CTAs) and uses all 256 threads per
block; L1 is the TAPID-expressible column partition — 64 blocks, 128 active
threads each — and reaches 488 GB/s against L0's 3023 GB/s.

This gap is **not scheduling**: it is the cost of forbidding split-K, which
the rect completion ABI does by construction (`include/tapid/sop.cuh`: "the
current completion ABI supports exactly one producer Job per advertised
`row_group, col_group` cell"). A GEMV that fills the GPU needs K-partition;
the ABI cannot express it. Split-K is the one decomposition that matters for
decode, and it is exactly the one TAPID forbids.

### 4.3 The scheduler — 4.2 ms per GEMV

**L4 − L3 = 4.219 ms per GEMV.** Down from the GEMM run's 44.95 ms (a 10.6×
drop) but the GEMM run's work was 47× larger (25.80 → 0.550 ms/GEMV). The
overhead scaled partially with the work, not at all proportionally, and not
at all constantly.

### 4.4 The host-API term collapsed (as predicted)

The GEMM run's 293.7 ms fixed term was almost entirely per-row host copy
(`SubmitToken` allocating-and-copying 256 MiB). At rows=1 it is gone:

| | GEMM (8192 rows) | GEMV (1 row) |
|---|---|---|
| `SubmitToken` | 69 ms | **0.01–0.02 ms** |
| L4 intercept (fixed per batch) | 293.7 ms | **4.664 ms** |

The intercept that remains (4.66 ms) is TAPID's per-batch admission /
`InitBatch` / publication path, independent of rows. It is no longer host-copy
shaped; it is the device-side batch setup, and it is now the same order of
magnitude as a single GEMV's work.

## 5. The decode headline: the overhead does not stay constant

The question #155 posed: does TAPID's per-stage overhead stay ~constant in
absolute terms when the work per stage collapses by ~100×?

**No.** It drops ~10× (44.95 → 4.22 ms/stage) when the work drops ~47×
(25.80 → 0.550 ms/stage). It scales partially with the work, but it shrinks
far less than the work does, so it dominates the decode regime:

| | work / stage (L1) | TAPID overhead / stage (L4−L3) | overhead / work |
|---|---|---|---|
| GEMM (8192³) | 25.80 ms | 44.95 ms | 1.74× |
| GEMV (1×8192²) | 0.550 ms | 4.22 ms | **7.67×** |

For decode, TAPID's per-stage overhead is **~8× the actual GEMV work**, and
the L4/L1 ratio is **9.11×** (vs ~3× in the GEMM steady state). The
prediction in the #155 handoff ("one to two orders of magnitude larger than
the work") lands at the low end — ~8×, not 10–100× — because the overhead did
come down with the work, just not nearly enough.

## 6. The K-sweep: overhead flat within the regime

Four stages, tile grid and job count held fixed (64 jobs), work per job
scaled with K (GEMM run §5, repeated here with 47× less work per job):

| K | L0 | L1 | L3 | L4 | L4−L3 / stage |
|---|---|---|---|---|---|
| 8192 | 0.355 | 2.199 | 2.140 | 22.916 | 5.20 |
| 2048 | 0.137 | 0.583 | 0.552 | 20.819 | 5.07 |
| 1024 | 0.092 | 0.310 | 0.286 | 14.891 | 3.65 |
| 512 | 0.070 | 0.173 | 0.150 | 15.892 | 3.94 |

Shrink the arithmetic 16× and TAPID's overhead moves within ±30 % (and the
K=512 row is inside the GEMM run's ±14 % TAPID scatter band). The GEMM run's
finding holds into the GEMV regime: **TAPID's cost is latency, not
throughput** — it does not track the body. The absolute level is ~10× lower
than the GEMM run, but it is still ~4–5 ms per stage against sub-millisecond
work.

## 7. The job-count sweep: the overhead scales with jobs

The GEMM run found `L4 − L2` flat across the *worker* sweep (the serialized
JobIssuer path does not parallelise). The GEMV run sweeps the other axis that
drove TAPID's cost — **job count per stage** — by narrowing the column tile
(`COL_DIM_PER_BLOCK`: 128→64→32, jobs 64→128→256). One build per point,
`build/o-gemvexp` cleared between, 80 workers throughout. Per-GEMV slopes:

| COL | jobs / stage | L1 | L3 | L4 | L4−L3 |
|---|---|---|---|---|---|
| 128 | 64 | 0.550 | 0.534 | 4.753 | **4.22** |
| 64 | 128 | 0.552 | 1.076 | 8.438 | **7.36** |
| 32 | 256 | 0.552 | 2.173 | 14.882 | **12.71** |
| 16 | 512 | — | — | — | exceeds `MAX_COMPLETION_COL_GROUPS=256` (rect ABI cap) |

Two findings:

1. **L1 is flat at 0.55 ms/GEMV.** The natural grid backfills the SMs
   regardless of tile width — oversubscription *is* the launch rung's
   concurrency model, and it does not care how narrow the tile is.
2. **TAPID's overhead grows with job count: 4.22 → 7.36 → 12.71 ms.** More
   jobs makes TAPID *worse*, not better. The per-job scheduling cost
   (the `retire → next dequeue` gap the GEMM run measured at 263 µs/job) is
   now charged against a body whose work is ~100× smaller, so adding jobs
   adds overhead faster than it adds useful parallelism. The contended
   acquisition path scales with contenders — the same signature the GEMM run
   named, now visible as a job-count slope rather than a worker-count floor.

The sweep stops at 256 jobs because `COL=16` (512 jobs) exceeds the stock
`MAX_COMPLETION_COL_GROUPS = 256` — itself a rect-ABI structural limit on how
finely the completion contract can partition a single stage. That cap is part
of the same finding: the rect contract both forbids split-K (§4.2) and caps
column fanout, so the two natural levers for filling the GPU in a GEMV are
both closed to TAPID.

## 8. Cross-reference to the GEMM run (#155)

The GEMV run confirms every structural finding of the GEMM run, at a 47×
smaller body, and adds one:

* **The premise is free** — L3−L2 ≈ 0.4–0.7 % in both runs. Kernel-launch
  elimination is not worth pursuing for FullBarrier chains.
* **The indirect-dispatch tax is real and relatively worse in decode** —
  L2i−L2 is 1.31× in the GEMM run, **1.75× here**. The ABI stack frame is a
  flat cost; against a 47× smaller body it is a larger fraction.
* **The serialized scheduler term is the top item in both runs** — and it
  scales with job count, not with workers. The GEMM run's "L4−L2 does not
  parallelise" is the same statement as "L4−L3 grows with jobs" here.
* **The host-API term was per-row, not per-stage** — confirmed by its
  collapse here. What remains is a ~4.7 ms per-batch device-side term.
* **NEW for decode: the rect ABI forbids the one decomposition that matters.**
  The L1−L0 = 6.2× structural gap has no analog in the GEMM run, because a
  square GEMM fills the GPU without split-K. A GEMV does not, and the ABI
  cannot express the fix. This is the headline structural cost for decode.

## 9. What to do (for decode)

Ordered by measured payoff on a 1-row GEMV chain.

1. **Express split-K in the completion contract.** The 6.2× L1−L0 gap is the
   largest single number in this report and it is paid before any scheduler
   runs. A multi-producer / reduction completion ABI (the
   `DirectiveType::SplitK` already reserved in `buffer_types.cuh`) is the
   decode fix; without it, no scheduler improvement matters.
2. **Attack the per-job `retire → next dequeue` cost** — it is the term that
   makes the job-count slope positive (§7). At decode's job counts it is the
   difference between 4 ms/stage and 13 ms/stage.
3. **Stop reaching the GEMV body through a function pointer** — 1.75× here,
   worse than the GEMM run's 1.31×, for the same ABI-stack-frame reason. The
   Tier-1 inlined switch should be the general path.
4. **Do not narrow the column tile to "fill the GPU".** It makes TAPID
   slower (§7) and the rect ABI caps it at 256 anyway. Fix split-K instead.
5. **Do not spend effort on kernel-launch elimination** — still 0.7 %.

## 10. Reproducing

```bash
make ARCH=sm_90 -j32 gemv-chain-bench
./build/gemv_chain_bench --stages 1,2,4,8 --reps 5 --indirect --daemons 6

# K sweep (4 stages, registered for K in {8192, 2048, 1024, 512})
for K in 8192 2048 1024 512; do
  ./build/gemv_chain_bench --stages 4 --reps 5 --indirect --daemons 6 --k $K
done

# Job-count sweep: one build per column-tile width, object dir cleared between
for COL in 128 64 32; do
  rm -rf build/o-gemvexp
  make ARCH=sm_90 -j32 GEMVEXP_COL_TILE=$COL gemv-chain-bench
  ./build/gemv_chain_bench --stages 1,2,4,8 --reps 3 --no-l0
done
```

Flags: `--gpu N`, `--rows M` (1), `--stages 1,2,4,8`, `--k K`, `--ctas N`,
`--smem BYTES`, `--daemons N`, `--indirect`, `--l0-k-blocks N` (default 32),
`--no-l0`, `--no-tapid`, `--no-baseline`.

Build knobs (in `SETFLAGS_gemvexp`): `GEMVEXP_WORKERS`,
`GEMVEXP_COORD_DAEMONS`, `GEMVEXP_MIN_BLOCKS`, `GEMVEXP_MAXREG`,
`GEMVEXP_COL_TILE` (the job-count sweep axis).

The carrier is near-production: only `kMaxStagesPerNode` 7→8 (the 8-stage
point) and `N_ROWS_BUFFER` 1024→128 (so the carrier-envelope graph has 1 row
group → 1 edge per FullBarrier boundary, under stock `kMaxEdgesPerNode=272`)
are bumped. `TOKEN_COL_CAP`, `MAX_JOBS_PER_STAGE`, `kMaxEdgesPerNode` all
stay stock — vs the GEMM run's five carrier bumps. The 128-row slab is still
128× the 1-row batch. The job-count sweep stops at 256 jobs because
`MAX_COMPLETION_COL_GROUPS = 256`; `COL=16` (512 jobs) exceeds it.

---

Node `gpu_l20` (the handoff's target) was unreachable from the authoring
session; the run was executed on `gpu_node` at the user's direction. The
GEMM run was also on `gpu_node` (same L20X, 132 SMs, sm_90), so the
cross-regime comparison (§5) is like-for-like on hardware.
