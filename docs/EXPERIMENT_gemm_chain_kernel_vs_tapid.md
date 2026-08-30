# Chained-GEMM: kernel launches vs TAPID

Branch `experiment_GEMM_kernel_vs_TAPID`. Node `gpu_node`, one GPU, `ARCH=sm_90`.

    Y = ((((X · A) · B) · C) · D)   four square FP32 8192³ GEMMs
                                    FULL barrier between every pair

Activation on the left, because that is TAPID's `DataBlock` layout: a
[rows, cols] activation times a K-major [K, N] weight. It is the transpose of
`D·(C·(B·(A·X)))` and identical in cost, shape and dependency structure.

The question was where TAPID loses to four plain kernel launches. The answer is
that it loses in four separable places, and **not** in the one the architecture
exists to fix.

---

## 1. What makes this controlled

Every rung calls the *same* `__device__` function — `include/kernels/gemm_chain_tile.cuh`
— over the *same* 128×128 tile decomposition. The TAPID WorkerOP
(`tests/gemm_chain/gemm_chain_workerop.cu`) is a 15-line adapter that unpacks
`TileCtx` and calls it. Nothing about the arithmetic differs between rungs.

The tile is a textbook register-blocked SGEMM: 128×128 per CTA, 256 threads laid
out 16×16 (matching `WORKER_BLOCK_X/Y`), 8×8 accumulators per thread read as two
`float4` halves, `BK=8` double-buffered through registers, 16 KiB of shared
memory. It reaches **42.6 TFLOP/s** on this part, which is where a good
hand-written FP32 SGEMM should land.

Every rung's output is **bit-identical** to the reference — `exact =
67108864/67108864` elements, `rel_rms = 0`, including TAPID's. There is no
accuracy/speed trade hiding anywhere in this comparison.

## 2. The rungs

The rungs vary **two independent axes**: grid width (how many CTAs), and what
supplies the barrier between one GEMM and the next.

| rung | launches for 4 GEMMs | grid width | inter-GEMM barrier | tile index from | blocks co-resident? |
|---|---|---|---|---|---|
| **L1 launch** | 4 | 4096, one per tile | kernel boundary | `blockIdx` | no — each exits after one tile |
| **L2 stride** | 4 | `grid_ctas` | kernel boundary | `blockIdx` + grid stride | no — each exits at end of launch |
| **L3 fused** | **1** | `grid_ctas` | `cg::grid_group::sync()` | `blockIdx` + grid stride | **yes, required** |
| **L4 tapid** | 0 — resident since startup | `N_WORKERS_PER_DEVICE` | graph dependency edge | atomic `next_tile.fetch_add` | **yes, required** |

* **L2 − L1** isolates grid width alone. Both still relaunch per GEMM.
  **L2 is not persistent across the chain** — it was originally named
  `GemmPersistKernel`, which was wrong and is now `GemmStrideKernel`. Its only
  distinction from L1 is a narrow grid walked with a grid-stride loop, so
  TAPID's CTA count can be reproduced with nothing else changed.
* **L3 − L2** isolates the barrier. Same width, but blocks are created once and
  do not exit until all *n* GEMMs are done, so the grid must be fully
  co-resident — a cooperative launch, exactly TAPID's constraint. **L3 is the
  rung shaped like TAPID.**
* **L4 − L3** is everything else TAPID does: per-job acquisition off a
  dependency graph instead of an arithmetic tile index.

Three side rungs charge TAPID's other structural differences against L2:

| rung | what it adds to L2 |
|---|---|
| **L2d daemon** | 6 CTAs polling device memory for the life of the work, like `N_DAEMON_BLOCKS`. |
| **L2i indirect** | the tile reached through a `__device__` function pointer, like `g_worker_fn_table[]`. |
| **L2x both** | indirect **and** daemons: every structural difference from TAPID's launch except the scheduler. |

Each rung is measured at 1, 2, 4 and 8 chained GEMMs, so a least-squares fit
separates fixed per-batch cost (intercept) from per-GEMM cost (slope). The fits
are essentially perfect — every baseline intercept is under 0.1 ms.

## 3. Headline

Four chained 8192³ FP32 GEMMs, median of 5:

| | ms | TFLOP/s | vs L1 |
|---|---|---|---|
| L1, four launches + sync | **103.2** | 42.6 | 1.00× |
| L4, TAPID graph | **634.4** | 6.9 | **6.15×** |

TAPID delivers **16 %** of the throughput the same arithmetic reaches through
four `<<<>>>` launches.

## 4. Where it goes

Per-GEMM slopes and the fixed term, from the four-point fit:

| rung | ms per GEMM | fixed ms | TFLOP/s |
|---|---|---|---|
| L1 launch | 25.80 | 0.0 | 42.6 |
| L2 stride | 44.41 | 0.1 | 24.7 |
| L2d daemon | 45.82 | −0.1 | 24.0 |
| L2i indirect | 58.04 | 0.0 | 18.9 |
| L2x both | 58.07 | 0.0 | 18.9 |
| L3 fused | 44.52 | 0.0 | 24.7 |
| **L4 tapid** | **87.43** | **293.7** | — |

Reading it as a ladder, per GEMM:

```
  25.80  the work itself, machine saturated               L1
+ 18.61  only 80 of 132 SMs are workers                   -> L2  44.41
+  1.41  6 daemon CTAs polling                            -> L2d 45.82
+ 13.63  indirect WorkerOP dispatch                       -> L2i 58.04
+ 29.36  graph acquire / retire / FullBarrier             -> L4  87.43
──────
  87.43  and once per batch: +293.7 ms of host-API path
```

At 4 GEMMs that is 103.2 real, +74.4 idle SMs, +5.6 daemons, +54.5 indirection,
+117.4 scheduler, +293.7 fixed = 648.8 against 634.4 measured.

### 4.1 The premise costs 0.2 %

**L3 − L2 = 0.11 ms per GEMM.** Replacing a kernel launch and a device-wide
sync with an in-kernel grid barrier is worth *nothing* at this granularity — 0.4
ms across the whole 4-GEMM chain. The thing the persistent megakernel is
designed to eliminate is already free; the machinery that replaces it costs
60 ms per GEMM. A persistent runtime has to earn its keep in *overlap*, and a
FullBarrier chain offers none to earn.

### 4.2 80 workers on a 132-SM part — 1.65×

`N_WORKERS_PER_DEVICE` is the literal `80` in `config.cuh`, with the comment
"80 + 6 daemons = 86 (L20=92 SMs)". This node reports `NVIDIA L20X` but is
**compute capability 9.0 with 132 SMs**.

The table below is the **`L2` baseline kernel, not TAPID**: `--cta-sweep`
relaunches `GemmPersistKernel` at each grid width, 4 chained GEMMs, median of 3,
every row a measured run. TAPID cannot be swept this way — `omni_entry` is
persistent and must be fully co-resident, so 264 / 528 / 4096 CTAs would
deadlock before doing any work. What it establishes is that *the machine*
weak-scales with CTA count, which is what makes "80 of 132 SMs" a real loss.
TAPID's own worker sweep is in the addendum and needed a separate compile per
point.

| CTAs | 32 | 64 | 80 | 96 | 132 | 264 | 528 | 4096 |
|---|---|---|---|---|---|---|---|---|
| ms (4 GEMMs) | 435.4 | 218.1 | 177.8 | 147.2 | 109.8 | 103.5 | 103.8 | 104.0 |
| TFLOP/s | 10.1 | 20.2 | 24.7 | 29.9 | 40.1 | 42.5 | 42.4 | 42.3 |

80/132 of the machine, for a compile-time constant. This is the cheapest 1.65×
in the report.

### 4.3 The registry's indirect call — 1.31×

**L2i is the same tile, same registers' worth of work, same everything, reached
through a `__device__` function pointer: 58.04 vs 44.41 ms per GEMM.**

`nvlink -v` on the identical source:

| | registers | stack | shared | lmem |
|---|---|---|---|---|
| `GemmPersistKernel` (direct) | 128 | 0 | 17408 | 0 |
| `GemmPersistIndirectKernel` | **254** | 144 | 17408 | 0 |
| `omni_entry` | **254** | 8328 | 73904 | 0 |

An indirect callee cannot be inlined, so ptxas gives it ABI treatment and the
allocation jumps to the architectural ceiling. This is what `REGISTER_WORKER_OP`
buys the "no core edits" property with, and it is a flat ~31 % tax on any body
whose hot state is a large register accumulator.

Three plausible explanations were **refuted** by measurement, not argument:

* **register spilling** — `nvlink` reports `0 bytes lmem` for `omni_entry`.
  The 8328-byte stack frame is ABI, not spill.
* **the L1/shared carve-out** — `omni_entry` reserves 73904 B of shared against
  the baseline's 17408 B, and on sm_90 shared and L1 share 256 KB. Making the
  baseline *request* 73904 B while still touching only 16 KiB moved it by
  **0.05 %** (177.88 → 177.80 ms).
* **daemon CTAs stealing bandwidth** — reproducing 6 zero-backoff pollers around
  the same GEMM costs **3.1 %** (177.83 → 183.18 ms), real but an order of
  magnitude too small.

### 4.4 The scheduler — 29.4 ms per GEMM

**L4 − L2x = 29.36 ms per GEMM**, with the CTA count, the indirection and the
daemons all already paid for. At 4096 tiles over 80 workers that is ~51 jobs per
worker, so ~570 µs of scheduling per job. The `gemmexp_profile` build agrees:

```
[profile 4 stages] capture 359.7 ms, 16384 jobs over 80 workers
  per job (us): body 1332.1 | dequeue->dispatch 10.4 | retire 33.3
                | retire->next dequeue 263.1
  peak concurrent CTAs in a body: 80 of 80; mean 60.7
```

`retire → next dequeue` is 263 µs per job — the dominant scheduler term, and 20×
the dispatch and retirement costs combined. Mean concurrency is 60.7 of 80
workers (76 %), with the peak reaching all 80: the workers are not starved of
*available* work, they are slow to pick it up.

### 4.5 A 294 ms host-API tax per batch

The intercept is not GPU time at all. The device-side capture for a 4-stage
batch is 359.7 ms against a 711 ms wall.

* **`SubmitToken` alone is 69 ms.** `src/io_interface.cu` builds the queue entry
  as `std::vector<uint8_t>(bytes, bytes + nbytes)` — a 256 MiB allocate-and-copy
  of the caller's activation, on the caller's thread, before anything reaches
  the GPU.
* The H2D and D2H are **pageable** `cudaMemcpy2D`; the same 512 MiB of traffic
  measures 51 ms as a plain pageable copy, so the rest is queue handoff and the
  `HOST_MONITOR_SLEEP_MS` poll intervals of the MoveIn/MoveOut threads.

This term scales with rows, not with stages: 11 ms at M=512, 89 ms at M=2048,
294–343 ms at M=8192.

## 5. Two sweeps that pinned the diagnosis down

**K sweep (4 stages, tile grid and job count held fixed, work per job scaled):**

| K | L1 | L2 | L4 tapid | L4 − L2 |
|---|---|---|---|---|
| 8192 | 103.4 | 178.0 | 684.9 | 506.9 |
| 2048 | 26.1 | 45.0 | 545.0 | 500.0 |
| 1024 | 13.1 | 22.8 | 542.7 | 519.9 |
| 512 | 6.7 | 11.5 | 558.1 | 546.6 |

Shrink the arithmetic 16× and TAPID's overhead does not move. **TAPID's cost is
latency, not throughput** — which is what sent the investigation at the
dispatch path and the host path rather than at the kernel.

**M sweep (per-GEMM slope and fixed term vs rows):**

| M | L2 slope | L4 slope | L4 − L2 | L4 intercept |
|---|---|---|---|---|
| 512 | 3.44 | 14.17 | 10.72 | 11.3 |
| 2048 | 11.18 | 29.36 | 18.17 | 88.5 |
| 8192 | 44.45 | 85.56 | 41.12 | 343.2 |

Per-stage overhead is roughly **10 ms fixed + 3.7 µs per row**; the batch-fixed
term is almost entirely per-row and therefore host-copy shaped.

## 6. What to do

Ordered by measured payoff on this workload.

1. **Derive `N_WORKERS_PER_DEVICE` from `multiProcessorCount`** instead of the
   compile-time `80`. Free **1.65×** on this part, and correctness-neutral. The
   config comment currently names a GPU that is not the one it runs on.
2. **Stop reaching hot WorkerOP bodies through a function pointer** — **1.31×**.
   The Tier-1 `WorkerDispatch` switch already inlines; generalising it (an X-list
   or a registration macro that also emits a switch arm) would keep the SDK's
   drop-in property while letting ptxas inline and allocate 128 registers instead
   of 254. The fn-pointer table stays as the fallback for cold ops.
3. **Stop copying the caller's activation in `SubmitToken`** — 69 ms per 256 MiB
   batch, pure host waste. Borrow the pointer for the lifetime of the request, or
   copy straight into a pinned staging buffer. Make the H2D/D2H pinned while
   there.
4. **Attack `retire → next dequeue` (263 µs/job)** before anything else in the
   scheduler; dispatch (10 µs) and retirement (33 µs) are already small.
5. **Do not spend effort on kernel-launch elimination.** It is worth 0.2 % here.

## 7. Caveats, and one bug found in passing

* One card, one square GEMM chain. TAPID is built for cross-device MoE traffic
  where the graph can overlap stages, and a FullBarrier chain deliberately
  denies it that. The *fixed* costs measured here (§4.2, §4.3, §4.5) apply to
  every workload; the scheduler term (§4.4) is the one a friendlier dependency
  pattern could amortise.
* Absolute timings from the `gemmexp_profile` build are not comparable to the
  production build — read it for the body-vs-idle split only.
* **The CoreProfile worker-state histogram is dead.** Every worker reports
  100 % of its recorded state time in `ReadyQueuesEmptyWaitListEmpty` and zero
  in `WorkerOp`, in a run where the same profiler recorded 16384 completed job
  bodies. The state tracker was not carried through the S5c graph rework. Worth
  its own issue — anything that has been reading that histogram since has been
  reading a constant.

## 8. Reproducing

```bash
make ARCH=sm_90 -j32 gemm-chain-bench gemm-chain-profile
./build/gemm_chain_bench --rows 8192 --stages 1,2,4,8 --reps 5 --indirect --daemons 6
./build/gemm_chain_bench --no-tapid --rows 8192 --stages 4 --cta-sweep
./build/gemm_chain_profile --no-baseline --rows 8192 --stages 4
```

Flags: `--k K` (registered at 4 stages for K ∈ {2048, 1024, 512}), `--ctas N`,
`--smem BYTES`, `--daemons N`, `--indirect`, `--cta-sweep`, `--no-tapid`,
`--no-baseline`.

The carrier reshaping (`N_ROWS_BUFFER` 1024→8192, `TOKEN_COL_CAP` 17408→8192,
`MAX_JOBS_PER_STAGE` 2048→4096, `kMaxStagesPerNode` 7→8, `kMaxEdgesPerNode`
272→32768) lives entirely in the `gemmexp` / `gemmexp_profile` object sets. No
existing target sees a changed constant.

---

# Addendum: max workers, no coordination daemons, steady-state timing

Two changes on top of everything above.

**Worker count is now a knob.** `TAPID_TEST_WORKERS` overrides
`N_WORKERS_PER_DEVICE`; `TAPID_TEST_NO_COORD_DAEMONS` drops the four
coordination daemons (a single-device DenseWeight run never wakes them),
leaving JobIssuer and HostCommandDecoder. The launch now prints
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` against the requested CTA count.

**Timing is now reported as a steady state.** `T(8) − T(4)` is the wall clock of
four chained GEMMs with every stage-count-independent cost differenced away by
construction — no model, no fit. For the launch rungs that is first launch to
last sync; for TAPID it is batch-in to result-out minus admission, the host
copies, `InitBatch` and publication. This is the like-for-like comparison.

## A ceiling at 128 CTAs, not 132

| workers + daemons | CTAs | result |
|---|---|---|
| 126 + 2 | 128 | runs |
| 130 + 2 | 132 | **deadlocks** |

`omni_entry` is `__launch_bounds__(256, 1)` and the occupancy query reports
1 CTA/SM × 132 SMs = 132, i.e. exactly enough. It still hangs — the baselines
complete at 130 CTAs in the same process, then the TAPID rung never returns.
This reproduces the warning already in `config.cuh` ("even the exact-capacity
84 + 8 setting hangs in practice"): the persistent runtime needs real SM
headroom, not arithmetic headroom.

So **126 workers is the practical maximum here**, and the four coordination
daemons are worth exactly four of them — with them on, the same 128-CTA ceiling
allows 122. Disabling them is a 3.3 % larger worker pool, not a step change.

## Steady state, four chained 8192³ GEMMs

`N_WORKERS_PER_DEVICE` is compile-time, so this is five separate builds
(`GEMMEXP_WORKERS=W`, object dir cleared between each), five binaries, each run
under its own reservation. Every row is a measured TAPID run. `--ctas` defaults
to `N_WORKERS_PER_DEVICE`, so `L2` co-varies and lands on the CTA-sweep curve
above independently — 177.47 / 146.97 at 80 / 96 workers against 177.77 / 147.16
measured standalone, 0.2 % across separate builds and processes.

| workers | L1 launch | L2 stride | L3 fused | L4 tapid | L3 − L2 | L4 / L1 | **L4 / L3** |
|---|---|---|---|---|---|---|---|
| 80 | 103.19 | 177.47 | 177.95 | 366.96 | 0.48 | 3.56× | **2.06×** |
| 96 | 103.19 | 146.97 | 147.63 | 325.13 | 0.66 | 3.15× | **2.20×** |
| 112 | 103.19 | 126.81 | 127.13 | 309.76 | 0.32 | 3.00× | **2.44×** |
| **126** | **103.16** | **113.04** | **113.57** | **306.88** | **0.54** | **2.97×** | **2.70×** |

Per-GEMM fit slopes over the same runs:

| workers | L1 | L2 | L3 | L4 tapid | L3 − L2 | **L4 − L3** |
|---|---|---|---|---|---|---|
| 80 | 25.80 | 44.43 | 44.51 | 89.45 | 0.08 | **44.95** |
| 96 | 25.80 | 36.80 | 36.90 | 80.14 | 0.11 | **43.24** |
| 112 | 25.80 | 31.70 | 31.78 | 77.97 | 0.08 | **46.19** |
| 126 | 25.80 | 28.28 | 28.39 | 77.14 | 0.11 | **48.75** |

### L3 is the number TAPID should actually be measured against

L3 is a from-scratch, naively constructed implementation of TAPID's own
architecture: persistent blocks that never exit, a device-memory barrier between
stages, a static graph. It lands at **1.10x** the launch reference. TAPID lands
at 2.97x.

So TAPID's deficit is not 2.97x against kernel launches — it is **2.70x against
a naive implementation of what it is**. And that gap *widens* as workers are
added (2.06x -> 2.70x), because L3 scales with the pool and TAPID does not.

One grid barrier costs **~0.13 ms and is flat in grid width** (L3 - L2 over four
barriers, at every worker count). TAPID's per-stage overhead is 48.75 ms.
**375x more expensive per stage boundary**, for the same logical event.

### The headline moved, and then stopped moving

Excluding the host path and running every worker the hardware allows, TAPID is
**2.97×** the four-launch reference — down from 6.15× on the original
submit-to-fetch, all-defaults measurement. Roughly half that improvement is the
worker count and half is excluding the 294 ms host-API term.

### The new finding: TAPID's overhead does not parallelise

`L2` scales almost ideally with worker count — 44.43 → 28.28 ms/GEMM for a 1.58×
wider pool, against an ideal 1.58×. **`L4 − L2` does not move at all**: 45.0,
43.3, 46.3, 48.9 ms per GEMM across a 1.58× change in workers, if anything
drifting *up*.

That is a different statement from anything in the main report. It means the
~46 ms/GEMM TAPID adds is not work distributed over workers — it is a
serialized term. Adding workers shrinks the part of the wall clock that is
arithmetic and leaves TAPID's share untouched, so the *ratio* gets worse the
faster the machine gets: at 80 workers the overhead is 101 % of the compute, at
126 workers it is 173 %.

The 12.25 ms/GEMM indirect-dispatch tax measured earlier *is* per-job work and
should have fallen to ~7.8 ms at 126 workers. It did, and the total still didn't
move — so the serialized remainder grew from ~33 to ~41 ms/GEMM. The natural
suspect is the single `JobIssuer` CTA (role 0, one CTA on one SM) and the
frontier-acquisition path behind it, which is exactly where the earlier
263 µs/job `retire → next dequeue` gap lives.

### What this changes about the recommendations

1. **Raising the worker count is still the cheapest win** — 3.56× → 2.97×, and
   `L2` alone goes 1.72× → 1.10× of the reference. But cap it at
   `multiProcessorCount − N_DAEMON_BLOCKS − 4`, not at the SM count: 132 CTAs
   deadlocks.
2. **Dropping the coordination daemons is bookkeeping, not a win.** Four CTAs,
   ~3 % of the pool.
3. **The serialized scheduler term is now the top item**, ahead of the indirect
   call. It is what stops TAPID from tracking the hardware, and it is the only
   term in the ladder that gets *relatively* worse as the machine gets wider.

## The serialization, named

`gemmexp_profile` rebuilt at 126 workers, against the same probe at 80:

| per job (µs) | 80 workers | 126 workers |
|---|---|---|
| body | 1332.1 | 1537.5 |
| dequeue → dispatch | 10.4 | 11.8 |
| retire | 33.3 | 50.3 |
| **retire → next dequeue** | **263.1** | **608.7** |
| mean concurrent CTAs in a body | 60.7 of 80 (76 %) | 79.9 of 126 (63 %) |

The acquisition gap **2.3×** on a 1.58× wider pool, so the total time workers
spend waiting to pick up their next job *rises* (13.5 → 19.8 ms per stage) even
though each worker now handles fewer jobs (51.2 → 32.5). Worker occupancy falls
from 76 % to 63 % for the same reason.

That is the signature of a contended acquisition path, not of a busy one: the
cost per job grows with the number of contenders. It is why `L4 − L2` is flat
across the sweep, and it puts the ceiling on what more workers can buy.

(The baseline's per-job body time is unchanged across the same sweep —
28.28 ms/GEMM × 126 CTAs ÷ 4096 tiles = 870 µs at 126 workers against 868 µs at
80 — so the body column above moving 1332 → 1538 is TAPID's, not the kernel's.)

---

# Addendum 2: how many CTAs can TAPID actually hold, and does it help?

The obvious next lever is co-residency. A `<<<4096, ...>>>` launch works for the
baseline, so why not for TAPID?

**Because oversubscription is not concurrency.** L1 and the `w = 4096` row of the
CTA sweep are 4096 blocks that each compute one tile and *exit*; the hardware
runs ~132 at a time and backfills. TAPID cannot use that mechanism at all — its
workers must survive across every FullBarrier, so every worker CTA must be
simultaneously resident. That is a real asymmetry, and it is what the 132-CTA
deadlock is about.

## What binds co-residency

`omni_entry` on sm_90, coordination daemons compiled out:

| limit | arithmetic | blocks/SM |
|---|---|---|
| registers | 65536 / (254 x 256) | **1** — binds |
| shared memory | 227 KB / 30368 B | 7 |
| warp slots | 64 / 8 | 8 |
| block slots | hardware | 32 |

(Shared fell 32944 -> 30368 B when `TAPID_TEST_NO_COORD_DAEMONS` removed the
coordination daemons' static allocations.)

## The deadlock boundary is exactly one free SM

| workers + daemons | CTAs | result |
|---|---|---|
| 127 + 2 | 129 | runs |
| 128 + 2 | 130 | runs |
| 129 + 2 | 131 | runs |
| 130 + 2 | 132 | **deadlocks** |

131 of 132 SMs is fine. 132 hangs. Not a margin — the persistent grid needs one
SM left free for something else in the process to place a block on (the
ActionMonitor stream's copies are the obvious candidate). `config.cuh`'s "keep
four SMs of scheduling headroom" is over-conservative by three, but the failure
it guards against is real and reproducible.

## Raising the ceiling to 2 CTAs/SM

`__launch_bounds__(256, 2)` gives `omni_entry` a 128-register budget, and nvlink
refuses it outright for two independent reasons:

```
entry function '_Z10omni_entryv' with max regcount of 128 calls function
  '_Z14PersistentCorej' with regcount of 150
entry function '_Z10omni_entryv' with max regcount of 128 calls function
  '_Z8DownBodyRN5tapid7TileCtxE' with regcount of 254
```

1. **`PersistentCore` alone needs 150 registers** — the worker loop exceeds the
   budget before any body runs. 2 CTAs/SM is impossible even with a
   zero-register WorkerOP until that loop is reworked.
2. **`DownBody` needs 254, and this binary never runs it.** It lives in
   `src/kernels/expert_ffn.cu` and no SOP here names it. It is reachable only
   because it is *registered*: the fn-pointer table makes every registered body
   a possible callee of `omni_entry`, so nvlink budgets for the worst one.

That second point is the indirect-dispatch finding again, in a harder form:
**the megakernel's register budget — and therefore its co-residency, and
therefore the whole worker pool size — is set by the most register-hungry
WorkerOP anywhere in the binary, used or not.** Register one greedy op and every
SM drops to one CTA, for every workload, permanently.

## Forcing it through, and what it costs

`--maxrregcount=128` set-wide makes the link succeed at REG:128, and the launch
confirms `2 co-resident per SM x 132 SMs = 264`. 250 workers + 2 daemons = 252
CTAs, all resident, runs clean. `T(8) - T(4)`, ms:

| build | workers | CTAs | omni regs | L1 | L2 | L3 | **L4** |
|---|---|---|---|---|---|---|---|
| `w126_m1` | 126 | 128 @ 1/SM | 254 | 103.16 | 113.04 | 113.57 | **306.9** |
| `w127_m1` | 127 | 129 @ 1/SM | 254 | 103.24 | 113.20 | 113.73 | **363.6** |
| `w128_m1` | 128 | 130 @ 1/SM | 254 | 103.23 | 109.88 | 110.15 | **276.8** |
| `w129_m1` | 129 | 131 @ 1/SM | 254 | 103.42 | 109.88 | 110.76 | **320.9** |
| `w126_m1r128` | 126 | 128 @ 2/SM | 128 | 104.66 | 109.58 | 111.68 | **371.1** |
| `w250_m2r128` | 250 | 252 @ 2/SM | 128 | 104.62 | 109.39 | *skipped* | **409.8** |

L3 is skipped at 250 CTAs because its own occupancy query returns 132
co-resident: **the cooperative path has the same ~1 CTA/SM ceiling**, so "go
wider" is not available to it either.

Two separable costs:

* **the register cap to get there: +21 %** (306.9 -> 371.1 at the same 126
  workers). The standalone tile is nearly unaffected (L1 103.2 -> 104.7) because
  it already used exactly 128 registers; the megakernel is not.
* **the wider pool itself: +10 % on top** (371.1 -> 409.8). Doubling the workers
  made it worse again, which is what the serialization predicts — 80 -> 126
  workers already took the acquisition gap 263 -> 609 us, and 250 contenders is
  worse still.

Net, 126 -> 250 workers is **34 % slower**.

## There was little on the table to begin with

`L2` at 250 CTAs is 109.39 ms against 109.58 at 126 CTAs — the baseline gains
nothing past ~132 either, which the CTA sweep already showed (132 -> 109.8,
264 -> 103.5). **Everything beyond one CTA per SM is worth <= 6 %, for anyone.**
The machine is saturated at its SM count for this kernel, so the "more CTAs"
lever has ~6 % of upside in the best case and is negative for TAPID.

## Reproducibility caveat

These runs used `--stages 4,8` only. TAPID's run-to-run scatter at fixed
configuration is large:

| | L1 | L2 | L4 |
|---|---|---|---|
| spread over 126-129 workers | 103.16-103.42 (±0.13 %) | 109.6-113.2 (±1.8 %) | **276.8-363.6 (±14 %)** |

So no trend should be read into 126 vs 127 vs 128 vs 129 — that is noise. What
survives it is the boundary (131 runs, 132 hangs) and the two deltas above,
which are 21 % and 34 % against a ±14 % band and are backed by a matched
control at equal worker count.

TAPID being ~100x less reproducible than the same arithmetic through kernel
launches is itself a finding, and consistent with a contended acquisition path
whose wall clock depends on how the contention happens to resolve.
