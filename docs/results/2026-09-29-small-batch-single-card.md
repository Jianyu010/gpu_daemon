# Small-batch single-card efficiency (Qwen3.6-27B, TAPID, one L20X)

Branch `claude/small-batch-1c` (base dev `b8c63f0`). Session prompt:
`docs/superpowers/prompts/2026-09-29-small-batch-single-card-exploration.md`.
Goal: small-batch / decode-like latency on ONE card. Every idea is a hypothesis until measured;
nothing lands unless it passes the acceptance rules (strict G1.0 correctness, no deterioration at
K=1 T=1/4/16/64/1024 and K=4 4/32/64/1024, measurable improvement, full 4-GPU gates).

Prior facts are NOT re-derived here; see `docs/results/2026-09-28-tp-small-batch-k1-decomposition.md`
(branch `claude/tp-small-k1`) and `docs/results/2026-09-28-qwen36-bf16-baseline.md`
(branch `claude/bf16-baseline`).

## Harness

`scripts/benchmark/sb_bench.py` — one process, one library, one Session (work_slabs 16, so K=4
admits all four), production pyshim only:

- K=1 serial latency at T = 1, 4, 16, 64, 1024: 1 warmup per T, 5 repeats, repeats interleaved
  round-robin across T (rotated start) so a slow patch hits every T.
- K=4 streamed throughput at T = 4, 32, 64, 1024: submit 4, fetch 4, `4T / elapsed`; 3 repeats,
  interleaved across T.
- Correctness on EVERY output: bit-identity (`max|out − ref| == 0`) against the dev base's own
  outputs saved with `--save-ref` (covers T=1/16, which have no HF golden), plus rel_rms vs the HF
  goldens at 4/32/64/1024 and its relative delta from the recorded strict values
  (`prefill_core_profile.EXPECTED_REL_RMS`; acceptance = 0.0).
- A/B protocol: arms run as separate processes inside ONE `gpu run` reservation, alternating
  (per `scripts/benchmark/README.md`); never compare across reservations.

The copied TP scripts (`tp_k1_profile.py`, `tp_k1_decompose.py`, `tp_boundary_phases.py`,
cherry-picked without the profiling-instrumentation commits) are used for profile-build
decompositions only.

## Dev baseline (re-measured this session)

Run: `/data/ljy/sb/run_base.sh` (1 GPU, `gpu run`), evidence `/data/ljy/sb/base/`.
Two dev processes (A saves the references, B checks bit-identity against A) = between-process
spread.

Ran 2026-09-29 01:08–01:19 on one L20X (GPU 5 of the shared box), loadavg 18–301 during the
run (another user's burst hit dev-A's K=4 phase). Every one of the 2×(5 warmup + 25 K=1 + 48 K=4)
outputs is finite and bit-identical to the saved dev-A reference; rel_rms relative delta vs the
strict HF-golden values = 0.0 at 4/32/64/1024.

| K=1 latency (ms) | T=1 | T=4 | T=16 | T=64 | T=1024 |
|---|---:|---:|---:|---:|---:|
| dev-A median (min–max spread, n=5) | 84.70 (1.5%) | 100.92 (1.1%) | 203.97 (0.6%) | 572.75 (0.6%) | 2935.0 (0.8%) |
| dev-B median (spread, n=5) | 84.93 (0.5%) | 101.32 (1.0%) | 203.30 (0.8%) | 573.23 (1.9%) | 2955.2 (1.1%) |
| 2026-09-28 reference (tp_k1_profile, 7 reps) | 83.5 | 100.2 | 202.2 | 572.0 | — |

| K=4 throughput (tok/s) | T=4 | T=32 | T=64 | T=1024 |
|---|---:|---:|---:|---:|
| dev-A median (spread, n=3) | 72.70 (12.8%) | 147.86 (1.7%) | 137.14 (2.1%) | 398.85 (7.1%) |
| dev-B median (spread, n=3) | 74.19 (0.3%) | 147.84 (0.3%) | 137.48 (0.4%) | 409.38 (2.0%) |

Between-process agreement is within ~1% (K=1) and ~2.6% (K=4 at 1024, where dev-A's waves ran
under loadavg 97–301). The K=4 T=4 wave is only ~0.22 s, so single waves are noise-prone; A/B runs
use 5 K=4 repeats. The 2026-09-28 K=1 numbers and the README K=4 numbers are reproduced.
| README d77242d (K=4, WORK_SLABS=16 build) | 74.8 | 151.3 | 139.0 | 405.9 |

Gates on the dev base: full 4-GPU `run_gates.sh` on the #194 merge tree (content-identical to
`b8c63f0`) is ALL PASS 20/20 (`/data/ljy/pr194-gates/gates.log`, 2026-09-29). Not re-run.

## Line 2 coordination state (tensor cores)

hp-laptop main checkout (`~/software/gpu_daemon`, branch `enabling-tensorcore`, owned by Codex) is
at `8eccc54` (pre-#192) with UNCOMMITTED standalone work: `gemm_w_tc*` WorkerOPs (naive
WMMA TF32/BF16 + cp.async double-buffered variant) registered as separate SOPs over a
synthetic 8192³ GEMM, a cuBLASLt comparison, and an `sm_90` rebuild. Last activity 2026-09-24;
nothing touches the Qwen model path. Not duplicated here; line 2 starts only after line 1 and
will measure against it before writing anything.

## Line 1 — body efficiency at small T

### What the existing T=1 profile already says (no new run; `/data/ljy/tpsb-k1/prof-single-T1.json`)

Per-op aggregate from the 2026-09-28 one-card T=1 profile build (jobs = over the request):

| op | jobs | jobs/layer | mean job µs | peak CTAs |
|---|---:|---:|---:|---:|
| gate_up_swiglu | 4352 | 68 | 203.7 | 68 |
| down_accum | 1280 | 20 | 350.1 | 20 |
| gdn_input_proj | 3120 | 65 | 127.4 | 65 |
| out_proj_accum (GDN) | 960 | 20 | 133.4 | 20 |
| qkv_proj | 896 | 56 | 123.3 | 56 |
| fa_out_proj_accum | 320 | 20 | 134.1 | 20 |
| all others (norms, conv, scan, attn) | | | ≤ 16.5 | |

At T=1 every GEMM stage is ONE partial wave of 1×256 thin jobs on 120 workers, so a stage lasts
one job. MLP per layer = rmsnorm 16 + gate_up 204 + down 350 ≈ 570 µs of the measured 616 µs
body. Per job, gate_up streams 5120×256×2 weights×2 B = 5.24 MB in 204 µs and down streams
17408×256×2 B = 8.91 MB in 350 µs: both **≈ 25.6 GB/s per CTA**. 120 CTAs at that rate would be
≈ 3.1 TB/s, but down/out_proj/fa_out run 20 CTAs (0.5 TB/s) and gate_up/gdn_input/qkv 56–68.
So the "≈ 236 µs fixed per MLP body" of the fit is not a fixed overhead: it is the sum of
single-wave stage times at a per-CTA streaming ceiling with most workers idle.

Why a CTA is capped: the thin body (`models/workerop/common/thin_gemm.cuh`) gives each thread ONE
output column and walks K sequentially with U=64 register loads in flight. Bytes in flight per
stage = N_cols × U × 2 B (× weights) regardless of tiling (narrower column tiles leave threads
idle at rows=1: `ThinGemmSlotFor` splits rows, not K). Down (N=5120) has only 655 KB in flight
device-wide.

### H1 (first hypothesis) — per-CTA streaming cap × under-occupancy, not fixed cost

> At T ≤ 4, a thin-GEMM job's time is set by its CTA's own loads-in-flight (~25 GB/s/CTA),
> independent of how many other CTAs run; HBM is not the limiter. Therefore stage time =
> per-job time, and a body that moves more bytes in flight per CTA (smem-staged W, k-order
> preserved) AND a tiling that fills all 120 workers would cut the T=1 GEMM stages by ≥ 3×
> bit-identically.

Measurement (op_body_bench, production bodies, same run as the baseline):
`--ops gate_up,down_accum --shapes 1x256,1x128,1x64,4x256 --ctas {1,20,68,120}`.

- P1 (per-CTA, not device, bound): 1x256 per-job time at ctas=1 ≈ 20 ≈ 68 (within 10%); only at
  120 may it rise. **Refuted** if ctas=1 is ≥ 1.3× faster than ctas=20 (then the device side
  already saturates and occupancy will not help).
- P2 (per-thread bound): 1x128 and 1x64 per-job time ≈ 1x256 (half/quarter the bytes, but also
  half/quarter the active threads). **Refuted** if 1x128 is ≈ half of 1x256.
- P3 (weights dominate at small T): 4x256 ≈ 1x256 within ~15%, explaining T=1 → T=4 being
  nearly flat (83.5 → 100.2 ms).

#### H1 verdict — VERIFIED (P1, P2), P3 REFUTED

`op_body_bench` on the dev build, production bodies, median of 3 rounds, µs per job
(`/data/ljy/sb/base/obb-ctas{1,20,68,120}.log`, loadavg 18–21):

| op / shape | 1 CTA | 20 CTAs | 68 CTAs | 120 CTAs |
|---|---:|---:|---:|---:|
| gate_up 1×256 | 180.4 | 187.6 | 211.7 | 211.8 |
| gate_up 1×128 | 184.8 | 189.8 | 204.6 | 224.5 |
| gate_up 1×64 | 188.6 | 190.3 | 205.8 | 217.2 |
| gate_up 4×256 | 313.7 | 319.4 | 328.8 | 329.2 |
| down_accum 1×256 | 351.2 | 352.6 | 351.7 | 352.3 |
| down_accum 1×128 | 363.0 | 363.3 | 371.1 | 371.2 |
| down_accum 1×64 | 378.0 | 376.8 | 389.4 | 393.7 |
| down_accum 4×256 | 748.3 | 737.9 | 737.1 | 737.5 |

- **P1 verified:** a job costs the same alone as with 20 others (down 351 vs 353 µs); even 80
  concurrent narrow `down` jobs cost only +4%. gate_up rises 17% at 68 CTAs (1.7 TB/s device-wide),
  the first sign of device-side contention. HBM is not what limits a T=1 stage.
- **P2 verified, and sharper than stated:** per-job time does not depend on column width
  (down 351 / 363 / 378 µs at 256 / 128 / 64 cols). A job's time is set by the length of each
  thread's sequential K chain (down K=17408 → ~20 ns per k-step; gate_up K=5120 with two weights →
  ~35 ns per k-step), i.e. per-THREAD load latency with U=64 loads in flight. Narrowing columns
  just idles threads, so re-tiling alone cannot help.
- **P3 refuted:** a 4-row job is 1.7× (gate_up) / 2.1× (down) a 1-row job, not ≈1×. The rows≤4
  slot uses load depth U=32 instead of 64, halving the per-thread stream. This is why
  T=1 → T=4 costs +17 ms, not ≈0.

Consequence: to fill the device while keeping each output's k-order (bit-identity), bytes in
flight must be decoupled from the per-thread register chain — all threads of a CTA stage weight
rows into shared memory with 16-B `cp.async`, and each (row, col) consumer walks K from smem in
the unchanged order. Then narrow column tiles (N / 120 workers) put every worker to use.

H2 (next, opened after this verdict) is a k-order-preserving thin body that stages
W tiles into shared memory with `cp.async` (bytes in flight bounded by smem, not registers),
measured first in op_body_bench for per-CTA GB/s and bit-identity against the current body,
then a tiling that splits columns to ~120 jobs per stage.

### H2 — staged thin GEMM (k-order-preserving cp.async ring) + all-worker tiling

Branch `claude/sb-thin-staged`. `ThinStagedGemm<NW>` in `models/workerop/common/thin_gemm.cuh`:
every thread issues 16-B `cp.async` chunks of the weight k-rows (and the X k-block) into a
shared-memory ring; each (row, col) consumer keeps ONE accumulator and walks K in order from
smem (same `acc += x * w` FMA sequence as the thin/micro-tile paths). Wired into gate_up,
down_accum, then qkv / gdn_input / gdn & fa out_proj accum. `StagedThinGemmTiling`
(qwen_tiling.cuh): rows ≤ 4 → one row tile, column tile = align8(ceil(N / n_workers)).

#### v1 (4-slot ring, 12 KB slots, rolled consumer loop) — REFUTED as a speedup; correctness VERIFIED

op_body_bench µs/job (`/data/ljy/sb/h2/obb-{dev,h2}-ctas{1,120}.log`, 1 CTA):

| shape | dev thin | v1 staged |
|---|---:|---:|
| down 1×256 | 351.2 | 917.4 |
| down 1×152 | 335.9 | 518.6 |
| down 1×48 | 364.7 | 248.7 |
| down 4×48 | 464.8 | 285.2 |
| gate_up 1×152 | 175.5 | 353.7 |
| gate_up 1×48 | 185.2 | 164.5 |

Only ~6.7 GB/s per CTA (down 1×48: 1.67 MB in 249 µs): each K block cost ~0.85 µs regardless of
its size, i.e. the rolled consumer loop serialises smem-load latency and only 3 blocks are in
flight. E2E (`h2t-2`, v1 body + tiling, `/data/ljy/sb/h2/h2t-2.log`): **every output
bit-identical to dev** (K=1 all T, K=4 all T), but K=1 T=1/4/16/64 = 92.0/120.5/269.9/770.9 ms vs
dev 84.7/100.9/204.0/572.8 — slower. Run stopped after this arm (remaining arms were v1 too).

#### v2 (8-slot ring, 6 KB slots, kb ≥ 8, consumer unrolled ×8) — REFUTED

op_body_bench v2 (`/data/ljy/sb/obb/h2v2-ctas{1,120}.log`): down 1×48 305 µs (v1 249), 1×256
1279 µs; gate_up 1×152 559 µs; out_proj 1×48 109 µs / qkv 1×120 156 µs are the only shapes near
useful. Per-block cost stayed ~0.57 µs whatever the block size. E2E not run (would only confirm a
loss); the queued A/B was cancelled.

#### Streaming probe — why the ring is slow (VERIFIED, `/data/ljy/sb/probe/p{89,90}-c{1,20,107,132}.log`)

`scripts/benchmark/stream_probe.cu`: one CTA streams a [17408 × C] BF16 slab (down_accum
geometry), rows=1. Per-CTA GB/s, 1 CTA (107 CTAs identical per CTA; sm_89 and sm_90 builds equal):

| C | thin (prod.) | ring S=4, best kb | ring S=8 | ring S=8, no consumer | ring S=32, no consumer |
|---:|---:|---:|---:|---:|---:|
| 48 | 4.1 | 7.3 (kb 64) | 7.3 | **16.6** (kb 64) | 15.1 |
| 128 | 10.7 | 13.1 | 12.9 | **20.1** (kb 32) | — |
| 256 | 21.3 | 17.1 | 14.8 | **20.3** (kb 16) | — |

- Copy rate does not depend on ring depth (S=4…32 within 10%): cp.async streaming tops out
  at ~16–20 GB/s per CTA; bytes in flight are NOT the limiter.
- The lock-step consumer (`__syncthreads` every block) halves the rate: the k-ordered FMA chain of
  a block and the next block's copy issue serialise.
- The thin path's rate ∝ active threads (4.1 → 21.3 GB/s for 48 → 256 columns), re-confirming H1/P2.

#### v3 hypothesis — warp-specialised producer/consumer

Split the CTA: consumer warps own the (row, col) accumulators, producer warps own the copies;
per-slot `full`/`empty` mbarriers (`cp.async.mbarrier.arrive.noinc`) replace the CTA barrier, so
copies run at the no-consumer rate while the chain runs underneath. Prediction: down 1×48 ≈ 105–
120 µs per job (vs 352 µs production 1×256), i.e. a one-wave down stage ~3× faster; qkv/gdn_input
narrow jobs ≈ 90 µs. Refuted if down 1×48 > 200 µs.

#### v3 probe — REFUTED (`/data/ljy/sb/probe2/p89-c{1,107}.log`)

Warp-specialised producer/consumer with per-slot mbarriers (`WsKernel` in stream_probe.cu):
C=48 best 215.5 µs (7.8 GB/s/CTA, kb 64) vs lock-step ring 228 µs and copy-only ring 101 µs;
C=96 338 µs, C=128 410 µs. Ring depth (4/8/16) and consumer-warp count (2/4) change nothing;
7 consumer warps are 2.5× worse. Per block: ≈ 250 ns fixed + ≈ 10 ns (≈ 20 cycles) per k.
So the limiter is the CONSUMER's serial per-column chain, not the copies: bit-identity pins every
output to one K-long FMA chain (down: 17408), whose floor is the FMA latency (≈ 4 cycles/k ⇒
≈ 35 µs), and the current consumer loop runs at ≈ 20 cycles/k.

Next (v4 probe): compile-time kb, float4 X loads, pointer-stepped W, blocks up to 128 k-rows —
measure consumer cycles/k directly. If it cannot get below ~8 cycles/k (≈ 70 µs for down), the
bit-identical staged line is capped at ≈ 2–3× per stage and a k-split GEMV (deterministic, but a
numeric change needing owner approval) becomes the next question.

#### Probes v4–v7 — where a bit-identical staged GEMV can go (`/data/ljy/sb/probe{3,4,5,6}/`)

stream_probe, rows=1, K=17408 (down), µs per CTA-job, 1 CTA (107 CTAs identical per CTA):

| scheme | C=48 | C=96 | C=128 |
|---|---:|---:|---:|
| production thin (register chain) | 410 | 413 | 416 |
| consumer ALONE from smem (v4, float4 X, pointer-stepped W) | **41** | 41 | 41 |
| cp.async copy ALONE, 8 warps (ring8nc best kb) | 101 | 196 | 222 |
| v4 warp-specialised, 4 consumer + 4 producer warps | 159 | 264 | 334 |
| v7 same + `__nanosleep` in mbarrier waits (32/128/512 ns) | 154–157 | — | — |
| **v7, 2 consumer + 6 producer warps, kb 128, 3 slots** | **110** | — | — |
| per-row TMA bulk (sm_90) | 494 | 494 | 509 |
| 2D TMA tensor-map box (sm_90), best (kb 256, 3 slots) | 138 | 138 | 140 |

- VERIFIED: the k-ordered chain is not the cap — a tight consumer runs K=17408 in 41 µs
  (≈ 4.7 cycles/k, the FMA-latency floor).
- VERIFIED: the copy side is. cp.async issue rate scales with the number of issuing warps; spinning
  or sleeping waits do not matter. With 6 producer warps the combined kernel runs at the copy-only
  rate (110 vs 101 µs) — 3.2× the production 352 µs per down job.
- REFUTED for this layout: TMA. 2D boxes cost ≈ 7 ns per box ROW whatever the width, so
  [K × N] slabs 48–128 columns wide are row-bound (≈ 138 µs); only a K-major weight copy would
  make rows wide. The sm_90 build gives nothing by itself here (thin/ring numbers equal on sm_89
  and sm_90 builds).

#### v5 (production) — warp-specialised staged thin GEMM

`ThinStagedGemm` rewritten: warps 0–1 consume (thread t owns columns t, t+64, t+128, t+192 of the
job, every row ≤ 4 and every weight — one accumulator each, k order unchanged), warps 2–7
produce (16-B cp.async + `cp.async.mbarrier.arrive.noinc` on a per-slot `full` mbarrier; consumers
release slots through `empty`). Ring: largest kb in [16, 256] with ≥ 3 slots inside 48 KB.

op_body_bench, 120 CTAs, µs per job (`/data/ljy/sb/v5/obb-h2v5.log`, `/data/ljy/sb/v5b/obb-h2v5b.log`;
dev thin numbers from `/data/ljy/sb/h2/obb-dev-ctas120.log` and the H1 table):

| shape | dev thin | v5 (generic consumer) | v5b (row-templated consumer) |
|---|---:|---:|---:|
| down 1×48 (107 jobs) | 375.9 | 391.2 | **154.6** |
| down 1×256 (production T=1 tile, 20 jobs) | 352.3 | 2805.5 | 949.1 |
| down 4×48 | 475.5 | 398.1 | **196.2** |
| down 4×256 (production T=4 tile) | 737.5 | 2820.3 | — |
| out_proj 1×48 | — | 144.3 | **56.9** |
| gate_up 1×152 | 213.3 | 576.7 | 361.1 |
| gate_up 1×48 (363 jobs, 3 waves) | 207.1 | 191.9 | 111.9 |
| qkv 1×120 (120 jobs) | — | 207.8 | 109.5 |
| gdn_input 1×256 | — | 714.4 | 291.5 |

- v5's generic consumer (runtime row loop, scalar X, recomputed smem indices) ran ≈ 45 cycles/k;
  v5b (row count as a template, float4 X, pointer-stepped W — the probe's consumer) reaches the
  probe's rate: down 1×48 155 µs vs 352 µs for the production 1×256 T=1 tile (2.3×); 4×48 196 µs
  vs 738 µs for the T=4 tile (3.8×).
- The staged job's time grows with columns per consumer thread, so wide tiles LOSE (gdn_input
  1×256 292 µs vs thin 127 µs). v5c: the staged path only takes jobs ≤ 64 columns (one column per
  consumer thread) and the tiling only narrows stages whose all-worker tile is ≤ 64 columns —
  down_accum, gdn/fa out_proj accum (N = 5120 → 48 columns, 107 jobs). gate_up / qkv / gdn_input
  keep the cost-table thin tiling (their narrow tiles are 2–3 waves and do not win).
- Expected T=1 gain (op-level): down (352 − 155) × 64 + out_proj/fa_out (133 − 57) × 64 ≈ 17.5 ms
  (≈ 21% of 84.7 ms); larger at T=4 (down 738 → 196 µs per layer).

#### v5c E2E A/B — VERIFIED improvement, no deterioration

`/data/ljy/sb/run_v5.sh` (one `gpu run`, GPU 7, 2026-09-29 02:15–02:30), arms interleaved
h2v5c-1, dev-2, h2v5c-3, dev-4; logs `/data/ljy/sb/v5c/*.log`. **Every output of every arm
bit-identical to the dev reference; rel_rms relative delta vs the strict goldens 0.0.** dev-2 ran
under loadavg 118 (spreads 4–16%); dev-4 (loadavg 41) is the clean dev arm and matches the
session baseline within 0.3%.

| K=1 latency, median ms (spread) | T=1 | T=4 | T=16 | T=64 | T=1024 |
|---|---:|---:|---:|---:|---:|
| dev-4 | 84.85 (0.7%) | 100.88 (0.9%) | 203.51 (1.1%) | 573.80 (0.8%) | 2931.5 (0.7%) |
| dev-2 (loaded) | 90.10 (6.4%) | 103.03 (9.1%) | 211.23 (16%) | 586.44 (4.3%) | 3199.1 (4.0%) |
| v5c-1 | **67.41** (1.4%) | **85.94** (1.2%) | 202.35 (0.9%) | 568.83 (1.8%) | 2926.5 (2.5%) |
| v5c-3 | **67.53** (10.4%*) | **85.93** (1.5%) | 202.96 (0.4%) | 569.06 (1.1%) | 2928.9 (0.9%) |
| v5c vs dev-4 | **−20.5%** | **−14.8%** | −0.4% | −0.8% | −0.1% |

| K=4 throughput, median tok/s (spread) | T=4 | T=32 | T=64 | T=1024 |
|---|---:|---:|---:|---:|
| dev-4 | 74.38 (1.2%) | 147.75 (0.5%) | 137.47 (0.4%) | 409.57 (1.1%) |
| v5c-1 | **88.72** (1.2%) | 149.86 (0.7%) | 139.58 (0.6%) | 411.44 (1.0%) |
| v5c-3 | **88.67** (0.7%) | 149.53 (0.6%) | 139.35 (0.6%) | 413.40 (1.2%) |
| v5c vs dev-4 | **+19.2%** | +1.3% | +1.5% | +0.7% |

\* one slow repeat; median unaffected. T=16/64/1024 are within noise (rows > 4 never take the
staged path). Boundary lints (`core_model_boundary.sh`, `sdk_boundary_lint.sh` incl. the Qwen
drop-in dir) OK. Strict G1.0 (`prefill_core_profile.py --expect-rel-rms strict`, production lib, 4 tokens, 3 repeats,
`/data/ljy/sb/g10/`): **PASS** on `7fdefa5` and on dev — rel_rms 0.003905662999636448, relative
delta 0.0, identity ok. Full 4-GPU `scripts/run_gates.sh --arch sm_89 --gpus "0 1 2 3"` on `7fdefa5`: **ALL GATES PASS** 20/20
(`/data/ljy/sb/gates/gates.log`, loadavg 28–72). All five acceptance rules met → PR.

#### Where T=1/T=4 time goes after v5c (profile build, `/data/ljy/sb/prof/`)

`tp_k1_profile.py` + `tp_k1_decompose.py`, one card, 5 repeats, profile lib of each tree. The
profile wall is +7% over production for both arms, so the shares carry over.

| ms per request | dev T=1 | v5c T=1 | dev T=4 | v5c T=4 |
|---|---:|---:|---:|---:|
| wall (profile build) | 95.9* | 72.4 | 107.4 | 91.9 |
| compute bodies | 66.4 | 48.9 | 82.7 | 68.0 |
| worker pickup | 9.2 | 9.1 | 9.7 | 9.4 |
| boundary gaps | 13.1 | 12.9 | 13.2 | 13.0 |
| MLP / GDN / FA body per layer (µs) | 614 / 440 / 372 | 406 / 376 / 304 | 731 / 595 / 459 | 545 / 547 / 425 |

\* dev T=1 ran at loadavg 136 (critical-path accounting 92%); T=4 dev ran at 41.

Per-op job means at T=1 (v5c): gate_up 184 µs (68 jobs), down 155 µs (107), gdn_input 128 µs (65),
qkv 124 µs (56), out_proj / fa_out 60 µs (107), everything else ≤ 16.5 µs. Per layer the stage
bodies sum well below the SOP body: MLP 16 + 184 + 155 = 355 of 406 µs; GDN ≈ 244 of 376 µs —
≈ 20–25 µs per intra-SOP stage handoff (≈ 10 ms per request). Remaining T=1 budget (production
≈ 67 ms): SOP boundaries ≈ 22 ms (≈ 30%), gate_up 11.8, down 9.9, intra-SOP handoffs ≈ 10,
gdn_input 6.2, out_proj 3.8. Next line: the SOP boundary (line 3).

### Per-SM streaming ceiling vs CTA size (probes v8/v9, `/data/ljy/sb/probe{7,8}/`) — VERIFIED

Plain 16-B register loads (`LDG.128`) of a [17408 × C] BF16 slab, per-CTA GB/s (1 CTA; 107 CTAs within 10%):

| C | 256 thr × 4 in flight | 256 × 8 | 256 × 16 | 256 × 32 | 512 × 4 | 1024 × 4 |
|---:|---:|---:|---:|---:|---:|---:|
| 48 | 17.0 | 20.5 | 22.2 | 23.4 | 35.7 | **50.1** (107 CTAs: 3.49 TB/s) |
| 128 | 18.1 | 21.8 | 23.7 | 24.8 | 38.9 | 55.9 |

- The per-SM stream scales with the number of issuing WARPS, far more than with loads in flight
  per thread: 256 threads saturate at ~24 GB/s whatever the unroll; 1024 threads reach ~50–56 GB/s.
- TAPID's worker CTA is 256 threads (8 warps), so every body is capped at ≈ 24 GB/s per SM ≈ 2.9 TB/s
  over 120 workers — the staged v5c down stage (10.8 GB/s per CTA, 1.15 TB/s) and the thin gate_up
  (26 GB/s per CTA on 68 CTAs, 1.75 TB/s) are within ~2× of that cap, not 3.5×.
- **Candidate (NOT implemented, needs owner decision):** a larger worker CTA (512 threads) would lift
  the ceiling toward ~40 GB/s/SM. It is a core-constant change (`N_THREADS_PER_WORKER`) that every
  body's 16×16 thread layout, `__syncthreads` placement and register budget depends on.

### H5 — staged path for rows ≤ 16 (branch `claude/sb-thin-staged16`, stacked on PR #196)

T=16 profile (v5c, `/data/ljy/sb/prof/prof-sb-h2v5-T16.json`): down 80 jobs × 696 µs, gate_up 68 × 702 µs,
gdn_input 260 jobs (3 waves × 247 µs); MLP body 1529 µs. T=64: down runs at ≈ 5.3 TFLOPS (≈ 10% of FP32 SIMT
peak) — a separate SIMT-efficiency question.

H5: 8- and 16-row consumer buckets (slots reserve the bucket's X rows), tiling rows ≤ 16 → one row tile ×
48-column tiles. Prediction: down 16×48 ≈ 200 µs; refuted if > 400 µs.

op_body_bench (120 CTAs, `/data/ljy/sb/h5/obb-{dev,h5}.log`): down 16×48 518 µs (dev thin 16×48 1258;
the production T=16 tile is 4×256 × 80 jobs at 696 µs), 8×48 311 µs; out_proj 16×48 183 µs. **Magnitude
prediction REFUTED** (518 > 400): consumer-bound, one thread runs 16 k-chains.

E2E A/B vs v5c (`/data/ljy/sb/h5/`, interleaved ×2, all outputs bit-identical, rel_rms delta 0.0):

| K=1 ms | T=1 | T=4 | T=16 | T=64 | T=1024 |
|---|---:|---:|---:|---:|---:|
| v5c-2 / v5c-4 | 66.83 / 66.72 | 85.65 / 85.62 | 202.43 / 202.29 | 568.2 / 568.5 | 2926 / 2949 |
| H5-1 / H5-3 | 68.52 / 68.60 | 86.76 / 86.42 | **188.47 / 189.27** | 574.0 / 577.4 | 2910 / 2918 |

K=4 unchanged within noise. **Verdict: T=16 −6.7% VERIFIED, but T=1 +2.7% / T=4 +1% is a
deterioration beyond spread → H5 NOT acceptable as is.** Hypothesis: the extra 8/16-row instantiations
inlined into every staged body change code generation of the rows ≤ 4 path. Next: H5b (4 consumer warps
for ≥ 8-row buckets, queued) and then keeping the ≥ 8-row bucket out of line.

#### H5b / H5c

- **H5b** (`e0c5c05`: ≥ 8-row buckets split each column's rows over 2 thread groups = 4 consumer warps, 4 producer
  warps): op_body_bench down 16×48 384 µs (H5 518), 8×48 289 µs; out_proj 16×48 135 µs. E2E vs v5c
  (`/data/ljy/sb/h5b/`, all bit-identical): T=1 67.21 / 67.17 vs 67.17 / 67.23 ms (flat), **T=16 173.92 / 173.83 vs
  202.56 / 202.27 ms (−14.1%)**, T=64 / T=1024 flat, T=4 85.92 / 86.63 vs 85.45 / 85.68 ms (+0.3 to +1.1%, ranges
  overlap), K=4 T=4 88.0 / 88.3 vs 89.0 / 89.1 tok/s (−0.9%). T=4 borderline → longer A/B, 15 K=1 repeats, 3 arms each (`/data/ljy/sb/h5b_long/`, all bit-identical):
  T=1 67.40 / 66.89 / 67.06 vs 66.92 / 67.11 / 67.17 ms (flat); **T=4 86.75 / 86.04 / 86.00 vs 85.38 / 85.59 / 85.48 ms
  (+0.6%, small but consistent)**; T=16 173.82 / 173.27 / 173.70 vs 202.46 / 202.42 / 202.55 ms (−14.2%); K=4 T=4
  88.25 / 88.15 / 88.11 vs 88.94 / 88.90 / 89.18 tok/s (−0.9%). Full 4-GPU gates on `e0c5c05`: **ALL PASS 20/20**
  (`/data/ljy/sb/gates5/gates.log`). Verdict: VERIFIED −14% at T=16 for +0.6% at T=4 relative to PR #196; versus
  the dev baseline every metric is equal or better (T=4 −14.6%) → meets the acceptance rules → stacked PR.
- **H5c** (`530c0ee`: ≥ 8-row buckets `__noinline__`): **REFUTED** — T=1 69.43 / 69.1 ms (+4%), T=16 183.6 ms,
  T=64 583 ms (+2.6%) (`/data/ljy/sb/h5c/`). Reverted (`2693dd9`). Code generation of the staged bodies is
  sensitive: the same rows ≤ 4 path measured T=1 66.8 / 68.6 / 67.2 / 69.4 ms across v5c / H5 / H5b / H5c.

## Line 3 — SOP boundary

### sb-issmark (hp-laptop) — where the boundary goes (VERIFIED, spot-checked)

Branch `claude/sb-issuer-marks`, doc `docs/results/2026-09-29-sb-issuer-marks.md`, evidence
`/data/ljy/sb-issmark/`. 20 `IssuerMark` trace checkpoints (profile build, +8% over production). I re-derived
one block from the raw JSON (tile-plan loop: 15.78 µs vs the agent's 15.71 µs median over 129 SOPs).

T=1 boundary `LastJobEnd(n) → FirstJobStart(n+1)` = **190 µs** median, 100% accounted:
CleanupTail 31.8 + issuer source-wait 17.5 + **issuer serial 122.4** + pickup 4.2. The issuer's 122 µs is spread
over many thread-0 blocks, none dominant: per-stage prototype stamps ≈ 38 µs per SOP (15.3 for stage 0,
7–8 per further stage: `DecodeStageJob`, operand binding, `WorkerDescFor`, `ResolveWeight` per weight),
tile-plan loop 15.7, `InitDynamicBatch` graph publish 15.2, reserved/slab/fanout bind 12.7, sink claim 12.2,
scoreboard claim 8.9, SOP/tiling lookups 4.8. T=4 identical within 3%.

### H6 (next) — precompute the successor's static plan while the issuer idles

At K=1 the issuer sits in source-poll for the whole predecessor body (≈ 427 µs mean per SOP at T=1) while the
successor's pc (`frontier.step.next_pc`), node kind, layer and row count are already known. Everything that
does not depend on the successor's buffers — SOP/tiling lookup, stage extents + tile choice + runtime shape,
worker descriptors, `ResolveWeight` results — can be computed then and cached in the issuer's shared memory
keyed by (pc, rows, program epoch); the issue path uses the cache on a key hit and the current code on a miss.
Prediction: ≥ 30 µs off each of 129 boundaries (≈ 4 ms per T=1 request); refuted if T=1 improves < 2 ms.

### H6 verdict — REFUTED as specified (small real gain; branch `claude/sb-plan-memo`, not PR'd)

hp-laptop `sb-planmemo` implemented a device-global one-entry-per-pc `IssuePlanMemo` (key pc, rows, cols, program
version, weight desc_epoch; caches SOP/tiling resolution, stage extents/tiles/shapes, DenseWeight `ResolveWeight`
results). Doc `docs/results/2026-09-29-sb-plan-memo.md`, evidence `/data/ljy/sb-planmemo/`. Correctness VERIFIED:
every output bit-identical; full 4-GPU gates on `7f0d720` ALL PASS 20/20.

- Its A/B (interleaved-T `sb_bench`) showed no gain (T=1 +1.1%). VERIFIED cause (counters, `diag-k1.log`):
  hits 0 / misses 2580 — round-robin T makes a single entry per pc thrash; K=4 hits 46% but off the critical path.
- My warm single-T A/B (`/data/ljy/sb/h6warm/`, T=1 only, 15 repeats, arms ×3 interleaved, hits 2967 / misses 258
  per process, all bit-identical): memo 65.40 / 64.94 / 64.85 ms vs H5b 66.88 / 66.94 / 67.01 ms → **−1.9 ms
  (−2.8%) ≈ 15 µs per SOP**, below the pre-stated 2 ms bar and half the ≥ 30 µs/SOP prediction. The hit path
  copies a ~700 B entry with thread 0 alone and the remaining 100+ µs per boundary (claims, binds, graph
  publish, stamps, CleanupTail) is untouched.
- Not pursued further: a multi-way, warp-parallel memo might reach ~3 ms (≈ 4%) for a core-scheduler change.

### Line 3 recommendation (for the owner, not implemented)

The boundary is ~190 µs of SERIAL single-CTA work that runs strictly after the predecessor's last job, while the
issuer sits idle for the whole predecessor body (≈ 427 µs per SOP at T=1). Shaving individual blocks buys a few
µs each (H6: 15 µs). Hiding the boundary needs the successor to be issued BEFORE the predecessor finishes —
its jobs gated on the predecessor's completion (a cross-SOP dependency, the "SOP = device boundary" /
ahead-of-time graph direction), with CleanupTail's publish becoming the release of already-stamped jobs. Upper
bound at T=1: ≈ 129 × (122 + 17.5) µs ≈ 18 ms of the current 67 ms (≈ 27%). That is an architectural change to
issue/park ownership and needs an owner decision before any code.

### hp-laptop jobs (planned; none dispatched before the H1 verdict)

| job | branch / worktree | what | when |
|---|---|---|---|
| `sb-thinstage` | — | NOT dispatched: the staged-body line needed tight probe/measure iterations and was done directly on `claude/sb-thin-staged` | — |
| `sb-issmark` | `claude/sb-issuer-marks` from `ec79e28`, `~/wt/sb-issmark`, gpu_node `/data/ljy/worktrees/sb-issmark`, evidence `/data/ljy/sb-issmark/` | line 3 measurement: IssuerMark trace checkpoints across one JobIssuer iteration + CleanupTail, T=1/T=4 profile + production, per-checkpoint cost table (no fixes) | done 03:45 (`SB_ISSMARK_END`) |
| `sb-accept` | same branch | the acceptance chain for any candidate: interleaved `sb_bench` dev vs candidate (one `gpu run --gpus 1`), strict G1.0, full 4-GPU `run_gates.sh` | per candidate |

| `sb-planmemo` | `claude/sb-plan-memo` from `ea7f0c1`, `~/wt/sb-planmemo`, gpu_node `/data/ljy/worktrees/sb-planmemo`, evidence `/data/ljy/sb-planmemo/` | H6 implementation: per-pc issue-plan memo (SOP/tiling lookup, stage extents/tiles/shapes, worker descs, resolved weights), A/B vs H5b, gates | done 05:05 (`SB_PLANMEMO_END`) |

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-29 | branch from dev `b8c63f0`; cherry-pick `tp_k1_profile.py` / `tp_k1_decompose.py` / `tp_boundary_phases.py` (scripts only) | `f598cf0` `e15e7d0` `0cf0756` | — |
| 2026-09-29 | `sb_bench.py` acceptance harness | `ede6bdc` | — |
| 2026-09-29 | dev build (prod + profile pyshim + op_body_bench) on gpu_node | — | `/data/ljy/sb/build-base.log` (0 errors) |
| 2026-09-29 | plan + H1 from existing T=1 profile; baseline + H1 sweep queued | `a1072a7` | `/data/ljy/sb/run_base.sh`, `run_base.gpu.log` |
| 2026-09-29 | dev baseline measured (2 processes, all bit-identical) + H1 verdict VERIFIED (P1/P2), P3 refuted | this commit | `/data/ljy/sb/base/dev-{A,B}.{json,log}`, `obb-ctas*.log` |
| 2026-09-29 | H2 v1 staged thin body + tiling + other 4 GEMM bodies | `5689713` `552c2fc` `bf3d0db` (branch `claude/sb-thin-staged`) | v1 refuted as speedup, bit-identical E2E: `/data/ljy/sb/h2/` |
| 2026-09-29 | H2 v2 (8 slots, unrolled consumer) built | `d2501a8` | queued `/data/ljy/sb/run_v2.sh` |
| 2026-09-29 | H2 v2 op_body_bench — refuted; E2E cancelled | `d2501a8` | `/data/ljy/sb/obb/h2v2-*.log` |
| 2026-09-29 | stream_probe: ring rate depth-independent, lock-step consumer halves it | `stream_probe.cu` commit | `/data/ljy/sb/probe/` |
| 2026-09-29 | v3 warp-specialised probe — refuted (consumer chain bound) | stream_probe v3 commit | `/data/ljy/sb/probe2/` |
| 2026-09-29 | probes v4–v7 (consumer floor, TMA, producer warps) | stream_probe commits `…`→v7 | `/data/ljy/sb/probe{3,4,5,6}/` |
| 2026-09-29 | v5 warp-specialised production body (slow generic consumer) | `d7d9080` | `/data/ljy/sb/v5/obb-h2v5.log` |
| 2026-09-29 | v5b row-templated consumer: down 1×48 155 µs (2.3×) | `a98bf48` | `/data/ljy/sb/v5b/obb-h2v5b.log` |
| 2026-09-29 | v5c: staged only ≤ 64 cols (down / out_proj stages); E2E queued | `7fdefa5` | `/data/ljy/sb/v5c/` |
| 2026-09-29 | v5c E2E A/B: T=1 −20.5%, T=4 −14.8%, K4@4 +19%, all bit-identical, rest within noise | `7fdefa5` | `/data/ljy/sb/v5c/` |
| 2026-09-29 | boundary lints OK; G1.0 strict + 4-GPU gates queued | — | `/data/ljy/sb/g10/`, `/data/ljy/sb/gates/` |
| 2026-09-29 | G1.0 strict PASS on v5c (delta 0.0) | `7fdefa5` | `/data/ljy/sb/g10/` |
| 2026-09-29 | profile decomposition v5c vs dev (boundaries now 30% of T=1) | `7fdefa5` | `/data/ljy/sb/prof/` |
| 2026-09-29 | dispatched hp-laptop `sb-issmark` (line 3 issuer checkpoint measurement) | — | `~/oc-tasks/sb-issmark/` |
| 2026-09-29 | full 4-GPU gates ALL PASS 20/20 on v5c | `7fdefa5` | `/data/ljy/sb/gates/gates.log` |
| 2026-09-29 | PR #196 opened (v5c) — not merged, awaiting owner | `ec79e28`+docs | https://github.com/Jianyu010/gpu_daemon/pull/196 |
| 2026-09-29 | probes v8/v9: per-SM stream ceiling scales with warps (256 thr ≈ 24 GB/s, 1024 thr ≈ 50) | stream_probe v8/v9 | `/data/ljy/sb/probe{7,8}/` |
| 2026-09-29 | H5 rows ≤ 16: T=16 −6.7% but T=1 +2.7% (deterioration) | `claude/sb-thin-staged16` first commit | `/data/ljy/sb/h5/` |
| 2026-09-29 | H5b (4 consumer warps for ≥ 8 rows) built + queued | H5b commit | `/data/ljy/sb/h5b/` |
| 2026-09-29 | sb-issmark done: boundary 190 µs = cleanup 32 + wait 17.5 + issuer 122 + pickup 4 (spot-checked) | `b9a1b18` (claude/sb-issuer-marks) | `/data/ljy/sb-issmark/` |
| 2026-09-29 | H5b: T=16 −14.1%, T=1 flat, T=4 borderline; long A/B + gates queued | `e0c5c05` | `/data/ljy/sb/h5b/` |
| 2026-09-29 | H5c refuted (T=1 +4%), reverted | `2693dd9` | `/data/ljy/sb/h5c/` |
| 2026-09-29 | dispatched hp-laptop `sb-planmemo` (H6) | `ea7f0c1` base | `~/oc-tasks/sb-planmemo/` |
| 2026-09-29 | H5b long A/B (T=4 +0.6% vs #196, T=16 −14.2%) + gates 20/20 → stacked PR | `e0c5c05` | `/data/ljy/sb/h5b_long/`, `/data/ljy/sb/gates5/` |
| 2026-09-29 | sb-planmemo done: bit-identical, gates 20/20, no gain in interleaved A/B (thrash) | `45017f8` (claude/sb-plan-memo) | `/data/ljy/sb-planmemo/` |
| 2026-09-29 | H6 warm single-T A/B: −1.9 ms at T=1 (< 2 ms bar) → refuted as specified | `7f0d720` | `/data/ljy/sb/h6warm/` |
