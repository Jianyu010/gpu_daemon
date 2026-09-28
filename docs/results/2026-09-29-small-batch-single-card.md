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

_PENDING — queued on gpu_node 2026-09-29 01:05 (queue position 4 behind three 4-GPU jobs)._

| K=1 latency (ms) | T=1 | T=4 | T=16 | T=64 | T=1024 |
|---|---:|---:|---:|---:|---:|
| dev-A median (spread) | | | | | |
| dev-B median (spread) | | | | | |
| 2026-09-28 reference (tp_k1_profile, 7 reps) | 83.5 | 100.2 | 202.2 | 572.0 | — |

| K=4 throughput (tok/s) | T=4 | T=32 | T=64 | T=1024 |
|---|---:|---:|---:|---:|
| dev-A median (spread) | | | | |
| dev-B median (spread) | | | | |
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

If H1 holds, H2 (next, not before the H1 verdict) is a k-order-preserving thin body that stages
W tiles into shared memory with `cp.async` (bytes in flight bounded by smem, not registers),
measured first in op_body_bench for per-CTA GB/s and bit-identity against the current body,
then a tiling that splits columns to ~120 jobs per stage.

### hp-laptop jobs (planned; none dispatched before the H1 verdict)

| job | branch / worktree | what | when |
|---|---|---|---|
| `sb-thinstage` | `claude/sb-thin-staged` from `claude/small-batch-1c`, `~/wt/sb-thinstage` | op_body_bench-only prototype of a smem-staged thin GEMM body (cp.async W tiles, per-column k-order unchanged); per-CTA GB/s vs cols/stage depth; bit-identity vs current body on random data; CPU build + `gpu run --gpus 1` | after H1 verified |
| `sb-accept` | same branch | the acceptance chain for any candidate: interleaved `sb_bench` dev vs candidate (one `gpu run --gpus 1`), strict G1.0, full 4-GPU `run_gates.sh` | per candidate |

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-29 | branch from dev `b8c63f0`; cherry-pick `tp_k1_profile.py` / `tp_k1_decompose.py` / `tp_boundary_phases.py` (scripts only) | `f598cf0` `e15e7d0` `0cf0756` | — |
| 2026-09-29 | `sb_bench.py` acceptance harness | `ede6bdc` | — |
| 2026-09-29 | dev build (prod + profile pyshim + op_body_bench) on gpu_node | — | `/data/ljy/sb/build-base.log` (0 errors) |
| 2026-09-29 | plan + H1 from existing T=1 profile; baseline + H1 sweep queued | this commit | `/data/ljy/sb/run_base.sh`, `run_base.gpu.log` |
