# Worker size for small-batch decode (Qwen3.6-27B, TAPID, one L20X)

Branch `claude/worker-size` (base dev `24f1ffc` = #197 on #196). Session prompt:
`docs/superpowers/prompts/2026-09-29-worker-size-exploration.md`. Scope: T ≤ 16 rows per request,
K = 1–4 in flight; T ≥ 64 must stay correct and may not regress. Goal: max worker utilization.

Prior facts are NOT re-derived here — see `docs/results/2026-09-29-small-batch-single-card.md` (dev) and
`docs/results/2026-09-29-sb-issuer-marks.md` (branch `claude/sb-issuer-marks`). The two that frame this doc:

- Per-SM streaming scales with issuing warps: 256 thr ≈ 17–25 GB/s/SM, 512 thr ≈ 36–39, 1024 thr ≈ 50–56
  (stream_probe v8/v9, `/data/ljy/sb/probe{7,8}/`). TAPID's worker CTA is 256 threads.
- More threads per SM means ≤ 128 regs/thread for the WHOLE megakernel (`omni_entry` is one grid, every body
  is reached by indirect call under `-rdc`). The cap alone (same 256 threads, 1 CTA/SM,
  `--maxrregcount=128`) costs T=1 +11.4%, T=4 +11.2%, T=16 +65%, T=64 +45%, K=4 T=4 −12.6%
  (`/data/ljy/sb/reg128/`). Every "more threads per SM" design has to beat that first.

## Tooling

- `scripts/benchmark/reg_usage.py` — per-function REG / STACK table from `cuobjdump -res-usage` of any
  number of libraries (one column per cap). Under `-rdc` every function that is not inlined keeps its own
  allocation, so this is the table the per-thread cap has to accommodate.
- `ptxas -v` of the full pyshim build (`NVCC="nvcc [--maxrregcount=N] -Xptxas -v"`, separate
  `BUILD_DIR` per cap) for spill stores/loads per function.
- `sb_bench.py` / `op_body_bench` / `stream_probe` as in the small-batch doc.

## W1 — where the decode path needs registers

### Hypothesis

> The decode path (thin `Column1/Column2` and staged `ThinStagedGemm` bodies, rows ≤ 16) fits ≤ 128
> registers without spilling. The cap-128 penalty at T ≤ 16 comes from the 128×128 micro-tile path that is
> inlined into the SAME function as the decode path (so the whole function is allocated for the micro
> path's 8×8 accumulators + fragments), and/or from `PersistentCore` (205 regs at cap 255).

### Plan

1. **Step 0 — measure, no code change.** Per-function REG and ptxas spill bytes at caps 255/128/64 for dev
   `24f1ffc` (`/data/ljy/ws/build0-c{255,128,64}.log`). Which functions spill at 128, and how much.
2. **Step 1 — split, no behaviour change.** In every GEMM body on the Qwen path (gate_up, down_accum,
   qkv_proj, gdn_input_proj, gdn/fa out_proj accum) move the 128×128 micro-tile path into its own
   `__noinline__` callee; the thin + staged dispatch stays in the registered body. Re-run the Step-0 table:
   **P1** the registered (decode) bodies report ≤ 128 regs and 0 spill bytes at cap 255 (they no longer carry
   the micro path); the micro callees hold all the spills at cap 128.
3. **Step 2 — E2E at cap 128.** One `gpu run`, arms interleaved, fresh process each: dev cap255, split
   cap255, split cap128 (and dev cap128 = the existing penalty reference). Bit-identity on every output.
   - **P2** split@255 ≈ dev@255 at T=1/T=4 within spread (the split alone must not cost — staged codegen is
     sensitive; H5c `__noinline__` cost +4%).
   - **P3** split@128 ≈ split@255 at T=1/T=4 (≤ 2%): then the decode path is not register-bound and the
     reg128 T ≤ 4 penalty was an inlining artifact. T=16 / T=64 still pay (they run the micro path / 16-row
     staged buckets) — reported, not optimised.
   - **Refuted** if split@128 is still ≥ 5% slower than split@255 at T=1 — then whatever needs > 128 regs
     on the decode path (PersistentCore, JobIssuer, staged consumer) is named from the Step-0/1 tables and
     W2 has a real per-job tax to beat.
4. W2 (2 × 256-thread CTAs/SM, 240 workers, `__launch_bounds__(256, 2)`) opens only after the W1 verdict.
   Constraint to carry: under one grid the micro path has to fit 128 regs too (T ≥ 64 may not regress), so
   W1 must also report what the micro path costs at 128 on its own (op_body_bench 128×128 shapes).

### Step 0 — per-function registers of dev `24f1ffc` (MEASURED, `/data/ljy/ws/step0-regs.md`)

`reg_usage.py` over the three pyshim builds (`/data/ljy/worktrees/ws-base/build-c{255,128,64}`), REG from
`cuobjdump -res-usage`, spill = ptxas "bytes spill stores" (max over the TUs that define the name). Functions
≥ 60 regs at cap 255 on the Qwen path:

| function | cap 255 REG / spill B | cap 128 | cap 64 |
|---|---:|---:|---:|
| `GateUpSwiGLUBody` (gate_up; thin/staged/micro all inlined) | 255 / 708 | 128 / **22 544** | 64 / 36 884 |
| `RunGateUpForActivations<float,float>` | 255 / 1 080 | 128 / **20 508** | 64 / 46 212 |
| `QkvProjBody` / `GdnInputProjBody` | 254 / 272 · 268 | 128 / 1 000 · 1 052 | 64 / ~15 000 |
| `GemmTile` (qkv / gdn_input, thin+staged, micro inlined) | 254 / 268 | 128 / 904 | 64 / 14 888 |
| `DownAccumMicroBody` / `GdnOutProjAccumMicroBody` / `FaOutProjAccumMicroBody` | 254 / 232–252 | 128 / 664–760 | 64 / ~14 800 |
| `DownAccumBody` / `GdnOutProjAccumBody` / `FaOutProjAccumBody` (wrappers) | 254 / 236–276 | 128 / 372–448 | 64 / ~8 500 |
| `FullAttnPrefillBody` | 207 / 332 | 128 / 338 | 64 / 502 |
| `PersistentCore` (worker loop) | 205 / 72 | 126 / 220 | 64 / 348 |
| `JobIssuer` | 108 / 180 | 100 / 144 | 64 / 128 |
| `GdnScanBody` | 118 / 0 | 126 / 20 | 64 / 144 |
| norms, conv, scan_prep, CleanupTail, coord daemons | 62–101 / 0–172 | ≤ 126 / ≤ 204 | ≤ 64 / ≤ 168 |

Readings (facts, not verdicts):

- Every non-inlined function under the ABI already carries ~200–300 B of spill stores at cap 255 (callee-saved
  register saves), so a few hundred bytes is the floor, not a symptom.
- At cap 128 only the gate_up functions spill heavily (~20 KB, 20–30× the rest). Every other GEMM body goes from
  ~250 B to ~0.4–1 KB. At cap 64 every GEMM body spills 8–15 KB.
- The table cannot say WHICH path inside a body spills: thin, staged and micro paths are one function each.
  Suspect for gate_up regardless of the micro path: thin `Column2<1, U=64>` keeps 2 × 64 weight loads in flight
  = 128 registers of loads alone, so the thin gate_up path may itself need > 128 registers (Step 1 decides).
- Several small functions GROW under the cap (GdnGateNorm 91 → 126, CleanupTail 75 → 99, CoordRequester
  62 → 86): `--maxrregcount` also changes the heuristics below the cap. Harmless for residency, but it means the
  cap-128 build is not "dev with fewer registers" for those functions either.

### Step 1 — split micro path out of line (`3eb0271`), per-function table (MEASURED, `/data/ljy/ws/step1-regs.md`)

Commit `3eb0271`: the 128×128 micro-tile path of down_accum, gdn/fa out_proj accum (new `*MicroTile`),
qkv / gdn_input (`GemmMicroTile`) and gate_up (`GateUpSwiGLUMicroTileStridedT`) is `__noinline__`; the
thin + staged dispatch stays in the registered body. Builds `/data/ljy/worktrees/ws-split/build-c{255,128,64}`.

| function | cap 255 REG / spill B | cap 128 | cap 64 |
|---|---:|---:|---:|
| `GateUpSwiGLUBody` (now thin + staged only) | 254 / 220 | 128 / **936** (was 22 544) | 64 / 10 212 |
| `GateUpSwiGLUMicroTileStridedT<…>` (8 dtype instantiations) | 254–255 / 464–544 | 128 / **4 868–5 824** each | 64 / ~9 200 |
| `QkvProjBody` / `GdnInputProjBody` (thin + staged) | 254 / 172 · 164 | 128 / 644 · 556 | 64 / 3 728 · 2 916 |
| `DownAccumBody` / `GdnOutProjAccumBody` / `FaOutProjAccumBody` (thin + staged) | 254 / 96–108 | 128 / 526–598 | 64 / ~2 900 |
| `*MicroTile` / `GemmMicroTile` | 254 / 176–204 | 128 / 600–784 | 64 / ~12 900 |
| `PersistentCore`, `JobIssuer`, `FullAttnPrefillBody` | unchanged from Step 0 | | |

**P1 (decode bodies ≤ 128 regs at cap 255) — REFUTED as stated:** without the micro path the thin/staged bodies
still take 254 registers when allowed (the thin `U=64` unroll and the staged consumer use what they are given).
But at cap 128 they spill only 0.5–0.9 KB each — the ~20 KB gate_up spill of Step 0 was the micro path
(~5 KB per dtype instantiation, all inlined into one function). Whether 0.5–0.9 KB of spill costs time on the
decode path is what Step 2 measures (E2E + op_body_bench at the production thin/staged shapes and 128×128).

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-29 | branch `claude/worker-size` from dev `24f1ffc`; `reg_usage.py` | `reg_usage.py` commit | — |
| 2026-09-29 | W1 plan; Step-0 builds (caps 255/128/64, ptxas -v) running on gpu_node | this commit | `/data/ljy/ws/build0-*.log` |
| 2026-09-29 | W1 Step 0: per-function regs/spills at caps 255/128/64 (only gate_up spills heavily at 128: ~20 KB) | this commit | `/data/ljy/ws/step0-regs.md`, `build0-c*.log` |
| 2026-09-29 | W1 Step 1: micro path `__noinline__` (`3eb0271`); per-function table: P1 refuted as stated, gate_up spill 22.5 KB → 0.9 KB at cap 128; Step 2 A/B running (GPU 2) | `3eb0271` + this commit | `/data/ljy/ws/step1-regs.md`, `/data/ljy/ws/run_w1.sh` |
