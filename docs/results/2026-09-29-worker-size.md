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

### Step 2 — E2E + op-level at caps 255 / 128 (MEASURED, `/data/ljy/ws/w1/`)

`/data/ljy/ws/run_w1.sh`, one `gpu run` (GPU 2, 2026-09-29 23:57 → 09-30 00:24, loadavg 14–21). op_body_bench
of both split builds, then 12 sb_bench processes interleaved dev255 → split255 → split128 → dev128 × 3 (K=1
T=1/4/16/64 × 5 repeats, K=4 T=4 × 5). **Every output of all 12 processes bit-identical to the dev reference;
rel_rms relative delta 0.0.** (The JSON `commit` field reads `3eb0271` for every arm because all ran from the
split checkout; the `lib` field is the arm's own build.) Table = median of the 3 per-process medians
[per-process medians], `scripts/benchmark/sb_summary.py`, `/data/ljy/ws/w1/summary.md`:

| arm | K=1 T=1 ms | T=4 | T=16 | T=64 | K=4 T=4 tok/s |
|---|---:|---:|---:|---:|---:|
| dev255 | 66.85 [66.66 / 66.92 / 66.85] | 86.31 | 173.69 | 569.06 | 88.03 |
| split255 | 67.66 (+1.2%) | 90.42 (**+4.8%**) | 265.32 (**+52.8%**) | 690.44 (**+21.3%**) | 83.70 (−4.9%) |
| split128 | 70.34 (+5.2%) | 95.05 (+10.1%) | 287.52 (+65.5%) | 866.13 (+52.2%) | 78.78 (−10.5%) |
| dev128 | 74.40 (+11.3%) | 96.65 (+12.0%) | 286.51 (+65.0%) | 825.99 (+45.1%) | 77.23 (−12.3%) |

Per-process spreads ≤ 1.3% (one split255 process 9% at T=1 from a single slow repeat; its median is in line).
dev128 reproduces `/data/ljy/sb/reg128/` within 0.2%.

op_body_bench, 120 CTAs, µs/job, production decode shapes (`/data/ljy/ws/w1/obb-split{255,128}.log`):

| op / shape | split255 | split128 | cap cost |
|---|---:|---:|---:|
| gate_up 1×256 (T=1 tile, thin) | 197.8 | 221.2 | +11.8% |
| gate_up 4×256 (T=4, thin) | 333.6 | 368.7 | +10.5% |
| down_accum 1×48 (T=1, staged) | 150.6 | 158.5 | +5.2% |
| down_accum 4×48 (T=4, staged) | 183.6 | 200.3 | +9.1% |
| out_proj_accum 1×48 / 4×48 (staged) | 56.9 / 69.4 | 61.9 / 76.6 | +8.8% / +10.4% |
| gdn_input_proj 1×256 / 4×256 (thin) | 138.9 / 295.3 | 146.4 / 294.9 | +5.4% / −0.1% |
| qkv_proj 1×256 / 4×256 (thin) | 142.0 / 245.6 | 151.9 / 305.3 | +7.0% / +24.3% |
| gate_up 128×128 (micro) | 1 315 | **9 100** | **×6.9** |
| down_accum / qkv 128×128 (micro) | 2 521 / 716 | 2 700 / 871 | +7% / +22% |

Readings:

- **P2 REFUTED.** Moving the micro path out of line is not neutral at cap 255: T=4 +4.8%, T=16 +52.8%,
  T=64 +21.3%, K=4 −4.9%, beyond every spread. The same staged/thin codegen sensitivity as H5c. gate_up 16×256
  runs 2 014 µs/job in split255 against ≈ 702 µs measured for the T=16 gate_up job on v5c (profile,
  small-batch doc) — the thin 16-row path looks like the casualty; the dev op_body_bench arm (step 2b, queued)
  confirms or refutes that attribution before it goes in a verdict.
- **P3 REFUTED.** split128 vs split255: T=1 +4.0%, T=4 +5.1% (> 2%). With the micro path out of line the cap-128
  penalty at T=1 drops from +11.3% (dev128) to +5.2% (split128 vs dev255), but does not vanish: at op level
  every decode-path job pays +5–12% at cap 128 (qkv 4×256 +24%). The decode bodies themselves use > 128
  registers productively (Step 1: 254 regs at cap 255 with 0.5–0.9 KB spill at 128).
- The gate_up micro path at cap 128 is **6.9× slower** per 128×128 job (8 × 5 KB spills; two 8×8 accumulator
  sets = 128 registers of accumulators alone). Any one-grid design at ≤ 128 regs/thread must rewrite it (and
  re-check down/qkv micro, +7–22%) or T ≥ 64 regresses by ~45–52%.

### Step 2b — op_body_bench dev vs split at caps 255 / 128 (MEASURED, `/data/ljy/ws/w1b/`)

`/data/ljy/ws/run_w1b.sh`, one `gpu run` (GPU 7, 2026-09-30 00:37–01:06, loadavg 11–21), arms interleaved
dev255 → split255 → dev128 → split128 × 2, 120 CTAs, 3 rounds each; µs/job, median of the two processes
[each process] (`/data/ljy/ws/w1b/summary.md`). Decode rows only; full table incl. 64×128 in the file.

| op / shape | path | dev255 | split255 | dev128 | split128 |
|---|---|---:|---:|---:|---:|
| gate_up 1×256 | thin (T=1 tile) | 192.3 | 197.9 (+3%) | 294.6 (**+53%**) | 221.6 (+15%) |
| gate_up 4×256 | thin (T=4) | 290.6 | 333.5 (+15%) | 428.6 (**+47%**) | 368.7 (+27%) |
| gate_up 16×256 | thin (T=16) | 710.0 | 2016 (**+184%**) | 2244 (**+216%**) | 2197 (+209%) |
| down_accum 1×256 / 16×256 | thin | 352.5 / 3500 | 403 / 5963 | 456 (+29%) / 6775 (+94%) | 432 / 6862 |
| out_proj_accum 1×256 / 4×256 | thin | 128.9 / 258.7 | 152 / 350 | 161 (+25%) / 343 (+33%) | 165 / 344 |
| gdn_input_proj 1×256 / 4×256 | thin (T=1/T=4 tile) | 133.9 / 261.0 | 139 / 295 | 149 (+11%) / 269 (+3%) | 146 / 295 |
| qkv_proj 1×256 / 4×256 | thin (T=1/T=4 tile) | 128.8 / 256.4 | 142 / 246 | 146 (+13%) / 266 (+4%) | 152 / 305 |
| down_accum 1×48 / 4×48 / 16×48 | staged (T=1/4/16 tile) | 153.3 / 193.0 / 384.4 | 151 / 184 / 375 | 156 (+2%) / 193 (0%) / 375 (−2%) | 158 / 200 / 386 |
| out_proj_accum 1×48 / 4×48 / 16×48 | staged | 56.7 / 72.0 / 134.7 | 57 / 70 / 135 | 61 (+7%) / 75 (+4%) / 141 (+4%) | 62 / 77 / 140 |
| gate_up / qkv / gdn_input 1×48 | staged (not the prod. tile) | 111.2 / 52.3 / 55.8 | 102 / 49 / 48 | 110 / 55 / 57 (−1…+6%) | 105 / 51 / 52 |
| gate_up 128×128 | micro | 1346 | 1317 | 9139 (**×6.8**) | 9047 |
| down / out_proj / qkv / gdn_input 128×128 | micro | 2421 / 846 / 699 / 701 | +2…+5% | +7% / +12% / +23% / +23% | +12…+25% |

### W1 verdict — REFUTED (the decode path does NOT fit 128 registers for free); split not landed

- **What needs > 128 registers on the decode path is the THIN register-chain body**, not the staged body. At
  cap 128 (dev128) the thin jobs cost +11–53% at 1 row, +3–47% at 4 rows and +24–216% at 16 rows; the staged
  jobs (cp.async into smem, one accumulator per consumer thread) cost −2…+7% at every row count. That matches
  the design: the thin body buys bytes in flight with registers (U = 64 loads per thread; `Column2` holds
  2 × U weights), the staged body buys them with shared memory.
- The micro-tile path at 128 registers: gate_up ×6.8 (two 8×8 accumulator sets = 128 registers before any
  fragment), qkv / gdn_input +23%, down / out_proj +7–12%. This is the T ≥ 64 regression (+45%).
- **The split is not a neutral measurement device** (P2 refuted, and now attributed): with the micro path out
  of line the THIN path of the same function gets slower at cap 255 (gate_up 16×256 710 → 2016 µs, down 16×256
  3500 → 5963, out_proj 4×256 +35%) while the staged path gets slightly faster (−2…−13%). Same codegen
  sensitivity as H5c. It cannot land as a refactor; reverted on this branch (`git revert 3eb0271`).
- E2E, same reservation: dev128 = +11.3% / +12.0% / +65% / +45% at T = 1 / 4 / 16 / 64 vs dev255, K=4 T=4
  −12.3% (reproduces `/data/ljy/sb/reg128/`). split128 halves the T=1 penalty (+5.2%) only because the split
  moves work between paths, not because the decode path fits.

What this means for W2 (2 × 256-thread CTAs per SM ⇒ ≤ 128 registers for the whole megakernel):
the price is ≈ +11% at T ≤ 4 as the bodies stand (every T ≤ 4 stage except down/out_proj runs a thin
256-column job), +65% at T=16 and +45% at T=64. That price can only be cut by redesigning bodies for
128 registers — thin → staged (register-light) for the wide stages, and a gate_up micro path with fewer
accumulators per thread — each of which is its own measured change. W2 is therefore measured first as the
**worker-count effect at equal register cap**: 240 workers × 2 CTAs/SM vs dev128 (120 workers, 1 CTA/SM,
same 128-register code), with dev255 as the production reference. If 240 workers do not beat dev128 by
clearly more than the +11% cap penalty at T ≤ 4, the whole line stops there.

## W2 — 2 × 256-thread worker CTAs per SM (240 workers)

### Hypothesis

> With `__launch_bounds__(256, 2)` (≤ 128 regs/thread) and 240 workers, two worker CTAs share each SM, so
> per-SM streaming rises from ≈ 24 GB/s (8 warps) toward ≈ 36–39 GB/s (16 warps, stream_probe v8/v9), and
> stages with ≥ 240 jobs (staged down / out_proj: 5120 / 240 → 24-column tiles, 214 jobs) finish faster.

### Build (commit `209c2d2`, measurement-only macros, shipped defaults unchanged)

- `TAPID_WORKERS_PER_DEVICE` (default 120) → `kWorkersPerDevice`, `kListGroupCap`, `n_workers` of every tiling.
- `TAPID_OMNI_MIN_BLOCKS_PER_SM` (default 1) → `__launch_bounds__` of `omni_entry` and op_body_bench's kernel.
- Residency: `omni_entry` = 29 184 B static + 57 344 B dynamic smem per CTA → 2 CTAs = 173 KB ≤ 227 KB;
  the occupancy query in `DeviceAgent::LaunchKernels` must report 2 blocks/SM (264 ≥ 246 + 2 headroom), else it
  fails fast. Daemon CTAs 0–5 will share SMs with worker CTAs (not so today).

### Arms (one reservation, interleaved, fresh process each)

| arm | build | workers | CTAs/SM | reg cap |
|---|---|---:|---:|---|
| dev255 | ws-base `build-c255` | 120 | 1 | 255 (production) |
| dev128 | ws-base `build-c128` (`--maxrregcount=128`) | 120 | 1 | 128 |
| lb2w120 | `-DTAPID_OMNI_MIN_BLOCKS_PER_SM=2` | 120 | 1 in practice (126 CTAs ≤ 132 SMs) | 128 via launch bounds |
| lb2w240 | + `-DTAPID_WORKERS_PER_DEVICE=240` | 240 | 2 | 128 via launch bounds |

Build fact (VERIFIED, `/data/ljy/ws/build2-lb2w120.log`, first attempt): `__launch_bounds__(256, 2)` on
`omni_entry` alone does NOT cap the bodies — under `-rdc` each TU is register-allocated independently and nvlink
refuses the link ("entry function 'omni_entry' with max regcount of 128 calls function 'PersistentCore' with
regcount of 205", same for `RunGateUpForActivations` at 255). Any 2-CTA/SM build therefore needs
`--maxrregcount=128` on every TU; the lb2 builds are `nvcc --maxrregcount=128 -DTAPID_OMNI_MIN_BLOCKS_PER_SM=2
[...]`, i.e. dev128 code + the launch bound (omni_entry REG 128, SHARED 29 184).
lb2w120 vs dev128 checks the launch bound adds nothing by itself;
**lb2w240 vs lb2w120 is the worker-count effect at equal code**; lb2w240 vs dev255 is the net answer.

### Predictions (stated before measuring)

- **P1 residency:** lb2w240 launches (2 blocks/SM), no hang, every output bit-identical (tiling changes the
  job rectangles, not the per-output k order).
- **P2 op-level:** op_body_bench staged down / out_proj at the lb2w240 shape (1×24 / 4×24, 214 jobs, 240 CTAs)
  vs the lb2w120 shape (1×48 / 4×48, 107 jobs, 120 CTAs): stage wall ≥ 1.3× faster. Thin 1×256 / 4×256 jobs
  at 240 CTAs: per-job time unchanged or worse (68 jobs; two may share an SM).
- **P3 E2E:** lb2w240 vs lb2w120 faster at T = 1 / 4 by the down / out_proj stage gain only (≈ 3–5 ms at T=1),
  i.e. ≤ −7%; the thin stages (gate_up / qkv / gdn_input, < 120 jobs) do not gain. Therefore lb2w240 vs dev255
  is predicted **not** faster at T ≤ 4 (the ≈ +11% cap penalty is larger than the gain). **Refuted** (in the
  good direction) if lb2w240 beats dev255 at T=1 or T=4 beyond spread.
- T=16 / T=64 will be far slower than dev255 (cap penalty +65% / +45%); recorded, not optimised.

### W2 measurements

**First run** (`/data/ljy/ws/run_w2.sh`, GPU 7, 01:17–01:47, `/data/ljy/ws/w2/`): op_body_bench of the lb2 build at
120 vs 240 CTAs (×2), then sb_bench. The lb2w240 arm FAILED to start every time: `set_program: program cannot be
templated (graph build status 16)` = `InvalidTileChoice`. Cause (VERIFIED by reading `ResolveStageShape` +
`PointwiseRows`): `kListGroupCap` follows the worker count, so at 240 the pointwise tiling at the template's
maximum rows asks for 239 row groups × 68 column tiles = 16 252 jobs > `kMaxJobsPerStage` 10 880. Raising the job
cap would also grow `InitScoreboard`'s per-SOP clear (sized by the cap), so the fix is `TAPID_LIST_GROUP_CAP=120`
(`49b1bc2`): the row-group granularity stays at the shipped value and only the worker count changes.

**Second run** (`/data/ljy/ws/run_w2b.sh`, GPU 6, 01:45–02:03, loadavg 10–31, `/data/ljy/ws/w2b/`): 12 sb_bench
processes interleaved lb2w240 → dev255 → lb2w120 → dev128 × 3 (lb2w240 = `build-lb2w240g`: `--maxrregcount=128
-DTAPID_OMNI_MIN_BLOCKS_PER_SM=2 -DTAPID_WORKERS_PER_DEVICE=240 -DTAPID_LIST_GROUP_CAP=120`), then one lb2w240
process at K=1 T=1024 and K=4 T=32/64/1024. **Every output of every process bit-identical, rel_rms delta 0.0.**
Per-process spreads ≤ 2.4% (one dev128 process 7% at one T).

| arm | K=1 T=1 ms | T=4 | T=16 | T=64 | K=4 T=4 tok/s |
|---|---:|---:|---:|---:|---:|
| dev255 (production) | 67.18 [66.72 / 67.18 / 67.23] | 86.39 | 173.95 | 568.07 | 88.08 |
| dev128 | 74.25 (+10.5%) | 96.69 (+11.9%) | 286.41 (+64.6%) | 826.30 (+45.5%) | 77.09 (−12.5%) |
| lb2w120 | 74.27 (+10.6%) | 96.41 (+11.6%) | 286.48 (+64.7%) | 826.05 (+45.4%) | 77.34 (−12.2%) |
| **lb2w240** | **82.36 (+22.6%)** [82.36 / 82.24 / 82.44] | 97.25 (+12.6%) | **179.07 (+2.9%)** | **579.53 (+2.0%)** | 82.57 (−6.3%) |
| lb2w240 vs lb2w120 | **+10.9%** | +0.9% | **−37.5%** | **−29.8%** | +6.8% |

lb2w240 large-T (one process, `/data/ljy/ws/w2b/big/`): K=1 T=1024 8 264 ms (dev ≈ 2 935 ms, small-batch doc
baseline → +182%), K=4 T=32/64/1024 = 148.4 / 174.6 / 155.3 tok/s (dev ≈ 147.8 / 137.5 / 409). Bit-identical.

op_body_bench, lb2 build, stage wall µs (all jobs of one stage; `/data/ljy/ws/w2/obb-c{120,240}-{1,2}.log`) —
the production staged tile at each worker count:

| stage | 120 CTAs, 48-col tiles (107 jobs) | 240 CTAs, 24-col tiles (214 jobs) |
|---|---:|---:|
| down_accum T=1 / T=4 | 157 / 194 | 152 (−3%) / 198 (+2%) |
| out_proj_accum T=1 / T=4 | 61 / 75 | 58 (−5%) / 78 (+4%) |
| fa_out_proj_accum T=1 / T=4 | 60 / 75 | 57 / 77 |
| gate_up / qkv thin 1×256 (68 / 56 jobs) | 297 / 147 | 297 / 147 (unchanged) |

### W2 verdict — REFUTED for small batches

- **P1 VERIFIED** (after the group-cap fix): 246 CTAs resident at 2 per SM, no hang, every output bit-identical
  at T = 1 … 1024 and K=4.
- **P2 REFUTED:** two 256-thread CTAs per SM do not stream the staged stages faster: two 24-column jobs per SM
  take as long as one 48-column job (down −3% / +2%, out_proj −5% / +4%), far from the ≥ 1.3× predicted from
  stream_probe's 16-warp rate. The staged body's per-job cost does not halve with half the columns (1×24
  113 µs vs 1×48 156 µs at 240 CTAs), and its 64 consumer threads run only 24 active columns.
- **P3 REFUTED (worse than predicted):** lb2w240 is **+10.9% slower than lb2w120 at T=1** and +0.9% at T=4;
  +22.6% / +12.6% against production. No mechanism is claimed for the T=1 loss (candidates: daemon CTAs
  0–5 now share SMs with worker CTAs; the staged 24-column tiling; per-SOP work that scales with the worker
  count) — measuring it would be a new hypothesis.
- **Unexpected, not in scope, mechanism NOT verified:** at T=16 / T=64 lb2w240 is 37.5% / 29.8% faster than
  lb2w120 and within 3% of production despite the 128-register cap. Likely reading (hypothesis): the
  cost-driven GEMM tiling, fed n_workers = 240 but the cap-255 cost table, picks smaller row tiles that fit one
  240-job wave and so avoids the tiles that collapse at 128 registers (16-row thin +216%, gate_up micro ×6.8).
  T=1024 still regresses +182%.
- **Pre-stated stop rule applies:** 240 workers do not beat dev128 at T ≤ 4 (T=1 is worse), so the gain needed
  to pay the +11% cap penalty does not exist for small batches. **W3 (512-thread worker CTA) is not opened:** its
  premise was "only if W2 shows the gain", and W1 already shows its cost floor (≤ 128 registers for the whole
  megakernel ⇒ the thin bodies and the gate_up micro path would need a redesign before any comparison).

Nothing from W2 ships: the measurement macros (`TAPID_WORKERS_PER_DEVICE`, `TAPID_OMNI_MIN_BLOCKS_PER_SM`,
`TAPID_LIST_GROUP_CAP`) default to the shipped values and are only a harness.

### Correction to the W2 P2 verdict (2026-09-30, after ws-t1prof)

P2 ("staged stages not faster at 2 CTAs/SM") was judged on op_body_bench **stage wall**, which does not match the
same run's **per-job** times: down 1×24 at 240 CTAs = 112.6 µs/job (one wave, 214 jobs ≤ 240) but a stage wall of
152 µs, vs 1×48 at 120 CTAs = 156 µs/job and 157 µs wall. In the E2E profile (ws-t1prof) the staged down job mean
went 157.3 → 118.0 µs and out_proj 62.2 → 50.9 µs at 240 workers — i.e. **per-SM staged throughput rose
≈ 1.33–1.38×**, and the T=1 loss sits in handoff / pickup (+8.2 ms), not in the bodies (−1.7 ms).
P2 is therefore **INCONCLUSIVE**, not refuted: the 40 µs gap between per-job time and stage wall at 240 CTAs is
unexplained (candidates: second CTA per SM starting late, placement, harness startup skew) and is the first
controlled step of line T below.

## Owner direction (2026-09-30): probe the threads / registers / data-movement expectation; SOP merging

Owner expectation to test, stated as hypotheses, one controlled change per step (jobs below):
- E1: more threads per worker ⇒ near-linear faster data movement (HBM→SMEM, HBM→registers, SMEM→registers).
- E2: fewer registers per thread ⇒ more SMEM↔register round trips, which are cheap relative to HBM.
- E3: daemons (JobIssuer / CleanupTail) may speed up (more parallel lanes) or slow down (fewer registers).
- E4: more workers per SM is the same trade as more threads per worker.
Line S (owner preference over cross-SOP early issue, keeps the SOP / Pipeline boundary): compare two SOPs
(GDN then MLP) against one merged GDN+MLP SOP.

Jobs dispatched for this direction (round 2, hp-laptop, same conventions as the round-1 index below):

| job | question | branch | results doc | evidence | prompt | end marker |
|---|---|---|---|---|---|---|
| `ws-move` | standalone probes, one variable per step: HBM→reg vs threads × loads in flight, latency (Little's law), 1×N vs k×(N/k) CTAs per SM, register cap incl. spilling, cp.async vs TMA bulk, SMEM→reg | `claude/ws-move` | `docs/results/2026-09-30-ws-move.md` | `/data/ljy/ws-move/` | `docs/superpowers/prompts/2026-09-30-hplaptop-ws-move.txt` | `WS_MOVE_END` |
| `ws-thrcta` | op/daemon level: per-job vs stage-wall gap at 240 CTAs; staged body at 512 threads/CTA (op_body_bench only, bit-identity checked); issuer/CleanupTail checkpoints at cap 128 vs 255; what in the handoff path scales with worker count | `claude/ws-thrcta` | `docs/results/2026-09-30-ws-thrcta.md` | `/data/ljy/ws-thrcta/` | `docs/superpowers/prompts/2026-09-30-hplaptop-ws-thrcta.txt` | `WS_THRCTA_END` |
| `ws-sopmerge` | two SOPs (GDN then MLP, FA then MLP) vs merged GDN+MLP / FA+MLP SOPs behind a default-off flag; bit-identity, G1.0, E2E A/B, per-layer profile | `claude/ws-sopmerge` | `docs/results/2026-09-30-ws-sopmerge.md` | `/data/ljy/ws-sopmerge/` | `docs/superpowers/prompts/2026-09-30-hplaptop-ws-sopmerge.txt` | `WS_SOPMERGE_END` |

### Round-2 outcomes (2026-10-01; coordinator spot-checked T2 down 1×48 = 153.4/156.2/129.4 µs and the sopmerge JSONs on gpu_node)

- **ws-move** (`claude/ws-move` @ `529d2d6`): per SM, HBM→registers is ~linear in threads for one lone CTA
  (256 thr 10.5 → 1024 thr 41.4 GB/s at 1 load in flight; up to 157 GB/s at 1024 × 16), but with all 132 SMs
  streaming every configuration caps at ≈ 31–32 GB/s/SM (the DRAM fair share, ≈ 4.2–4.4 TB/s). Loaded DRAM
  latency ≈ 570 ns, flat from 256 to 1024 requesters (idle 148 ns); BW ≈ bytes in flight / latency. The thin
  body's weight walk ([K×N], 10 KB row stride) is ≈ 2× slower than a contiguous stream at the same threads
  (256×16: 24.3 vs 45.9 GB/s/SM) — that stride, not HBM, is the ≈ 24 GB/s per-CTA ceiling. 2×256 ≈ 1×512 and
  4×256 ≈ 1×1024 CTAs/SM (E4 verified). cp.async saturates at 4–8 issuing warps (≈ 28 GB/s/SM); 1-D TMA bulk
  (one thread, ≥ 16 KB chunks of a contiguous slab) reaches 33.5 GB/s/SM = 4.4 TB/s. SMEM→registers ≈ 245
  GB/s/SM from 8 warps. The k-ordered staged consumer runs K=17408 in 41.3 µs whatever the warp count.
  Caveats: its isolated `ThinCol2` loop ran FASTER at `--maxrregcount=128` (47.8 vs 23.8 GB/s, forced deeper
  pipelining), the opposite of the real thin bodies in W1 — the probe is not faithful to the body; and its M7
  claim that two CTAs/SM cannot stream a staged stage faster contradicts the measured per-job data
  (ws-thrcta T1, ws-t1prof).
- **ws-thrcta** (`claude/ws-thrcta` @ `c44c3d4`): T1 — the op_body_bench 40 µs gap is co-residency asymmetry: 214 CTAs
  on 132 SMs = 82 SMs with two CTAs + 50 with one; down 1×24 per CTA is 98 µs alone, 110 / 148 µs for the two CTAs
  of a pair. T2 — a 512-thread worker CTA (op_body_bench only, bit-identical) vs 256 threads at cap 128: staged
  down 1×48 156.2 → 129.4 µs (−17%), 16×48 −13%, out_proj/fa_out 1×48 and 16×48 −10…−12%, 4×48 +2%, 1×24 +11%,
  thin 1×96 +14% (+47% vs cap 255). T4 — register cap 128 vs 255 does not slow the daemons: issuer serial −0.2%
  per SOP, CleanupTail +4.2%. T5 — at 240 workers T=1 +8.4 ms = body span +4.3 (intra-SOP handoff: per-job
  frontier-pop / retire atomics shared by all workers) + pickup +1.9 + boundary +2.0; the issuer blocks that scan
  per job/tile grow (reserve/bind +39%, InitDynamicBatch +34%, sink claim +28%).
- **ws-sopmerge** (`claude/ws-sopmerge`, measured `303816a`, verdict written by the coordinator @ `ae3d7f7` after the
  agent hit the API budget): merged mixer+MLP SOP vs two SOPs, same build, flag OFF/ON: K=1 T=1 67.23 → 61.24 ms
  (−8.9%), T=4 −6.8%, T=16 −3.5%, T=64 −4.1%, T=1024 −0.9%, K=4 flat; all bit-identical, strict G1.0 pass. Per layer
  at T=1: GDN→MLP 938 µs → GDN+MLP 800 µs (−139 µs), FA→MLP 872 → 732 µs (−140 µs); merge-point handoff ≈ 17 µs;
  remaining boundaries got ≈ 30 µs dearer. 57% of the predicted −10.5 ms. 4-GPU gates not run.

## Follow-up jobs on hp-laptop (dispatched 2026-09-30, owner away)

Each job works on its own branch cut from `claude/worker-size`, keeps a results doc whose `## Summary` section
states status + verdicts, and writes evidence to its own gpu_node dir (with a README.md). Prompts are committed
verbatim. To check: `git fetch origin && git show origin/<branch>:<doc>`; on hp-laptop
`oc-task ls | grep ws-`, `oc-task log <job> 50`, `~/oc-tasks/<job>/`. Done = the end marker in the log.
Numbers from these jobs are to be checked against the gpu_node logs before being relied on.

| job | question | branch | results doc | evidence (gpu_node) | prompt | end marker |
|---|---|---|---|---|---|---|
| `ws-t1prof` | why 240 workers are +10.9% slower at T=1 (profile-build decomposition, then ≤ 1 follow-up hypothesis) | `claude/ws-t1prof` | `docs/results/2026-09-30-ws-t1prof.md` | `/data/ljy/ws-t1prof/` | `docs/superpowers/prompts/2026-09-30-hplaptop-ws-t1prof.txt` | `WS_T1PROF_END` |
| `ws-tilemech` | is the T=16/64 gain a tiling effect (feed tiling n_workers=240 at 120 workers), and does it help production | `claude/ws-tilemech` | `docs/results/2026-09-30-ws-tilemech.md` | `/data/ljy/ws-tilemech/` | `docs/superpowers/prompts/2026-09-30-hplaptop-ws-tilemech.txt` | `WS_TILEMECH_END` |
| `ws-xsop` | design study (no core change): issue SOP n+1 before SOP n completes, release on completion | `claude/ws-xsop` | `docs/results/2026-09-30-ws-xsop-design.md` | `/data/ljy/ws-xsop/` (only if measured) | `docs/superpowers/prompts/2026-09-30-hplaptop-ws-xsop.txt` | `WS_XSOP_END` |

### Outcomes (all three DONE 2026-09-30; coordinator re-read the production sb_bench JSONs on gpu_node — medians match)

- **ws-t1prof** (`claude/ws-t1prof` @ `f38a5d3`, `/data/ljy/ws-t1prof/`): production T=1 lb2w120 74.19 ms vs lb2w240
  82.40 ms (3 processes each, bit-identical). Profile decomposition (agent-derived, not re-derived by me): the
  +8.2 ms is intra-SOP stage handoff +5.98, worker pickup +2.23, SOP boundary gap +2.13, stage bodies −1.66 ms
  (bodies got FASTER: staged down 157 → 118 µs/job). Step 2 forced 48-column staged tiles at 240 workers: T=1
  88.13 ms (worse), handoff/pickup/gap unchanged → the loss is not the tiling; it scales with the worker count.
  "Frontier polling by 240 workers" is the agent's inference, not measured.
- **ws-tilemech** (`claude/ws-tilemech` @ `6a6a10b`, `/data/ljy/ws-tilemech/`): H-M REFUTED — 120 workers at 128 regs
  with tiling fed n_workers=240 recovers only 17.2% (T=16) / 9.8% (T=64) of the lb2w240 gain, and is +33% slower
  at T=4 (two waves of finer tiles); the gain needs the 240 real CTAs. H-P REFUTED — production fed n_workers=240:
  T=1 +8.9%, T=4 +39.3%, T=16 +13.4%, K=4 T=4 −34.8%, T=64 −1.9%, T=1024 +0.2%. No change recommended.
- **ws-xsop** (`claude/ws-xsop` @ `6f04287`, design only, no run): issuer serial work = plan half ≈ 80 µs (function of
  pc + rows) + publish half ≈ 72 µs (blocked by per-request ScoreBoard/DynamicGraphInstance/NodeRuntime reuse, ledger
  slab WAR, predecessor sink published only in CleanupTail). Mechanism: double-buffered publish surfaces +
  a cross-SOP dependency counter released by one fetch_sub in CleanupTail; bound ≈ 18 ms per T=1 request.
  Cheaper step: 2-way plan memo keyed (pc, rows) ≈ 10 ms per T=1 request (estimate; H6's 1-way memo measured −1.9 ms).

Prepared but NOT dispatched (value dropped after the W2 verdict; only relevant if a ≤ 128-register design is
reopened): `2026-09-30-hplaptop-ws-thinu128.txt`, `2026-09-30-hplaptop-ws-gumicro128.txt`.

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-29 | branch `claude/worker-size` from dev `24f1ffc`; `reg_usage.py` | `reg_usage.py` commit | — |
| 2026-09-29 | W1 plan; Step-0 builds (caps 255/128/64, ptxas -v) running on gpu_node | this commit | `/data/ljy/ws/build0-*.log` |
| 2026-09-29 | W1 Step 0: per-function regs/spills at caps 255/128/64 (only gate_up spills heavily at 128: ~20 KB) | this commit | `/data/ljy/ws/step0-regs.md`, `build0-c*.log` |
| 2026-09-29 | W1 Step 1: micro path `__noinline__` (`3eb0271`); per-function table: P1 refuted as stated, gate_up spill 22.5 KB → 0.9 KB at cap 128; Step 2 A/B running (GPU 2) | `3eb0271` + this commit | `/data/ljy/ws/step1-regs.md`, `/data/ljy/ws/run_w1.sh` |
| 2026-09-30 | W1 Step 2 E2E+obb: all bit-identical; P2 refuted (split255 T=16 +53%, T=64 +21%), P3 refuted (split128 vs split255 T=1 +4%, T=4 +5%); step 2b (dev obb) queued | `sb_summary.py` commit | `/data/ljy/ws/w1/`, `/data/ljy/ws/run_w1b.sh` |
| 2026-09-30 | W1 step 2b dev-vs-split obb; **W1 verdict REFUTED**: thin register-chain bodies need > 128 regs (+11–53% at 1 row), staged fit (≤ +7%), gate_up micro ×6.8; split not neutral → reverted (`2f9898c`) | `2f9898c` + this commit | `/data/ljy/ws/w1b/summary.md` |
| 2026-09-30 | W2 plan + measurement macros | `209c2d2` + this commit | — |
| 2026-09-30 | W2 builds (need `--maxrregcount=128` too: nvlink rejects launch-bounds-only); W2 run started GPU 7 | this commit | `/data/ljy/ws/run_w2.sh`, `/data/ljy/ws/w2/` |
| 2026-09-30 | W2 run 1: lb2w240 rejected (InvalidTileChoice: 239 groups × 68 > job cap); `TAPID_LIST_GROUP_CAP` override | `49b1bc2` | `/data/ljy/ws/w2/` |
| 2026-09-30 | W2 run 2: all bit-identical; **W2 verdict REFUTED** (T=1 +10.9% vs lb2w120, staged stages not faster at 2 CTAs/SM; T=16/64 −37/−30% unexplained); W3 not opened | this commit | `/data/ljy/ws/w2b/summary.md`, `w2b/big/` |

| 2026-09-30 | dispatched hp-laptop ws-t1prof / ws-tilemech / ws-xsop (index above) | this commit | `~/oc-tasks/ws-*/` on hp-laptop |
| 2026-09-30 | hp-laptop jobs DONE; outcomes recorded (t1prof: loss = handoff/pickup, not bodies; tilemech: H-M/H-P refuted; xsop: design ≤ 18 ms/T=1) | this commit | branches `claude/ws-{t1prof,tilemech,xsop}` |
| 2026-09-30 | W2 P2 correction (per-job staged throughput +33–38%, stage-wall gap unexplained → INCONCLUSIVE); owner direction E1–E4 + SOP merging; dispatched ws-move / ws-thrcta / ws-sopmerge | this commit | prompts in `docs/superpowers/prompts/2026-09-30-hplaptop-ws-{move,thrcta,sopmerge}.txt` |
| 2026-10-01 | round-2 outcomes recorded (ws-move, ws-thrcta DONE; ws-sopmerge verdict finished by coordinator) | this commit | branches `claude/ws-{move,thrcta,sopmerge}` |
