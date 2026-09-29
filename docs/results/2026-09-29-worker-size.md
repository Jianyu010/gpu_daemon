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

### Step 0 — per-function registers of dev `24f1ffc` (pending)

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-29 | branch `claude/worker-size` from dev `24f1ffc`; `reg_usage.py` | `reg_usage.py` commit | — |
| 2026-09-29 | W1 plan; Step-0 builds (caps 255/128/64, ptxas -v) running on gpu_node | this commit | `/data/ljy/ws/build0-*.log` |
