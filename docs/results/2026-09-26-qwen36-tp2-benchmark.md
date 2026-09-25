# Qwen3.6-27B TP2 prefill benchmark

Measured 2026-09-26 on `gpu_node`, on top of dev commit `53ec813` (the #192
merge). The benchmark harness is on `codex/issue187-tp2-benchmark` at
`cb87394`. This is a two-card TP2 result, separate from the one-card baseline
at the top of [README.md](../../README.md).

## Protocol

- Model: `Qwen/Qwen3.6-27B`, revision
  `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`; same saved prompts and strict
  reference artifacts as the README baseline.
- TAPID: two NVIDIA L20X GPUs, TP degree 2, logical group `0b11`, residual
  owner 1, BF16 weight storage and FP32 activations/compute. `VERIFY_REPLICAS`
  was enabled. Plan in-flight quota was 2, the quota used by gate G1.2, with
  recv-ring depth 4.
- TAPID latency and throughput ran in one session with 16 launch-time work
  slabs per GPU. The latency phase requested 4 and the throughput phase 16;
  the session used their maximum so the ring state remained live between
  phases. The library was compiled with `N_WORK_SLABS=4` and 15 token buffers.
- TAPID single-batch latency: one warmup and three timed repeats for 4/32/64
  tokens, two repeats for 1,024/10,000. Each output was checked against the
  stored dev reference; relative `rel_rms` delta tolerance was 1%.
- TAPID streamed throughput: submit K requests back-to-back, then fetch all K;
  K=1,2,3,4. Throughput is `K * input_tokens / (last_fetch - first_submit)`.
  With quota 2, a K=4 wave submits four requests while at most two are
  admitted in flight.
- Transformers: one NVIDIA L20X, FP32, eager attention, TF32 disabled, one
  warmup, three repeats for 4/32/64 and two repeats for 1,024/10,000. The
  existing runner's reported median is used below; HF tokens/s is input tokens
  divided by that median. This is one HF forward, matching the README table.

## Single-batch latency

| Input tokens | TAPID TP2 (s) | Transformers FP32 (s) | TP2 / HF | Comparison |
|---:|---:|---:|---:|---|
| 4 | 0.1299 | 0.2243 | 0.58× | TP2 1.73× faster |
| 32 | 0.2729 | 0.2282 | 1.20× | TP2 slower |
| 64 | 0.4034 | 0.2252 | 1.79× | TP2 slower |
| 1,024 | 2.1687 | 1.3313 | 1.63× | TP2 slower |
| 10,000 | 21.0019 | 12.2091 | 1.72× | TP2 slower |

## Streamed throughput

TAPID TP2 rates are in prefill input tokens/s. The HF column is the throughput
of one measured Transformers forward (`tokens / HF latency`).

| Input tokens | K=1 | K=2 | K=3 | K=4 | Transformers single forward | K=4 / HF |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 30.8 | 50.2 | 42.0 | 50.0 | 17.8 | **2.80×** |
| 32 | 118.0 | 182.0 | 159.1 | 185.4 | 140.2 | **1.32×** |
| 64 | 159.8 | 222.6 | 203.9 | 230.2 | 284.2 | 0.81× |
| 1,024 | 482.2 | 588.3 | 618.0 | 647.3 | 769.2 | 0.84× |
| 10,000 | 478.6 | 517.8 | 575.2 | 581.3 | 819.1 | 0.71× |

## Validation and comparison

- TAPID correctness checks passed for all five latency cases and all 20
  throughput waves, with TP replica verification enabled.
- The current HF timings differ from the README baseline by −0.26%, +0.28%,
  −2.23%, +0.16%, and −0.25% at 4/32/64/1,024/10,000 tokens, respectively.
  Each is within 2.3% of the recorded baseline.
- The Transformers run logged that its optional fast path was unavailable and
  it fell back to the PyTorch implementation. The measured eager FP32 timings
  still track the README baseline closely.
- TAPID used two GPUs; Transformers used one. The throughput comparison follows
  the README's K=4 TAPID wave versus a single Transformers forward and does not
  equalize GPU count.
- A first harness attempt reopened the TP session between phases and stalled
  because per-process device ring claims survived while the new session reset
  its release counters. That partial run was discarded. The final harness uses
  one session for both phases and quota 2; the full run completed.

## Artifacts

On `gpu_node`:

- TAPID raw report: `/data/ljy/tp2-bench-2026-09-26/tapid.json`
- Transformers per-repeat JSON: `/data/ljy/tp2-bench-2026-09-26/transformers/`
- TAPID console log: `/data/ljy/tp2-bench-2026-09-26/tapid-gpu-run.log`
- Transformers console log: `/data/ljy/tp2-bench-2026-09-26/transformers-gpu-run.log`
- TP2 report SHA256: `a6def67382ff994c85ed86345773501b218a57f3f870f93ed6e11a9cde1852a6`
