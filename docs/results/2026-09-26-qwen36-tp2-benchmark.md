# Qwen3.6-27B TP2 prefill benchmark

Measured on `gpu_node` on 2026-09-26. The benchmark harness and TP2 runtime
were built from commit `645fe1669c7c4d60db5d8b185bd2f34cd6f7e89b`, which is
based on dev commit `53ec813` (#192). This two-card TP2 result is separate from
the one-card baseline at the top of [README.md](../../README.md).

## Protocol

- Model: `Qwen/Qwen3.6-27B`, revision
  `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`. The checkpoint index SHA256 is
  `a8ad2c26fb707ff8c245806315b03e3b4b74595528492423af5dae0ce39b4d9b`.
  The runner verifies model id, revision, checkpoint index, full prompt-set
  hash, prompt identity, manifest hash, and reference artifact hash before
  measuring. Per-case identities are in the raw report's `reference_cases`.
- TAPID: two NVIDIA L20X GPUs (physical ids 4 and 6, `CUDA_VISIBLE_DEVICES=4,6`),
  TP degree 2, logical group `0b11`, residual owner 1, BF16 weight storage and
  FP32 activations/compute. Replica verification was enabled. The deployment
  in-flight quota was 2, matching gate G1.2, with recv-ring depth 4.
- TAPID latency and throughput ran in one session with 16 launch-time work
  slabs per GPU. The latency phase requested 4 and throughput requested 16;
  using one session kept ring state live between phases. The library was built
  with `N_WORK_SLABS=4` and 15 token buffers.
- TAPID single-batch latency used one warmup and three timed repeats for 4/32/64
  tokens, and two repeats for 1,024/10,000 tokens. Outputs were checked against
  the saved dev references using the existing TP2 golden-gate tolerance of 1%.
  This TP-specific tolerance covers partitioned accumulation; the separate
  `1e-6` core-profile check is for single-card bit identity.
- TAPID streamed throughput submitted K requests back-to-back and fetched all K;
  K=1,2,3,4. Throughput is `K * input_tokens / (last_fetch - first_submit)`.
  With quota 2, K=4 submits four requests while at most two are admitted in
  flight.
- Transformers used one NVIDIA L20X, strict FP32, eager attention, TF32 disabled,
  one warmup, three repeats for 4/32/64 and two repeats for 1,024/10,000. The
  conventional median is used, including the arithmetic mean of the two large
  case samples. `transformers_prefill_timing.py` now reports this correctly;
  earlier reports selected the lower of two samples.

## Single-batch latency

| Input tokens | TAPID TP2 (s) | Transformers FP32 (s) | TP2 / HF | Comparison |
|---:|---:|---:|---:|---|
| 4 | 0.1298 | 0.2243 | 0.58× | TP2 1.73× faster |
| 32 | 0.2731 | 0.2282 | 1.20× | TP2 slower |
| 64 | 0.4032 | 0.2252 | 1.79× | TP2 slower |
| 1,024 | 2.1492 | 1.3318 | 1.61× | TP2 slower |
| 10,000 | 21.3138 | 12.2115 | 1.75× | TP2 slower |

## Streamed throughput

TAPID TP2 rates are prefill input tokens/s. The HF column is the throughput of
one measured Transformers forward (`tokens / HF latency`).

| Input tokens | K=1 | K=2 | K=3 | K=4 | Transformers single forward | K=4 / HF |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 30.8 | 49.4 | 41.0 | 48.9 | 17.8 | **2.74×** |
| 32 | 118.2 | 179.5 | 159.7 | 188.1 | 140.2 | **1.34×** |
| 64 | 156.8 | 225.5 | 203.4 | 230.5 | 284.2 | 0.81× |
| 1,024 | 474.5 | 572.9 | 614.9 | 638.7 | 768.9 | 0.83× |
| 10,000 | 469.4 | 518.2 | 566.2 | 564.8 | 818.9 | 0.69× |

## Validation and comparison

- The run completed all 5 single-batch latency cases and all 20 K=1–4 throughput
  waves. It passed 73 correctness checks, including warmups, timed outputs, and
  replica verification. The largest relative `rel_rms` delta was 0.0467% at
  1,024 tokens, within the TP2 gate's 1% tolerance.
- The conventional HF medians differ from the README baseline by −0.26%, +0.28%,
  −2.23%, +0.21%, and −0.23% at 4/32/64/1,024/10,000 tokens. The raw repeat
  measurements are unchanged; only the even-sample median calculation changed.
- The Transformers run logged that its optional fast path was unavailable and
  fell back to PyTorch. Its eager FP32 timings still track the README baseline
  closely.
- TAPID used two GPUs; Transformers used one. The throughput comparison follows
  the README's K=4 TAPID wave versus one Transformers forward and does not
  equalize GPU count.
- The benchmark was queued with `gpu run --gpus 2 --wait 90m --timeout 90m` and
  allocated GPUs 4 and 6. No `gpu reserve` command was used. The strict-provenance
  check-only run passed before queueing.

## Artifacts

On `gpu_node`:

- Refreshed TAPID report: `/data/ljy/tp2-bench-2026-09-26/tapid-verified.json`
- TAPID report SHA256: `7b06437a6e84678e2be1db9bb86505135ba585147a3c23865018f69c8806c02a`
- TAPID queue log: `/data/ljy/tp2-bench-2026-09-26/tapid-verified-gpu-run.log`
- Check-only provenance record: `/data/ljy/tp2-bench-2026-09-26/check-only.json`
- Transformers raw repeats: `/data/ljy/tp2-bench-2026-09-26/transformers/`
- Transformers queue log: `/data/ljy/tp2-bench-2026-09-26/transformers-gpu-run.log`
- TAPID build log: `/data/ljy/tp2-bench-2026-09-26/build-645fe16.log`
- TAPID library SHA256: `f943acabb6121d33faa31f0be3cb90254eb0472f9f5de1dfffa26306dfdcc5b6`
