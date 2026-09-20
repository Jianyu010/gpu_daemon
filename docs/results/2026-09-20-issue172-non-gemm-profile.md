# Issue #172 PR1 — non-GEMM body profile

This is a measurement-only artifact for PR1. It covers the seven registered
non-GEMM WorkerOP bodies using the production-faithful fixtures from the body
benchmark. It does not claim a speedup or change production numeric ordering.

## Reproduction

- Checkout: `codex/issue-172-profile-non-gemm`, commit `8dc0a7c`
- GPU: one NVIDIA L20X, `sm_89`; CUDA 13.0
- Raw run: `gpu run --gpus 1 --wait 60m --timeout 30m`
- Binary: `build/op_body_bench`, built with `ARCH=sm_89`
- Command:

  ```text
  ./build/op_body_bench --ops rmsnorm,gdn_conv_silu,gdn_scan_prep,gdn_scan,gdn_gate_norm,qk_norm_rope,full_attn_prefill --shapes 4x5120,32x5120,64x5120 --ctas 80 --rounds 3 --window-ms 200
  ```

- Raw CSV: `docs/results/2026-09-20-issue172-non-gemm-profile-raw.csv`
- Parsed summary: `docs/results/2026-09-20-issue172-non-gemm-profile-summary.json`
- Summary SHA-256: `8c8b9a5d6ea3c85743e7682e8aca0d232eb7bd71f3d88997cb8bb62eafdaf4d`

The run produced 63 samples (7 operations × 3 shapes × 3 rounds), 21 shape
aggregates, and zero failures. All samples had finite, nonzero timing.

## Median body timings

`median_us_per_job` is the median worker-body duration; `stage_ms` is the
aggregate stage time over all jobs. The requested columns are intentionally a
legal 5120-column comparison tile for every operation, not necessarily the
operation's full logical output width.

| operation | 4 rows (µs/job) | 32 rows (µs/job) | 64 rows (µs/job) |
|---|---:|---:|---:|
| `rmsnorm` | 9.3 | 35.0 | 68.8 |
| `gdn_conv_silu` | 41.2 | 405.7 | 812.1 |
| `gdn_scan_prep` | 41.5 | 269.3 | 540.4 |
| `gdn_scan` | 195.9 | 1461.7 | 2877.8 |
| `gdn_gate_norm` | 184.7 | 1595.1 | 3139.0 |
| `qk_norm_rope` | 51.7 | 388.0 | 788.6 |
| `full_attn_prefill` | 67.7 | 496.4 | 1515.2 |

These are body measurements only. They are evidence for later tiling and
issuer-handoff decisions, not an end-to-end model throughput comparison.

## Stable concurrent baseline

The imported baseline is recorded in
[`2026-09-20-baseline-0f5f1d5.md`](2026-09-20-baseline-0f5f1d5.md) and its
machine-readable summary. It is attributable to completed runs on the base
commit `0f5f1d5`; its raw GPU paths remain on `gpu_node` under
`/data/ljy/baseline-benchmarks/2026-09-20-0f5f1d5-production/`.

The baseline shows TAPID winning at four tokens but falling behind the eager
FP32 Transformers reference from 32 tokens onward. That is context for PR1,
not a causal claim about any individual non-GEMM body.

## Follow-up

The next measurement should use the new `critical_path` section in
`prefill_core_profile.py` at 4, 32, and 64 tokens, retain the raw trace ring,
and report completeness before interpreting any handoff interval. Tiling or
issuer changes belong to the subsequent PRs.
