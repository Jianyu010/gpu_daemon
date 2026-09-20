# Issue #172 PR1 — non-GEMM body profile

This is a measurement-only artifact for PR1. It covers the seven registered
non-GEMM WorkerOP bodies using the production-faithful fixtures from the body
benchmark. It does not claim a speedup or change production numeric ordering.

## Reproduction

- Checkout: `codex/issue-172-profile-non-gemm`, commit `efe3d09`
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

## Paired E2E profile

The new `critical_path` analyzer was exercised at 4, 32, and 64 tokens with
one warmup and one paired `off`/`aggregate` repeat per token count. All six
reports passed the finite-output correctness check and had zero dropped trace
records. The raw reports, including full trace records, remain on `gpu_node`
under `/data/ljy/issue172-profile/e2e/`; the checked-in compact summary is
`2026-09-20-issue172-e2e-profile-summary.json` (SHA-256
`0232c4f3ba777c0d7037b4dad3051280dbca9e669020506ce34e86b7dc87e5e3`).

After the lineage-correlation fix, a fresh 4-token aggregate smoke capture
also produced 129 rows, 128 complete rows, one terminal incomplete row, and
zero dropped trace records. Its raw report is retained at
`/data/ljy/issue172-profile/e2e/latest-lineage/`; the profile library SHA-256
was `f3e6088389087fcf8faf1c20cac93fa9aad9bd81ec5bcdf1807529e118197852`.

| tokens | off wall (s) | aggregate wall (s) | aggregate/off | complete rows | total rows |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.1147 | 0.1190 | 1.037× | 128 | 129 |
| 32 | 0.4251 | 0.4380 | 1.030× | 128 | 129 |
| 64 | 0.8146 | 0.8386 | 1.029× | 128 | 129 |

Aggregate-mode critical-path medians are in nanoseconds:

| tokens | issue→stamp start | stamp | stamp complete→first job | worker span | last job→park | ready→next issue | last job→next issue |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 25,728 | 31,360 | 4,256 | 709,344 | 24,256 | 74,128 | 98,608 |
| 32 | 58,368 | 31,168 | 4,640 | 2,610,560 | 24,480 | 79,952 | 104,304 |
| 64 | 177,664 | 31,296 | 4,672 | 5,248,992 | 24,448 | 86,432 | 110,544 |

Each capture has one incomplete terminal row because there is no subsequent
issue after the final publication; the completeness counter makes that visible
instead of treating the missing interval as zero. These observations are
measurement evidence only. Tiling or issuer changes belong to subsequent PRs.

## Verification record

The focused GPU gate sweep passed `datablock` (18/0), `workerop` (5/0),
`expert_ffn`, `model_format` (4/0), all four SDK drop-in gates (14/0, 6/0,
10/0, 9/0), and `denseweight` (19/0). All source-contract gates and the full
Python unit suite passed in the same sweep. The gate log is retained on
`gpu_node` at `/data/ljy/issue172-profile/gates.log`; the node reported a high
shared load average, so this record is a correctness gate result, not a timing
comparison. `core-profile-test` and the `tapid-profile-pyshim` build also passed
separately under `gpu run`.
