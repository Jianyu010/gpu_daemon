# Issue #172 PR2: non-GEMM tiling evidence

Date: 2026-09-21

Branch: `codex/issue-172-non-gemm-tiling`

Commit: `3ca256f`

Preceding branch/PR: `codex/issue-172-profile-non-gemm` / PR #179

## Scope

This change adds an explicit registry-only `reduction_width` contract and batches the Qwen3-27B non-GEMM pointwise/reduction stages where the existing worker ABI permits it. The arithmetic bodies and numerical ordering are unchanged. GDN sequence scan remains one job per value head and is intentionally deferred to PR4.

The selected Qwen policies are:

- pointwise stages: up to 8 rows per job, with a row-list capacity floor;
- `QkNormRope`: 256-column reduction units;
- `GdnGateNorm`, `GdnConv`, and `GdnScanPrep`: 128-column reduction units;
- reduction stages keep full-width jobs for this PR, while declaring their unit contract.

## Environment and commands

- GPU node: `gpu_node`, one NVIDIA GPU, `sm_89`.
- CUDA build: `make -j8 ARCH=sm_89`.
- Profile library SHA-256: `07b985fc23c1253f69d8a416a4620c763c062a28cbfc2368b52e71cf3c6a41a0`.
- E2E checkpoint: `/data/models/Qwen3.6-27B`.
- Reference outputs: `/data/ljy/issue136-waitlist-scan-bench/reference`.
- E2E command shape:

  ```bash
  PYTHONPATH=. python3 scripts/benchmark/prefill_core_profile.py \
    --checkpoint /data/models/Qwen3.6-27B \
    --reference-dir /data/ljy/issue136-waitlist-scan-bench/reference \
    --prompts /data/ljy/issue136-waitlist-scan-bench/prompts.json \
    --prompt-indices <0|1|2> --profile-mode paired --warmups 1 --repeats 4 \
    --output-dir /data/ljy/issue172-profile/e2e/pr2-tok<4|32|64> \
    --lib build/libtapid_profile_py.so --gpu 0
  ```

Raw reports are retained on `gpu_node` under `/data/ljy/issue172-profile/e2e/pr2-tok4`, `/data/ljy/issue172-profile/e2e/pr2-tok32`, and `/data/ljy/issue172-profile/e2e/pr2-tok64`.

## Verification

The following passed on `gpu_node`:

```text
runtime_shape_test: 0 failure(s)
graph_builder_test: graph ABI and qwen capacity contracts: PASS
graph_runtime_test: 8 passed, 0 failed
core_profile_test: PASS
```

Local Python and source-contract gates from the PR2 plan also passed:

```text
180 passed, 7 skipped
core_model_boundary: OK
```

The paired E2E reports completed with `correctness.ok == true` for all 24 runs (4/32/64 tokens × off/aggregate × 4 repeats). The aggregate trace had 781 records, zero dropped records, and no ring wrap in each capture. The critical-path summary had 128 complete of 129 SOP rows; the single incomplete row is the terminal boundary without a following issue, matching the existing lineage convention.

## Job-count result

The table compares the PR1 capture directories `/data/ljy/issue172-profile/e2e/tok4`, `tok32`, and `tok64` with this branch. Counts are `worker.ops[*].jobs_seen` from aggregate repeat 0.

| tokens | stage | PR1 | PR2 | change |
|---:|---|---:|---:|---:|
| 4 | `qwen27b_gdn_scan_prep` | 12,480 | 3,120 | 4x fewer |
| 4 | `qwen27b_gdn_gate_norm` | 192 | 48 | 4x fewer |
| 4 | `qwen27b_qk_norm_rope` | 64 | 16 | 4x fewer |
| 32 | `qwen27b_gdn_scan_prep` | 99,840 | 12,480 | 8x fewer |
| 32 | `qwen27b_gdn_gate_norm` | 1,536 | 192 | 8x fewer |
| 32 | `qwen27b_qk_norm_rope` | 512 | 64 | 8x fewer |
| 64 | `qwen27b_gdn_scan_prep` | 199,680 | 24,960 | 8x fewer |
| 64 | `qwen27b_gdn_gate_norm` | 3,072 | 384 | 8x fewer |
| 64 | `qwen27b_qk_norm_rope` | 1,024 | 128 | 8x fewer |

The GDN scan job count remains 2,304 at all three shapes because PR2 deliberately does not alter the sequence-scan decomposition.

## Wall-time observation

Aggregate wall time (repeat 0) was 0.118959/0.437993/0.838552 seconds for PR1 and 0.129114/0.416771/0.752506 seconds for PR2 at 4/32/64 tokens. These are interleaved profile measurements, not a causal performance claim; the intended PR2 evidence is the reduced job count plus numerical and ABI correctness.

## Issuer and critical-path sample

For the PR2 4-token aggregate repeat 0, issuer phase totals were:

```text
source_poll       110,375,648 ns
sink_claim          1,287,264 ns
scoreboard_claim      118,816 ns
plan_and_bind       4,499,104 ns
pre_issue           5,283,488 ns
stage_issue         3,762,784 ns
```

The source poll reported zero misses. For the 128 non-terminal 4-token SOP rows, the aggregate critical-path medians were 26,816 ns issue-to-stamp-start, 4,416 ns stamp-complete-to-first-job, 76,608 ns ready-to-next-issue, and 100,528 ns last-job-to-next-issue. These measurements identify issuer handoff as the next independent optimization target for PR3; they do not attribute the total wall time to any single phase.
