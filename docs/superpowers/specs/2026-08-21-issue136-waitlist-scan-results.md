# Issue #136 WaitList scan results

**Date:** 2026-08-22
**Branch:** `codex/issue136-waitlist-scan`
**Base:** `d5aa02165de89d36072bbedf6dbd5c8df158bd4b` (`vllm_qwen3-6-27B_dev`)
**Candidate fix:** `bad7c0e` (`fix(issue136): atomically publish wait keys on slot reuse`)
**Remote checkout:** `/data/ljy/software/gpu_daemon-issue136-waitlist-scan`
**Node:** NVIDIA L20X, `sm_89`, CUDA 13.0; all CUDA processes used `gpu run`.

## Correctness and gate verification

The issue-specific source contract passed, and the final focused CUDA contract runner passed
9/9 cases, including an atomic WaitKey store/load round-trip. The selected gate build passed
for `coord`, `wheel`, `movement`, `step6p5`, `pipeline`, `workerop`, and `sop`.

The candidate's 4-GPU runtime results were:

| Gate | Result |
|---|---:|
| workerop | 5 passed, 0 failed |
| pipeline | 34 passed, 0 failed |
| sop | 36 passed, 0 failed |
| wheel | 23 passed, 0 failed, 0 blocked |
| step6p5 | 31 passed, 0 failed |
| coord | 15 cases passed |
| movement | 24 passed, 1 failed, 1 blocked |

The movement failure was `T3.2e`; the blocked case is the gate's declared
`T3.3b` limitation. The exact base reproduced the same timing-sensitive movement
area with 23 passed, 2 failed, 1 blocked (`T3.2d` and `T3.2e` failed), so this is
not an issue-136-specific regression. The node reported load average above 15 during
the sweep. The pre-existing `test-phase5a-step2-source-contracts` failure was also
reproduced and kept separate from the issue-136 result.

After the final atomic-sidecar follow-up, the production path was rerun directly on four
reserved GPUs: `pipeline` finished 34/34 and `sop` finished 36/36, including residual R0/R1.

An earlier candidate build exposed a real SOP residual regression: R0 did not produce
a result and R1 failed, while exact base passed. Temporary live-scan diagnostics showed
that the producer and authoritative live readiness checks were sound; the regression
was in the snapshot hint. Direct-index enqueue uses the ticket modulo capacity only as
a probe start, so bounded probing can publish a key into a different slot. The first repair
refreshed every occupied slot, but review then identified a second issue: a plain `WaitKey`
read could race a producer's slot-reuse write. The final fix packs the sidecar as one 64-bit
word, atomically stores/loads it, refreshes occupied slots only, and removes the unsafe
ticket-indexed incremental copy. The repaired candidate SOP gate passed R0/R1 and finished
36/36.

## 4/32/64 A/B benchmark

The benchmark used the immutable `Qwen/Qwen3.6-27B` revision
`6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`, exact token ids `[23066] * N`, one
warmup, three measured repeats, and profile-off timing. Reference artifacts were generated
with Transformers on two L20X GPUs. The final candidate reruns used explicitly reserved idle
GPU 1 because GPU 0 had unrelated tenant load; all runs returned finite outputs and
`correct=true`. Base and candidate were run in separate groups under the same protocol, not
strictly interleaved, so the spread is included for interpretation.

| Tokens | Base median (s) | Candidate median (s) | Delta | Base spread | Candidate spread |
|---:|---:|---:|---:|---:|---:|
| 4 | 23.294 | 23.819 | +2.25% | 0.869 | 0.928 |
| 32 | 44.234 | 33.002 | **-25.39%** | 4.044 | 5.935 |
| 64 | 62.765 | 47.695 | **-24.01%** | 6.509 | 7.239 |

Correctness metrics were unchanged between base and candidate: median relative RMS
was 0.003906 / 0.003859 / 0.004229 at 4/32/64 tokens, and median relative max
was 0.004527 / 0.004070 / 0.005298. The 32- and 64-token improvements exceed the
observed repeat spread sufficiently to justify the conditional 1024 attempt; the
4-token result is a small regression within the observed repeat variability.

Raw reports and references are retained in the ignored local artifact directory
`golden/real/issue136-waitlist-scan/bench/` (including the final candidate under
`candidate-guard-gpu1/`) and the matching remote directory
`/data/ljy/issue136-waitlist-scan-bench/`.

## Conditional 1024 benchmark

The exact 1024-token reference was generated successfully with `[23066] * 1024`.
The final candidate updated bench was started on explicitly reserved GPU 1 with one
warmup and one measured repeat. It remained GPU-active at 100% utilization but had not
completed warmup after 30 minutes and produced no report. The controlled process was
terminated at that audit point; no 1024 timing or correctness result is claimed. The
partial artifact directory is
`/data/ljy/issue136-waitlist-scan-bench/candidate-guard-gpu1/tokens-1024/`.

This establishes that the implementation is reliable for the tested 4/32/64 real
prefill sizes and all passing functional gates, but the 1024-token scaling behavior
needs a separate investigation before being used as a production benchmark.
