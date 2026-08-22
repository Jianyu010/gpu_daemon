# Issue #136 WaitList scan results

**Date:** 2026-08-22
**Branch:** `codex/issue136-waitlist-scan`
**Merge commit:** `501ee30` (issue 134 poll backoff + issue 136 waitlist scan)
**Poll-backoff baseline:** `15cb9b7f76224a4f9165828fd3082fa117c564de`
**Remote checkout:** `/data/ljy/software/gpu_daemon-issue136-waitlist-scan`
**Node:** NVIDIA L20X, `sm_89`, CUDA 13.0; CUDA executables were launched through `gpu run`.

The baseline is now the issue 134 default, with poll backoff enabled:
`NANOSLEEP_POLL_DELAY_NS=64`, `NANOSLEEP_POLL_MAX_NS=1000000` (1 ms), and
`NANOSLEEP_POLL_GROWTH=4`. The candidate uses the same defaults plus the issue 136
waitlist snapshot/sidecar implementation.

## Correctness and gates

- Issue 136 waitlist source contract: PASS.
- Focused waitlist snapshot contract: 9/9 PASS.
- Selected gate build (`coord`, `wheel`, `movement`, `step6p5`, `pipeline`, `workerop`,
  `sop`): PASS after the final source sync and rebuild.
- Single-GPU runtime gates on GPU7: workerop 5/5, pipeline 18/18, sop 10/10.
- All 11 selected source-contract gates: PASS.

The 4-GPU runtime reservation for `coord`, `wheel`, `movement`, and `step6p5` waited
over 30 minutes because the shared node did not provide four contiguous free GPUs. It
was cancelled without bypassing those gates; their runtime verdict remains unmeasured.
The node load average was 14–21 during the single-GPU gate run, so timing-sensitive
gate results should be interpreted with that environment caveat.

## 4/32/64 A/B with poll backoff enabled

Both groups used the immutable Qwen3.6-27B revision
`6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`, the same saved reference artifacts,
one warmup, three measured repeats, and profile-off timing. All reports returned
`correct=true`; median relative RMS / relative max were unchanged between baseline and
candidate: `0.003906 / 0.004527` (4), `0.003859 / 0.004070` (32), and
`0.004229 / 0.005298` (64).

| Tokens | Backoff baseline median | Issue 134 + 136 median | Delta | Change |
|---:|---:|---:|---:|---:|
| 4 | 5.157553 s | 5.350256 s | +0.192703 s | +3.74% |
| 32 | 5.782584 s | 6.097585 s | +0.315001 s | +5.45% |
| 64 | 6.626700 s | 6.156799 s | -0.469901 s | **-7.09%** |

The previous flat-poll table is superseded by this corrected comparison. The merged
candidate is correct at all three sizes; the observed performance effect is mixed:
4/32 token runs regress modestly, while 64 tokens improves by about 7%.

Library SHA-256 values:

- baseline issue 134 only: `035113af3f2354127d056e491f8c9cf1fee150bac6f7466f48d002628072e737`
- merged issue 134 + 136: `688c97cd1a119fb9d3bea8e2b2f7e3eacad5d38f1338d2a4de40aeb2831a16b7`

Raw reports are retained in the ignored local artifact directory
`golden/real/issue136-waitlist-scan/bench/` and the matching remote directory
`/data/ljy/issue136-waitlist-scan-bench/`.

## Conditional 1024 benchmark

Because the 64-token result showed a material improvement, a same-protocol 1024 check
was run with one warmup and one measured repeat using `reference-1024`.

- Backoff baseline: **58.842134 s**, `correct=true`.
- Merged candidate: remained GPU-active at 100% utilization and produced no warmup or
  measured report after a 10:06 audit window; it was then terminated. No candidate
  1024 timing or correctness result is claimed.

This confirms the merged path for 4/32/64 and the focused/selected gates, but the
candidate's 1024-token scaling behavior needs a separate investigation before it can
be treated as production-ready.
