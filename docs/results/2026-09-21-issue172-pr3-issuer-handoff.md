# Issue #172 PR3: issuer handoff evidence

Date: 2026-09-21

Branch: `codex/issue-172-issuer-handoff`

Preceding branch/PR: `codex/issue-172-non-gemm-tiling` / PR #180

## Scope and implementation

PR3 adds a device-local `DaemonStatus::source_epoch` doorbell. `CleanupTail` increments it after publishing local continuation blocks as `B_READY`. `FetchHighestPcReady` keeps the existing highest-PC selection, gather readiness check, authoritative claim, stale-positive exclusion, and terminal-mirror reconciliation. It performs a full candidate scan on first use, on an epoch change, and at a bounded 64-poll fallback for host-fed terminal or peer-arrival paths; unchanged epochs perform only a doorbell load.

The first A/B variant also inserted the configured nanosleep between unchanged epochs. That variant was rejected because the 4-token paired run increased the measured `ready_to_next_issue` median. The final implementation contains the doorbell/fallback policy without that sleep, so the change does not add a deliberate wait to the handoff path.

No scoreboard initialization, WorkerOP body, numerical order, or source-priority rule changed.

## Environment and commands

- GPU node: `gpu_node`, one GPU, `sm_89`.
- Build: `make -j8 ARCH=sm_89 tapid-profile-pyshim`.
- Final profile library SHA-256: `7f3de6efb3dacf04d0bc1976e79105df61faff3f2d3f877566d3a1ec23ac77a4`.
- Raw final reports: `/data/ljy/issue172-profile/e2e/pr3b-tok4`, `/data/ljy/issue172-profile/e2e/pr3b-tok32`, `/data/ljy/issue172-profile/e2e/pr3b-tok64`.
- Baseline comparison: PR2 reports under `/data/ljy/issue172-profile/e2e/pr2-tok4`, `pr2-tok32`, and `pr2-tok64`.

Each final shape used paired mode with one warmup and four repeats, covering both off and aggregate profiles.

## Verification

GPU verification passed:

```text
runtime_shape_test: 0 failure(s)
graph_builder_test: graph ABI and qwen capacity contracts: PASS
graph_runtime_test: 8 passed, 0 failed
qwen27b_kernel_test: 15 passed, 0 failed, 0 skipped
core_profile_test: PASS
issuer_handoff_contract: OK
```

The final PR3 E2E set completed 24/24 correctness checks. Every aggregate capture had 781 trace records, zero dropped records, and no wrap. Critical-path accounting was 128 complete of 129 SOP rows; the one incomplete row is the terminal boundary with no following issue.

## Measured handoff gaps

Values are median nanoseconds across the four aggregate repeats. The comparison is interleaved and is not presented as a causal speedup claim.

| tokens | branch | last job → park | park → next issue | last job → next issue | aggregate wall |
|---:|---|---:|---:|---:|---:|
| 4 | PR2 | 24,216 | 76,368 | 100,448 | 0.129162 s |
| 4 | PR3 | 24,240 | 78,272 | 101,856 | 0.129164 s |
| 32 | PR2 | 24,360 | 81,456 | 105,840 | 0.416171 s |
| 32 | PR3 | 24,352 | 80,896 | 105,552 | 0.416488 s |
| 64 | PR2 | 24,256 | 87,664 | 111,816 | 0.752368 s |
| 64 | PR3 | 24,272 | 87,368 | 112,128 | 0.753754 s |

The measurements are within run-to-run noise and do not demonstrate an end-to-end wall-time improvement. The production value of this slice is the explicit HBM wake hint and bounded fallback contract, which removes redundant full-pool scans while retaining an authoritative fallback for terminal and remote arrivals. PR3 therefore does not claim to solve the 1024–10000-token regime or claim a causal speedup.

For the final PR3 4-token aggregate repeat 0, issuer phase totals were:

```text
source_poll       110,606,496 ns
sink_claim          1,225,760 ns
scoreboard_claim      107,424 ns
plan_and_bind       4,463,200 ns
pre_issue           5,161,792 ns
stage_issue         3,770,688 ns
```
