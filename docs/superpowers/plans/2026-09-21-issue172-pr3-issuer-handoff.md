# Issue #172 PR3: issuer handoff plan

> Execute this plan on `codex/issue-172-issuer-handoff`, stacked on PR2.

**Goal:** reduce the confirmed `ParkPublish -> next Issue` gap at 4–64 tokens without changing source priority, claim ownership, scoreboard initialization, or WorkerOP arithmetic.

**Evidence:** PR2's 4-token aggregate profile reports a median 24,128 ns `last_job_to_park_publish_ns` and 76,608 ns `ready_to_next_issue_ns`. The current `FetchHighestPcReady` repeatedly scans both terminal and work pools while waiting. `source_poll_misses == 0`, so this slice targets scan/wake behavior, not missing-source recovery.

**Design:** add a device-local `DaemonStatus::source_epoch` doorbell. `CleanupTail` increments it after publishing a local ready continuation. `FetchHighestPcReady` performs its existing highest-PC candidate scan on the first call, when the epoch changes, and at a bounded fallback cadence for host/remote arrivals. Between scans it performs only a lightweight epoch check. Candidate readiness, gather validation, authoritative claim, stale-positive exclusion, mirror reconciliation, and combine-window priority remain unchanged.

## Task 1: Add failing source-epoch contracts

- Add source-contract assertions for the new epoch field, the post-publish increment, and the bounded fallback path.
- Add a small CUDA/runtime test that proves a source epoch update wakes the fetch path and that an unchanged epoch still performs periodic fallback scans.
- Run the focused tests before implementation and record the expected failure.

## Task 2: Implement the HBM source doorbell

- Extend `DaemonStatus` with a device-scope atomic `source_epoch`, initialized with the existing status allocation.
- Increment the epoch only after local continuation blocks have been written `B_READY` in `CleanupTail`.
- Change `FetchHighestPcReady` to retain its full scan as the only selection algorithm, but gate scans on first-use, epoch change, or a small bounded fallback interval; unchanged epochs perform only a lightweight doorbell load.
- Keep terminal host-input and peer-reception correctness through the fallback path; never use the doorbell as an authoritative status or claim decision.

## Task 3: Verify and measure

- Run local Python/source contracts and `git diff --check`.
- On `gpu_node`, build and run `runtime-shape-test`, `graph-builder-test`, `graph-runtime-test`, `core-profile-test`, and `qwen27b-kernel-test`.
- Rebuild `tapid-profile-pyshim` and run paired 4/32/64-token E2E with four repeats.
- Require all correctness checks, no dropped/wrapped trace records, and complete critical-path accounting except the known terminal boundary row.
- Compare PR2 against PR3 for source-poll time and `ready_to_next_issue_ns`; report as an interleaved measurement and do not claim causality without a controlled A/B.

## Task 4: Record and stack

- Add PR3 evidence Markdown/JSON with exact commands, hashes, scan/fallback policy, and measured gaps.
- Commit the implementation and evidence, push `codex/issue-172-issuer-handoff`, create a ready PR targeting PR2, attach it, update issue #172, and create `codex/issue-172-gdn-chunked-scan` without waiting for merge.
