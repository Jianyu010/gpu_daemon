# Issue 136 WaitList Scan Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox ("- [ ]") syntax for tracking.

**Goal:** Cut per-round WaitList traffic with the issue-136 occupancy bitmap, WaitKey sidecar, monotone counter snapshot, and direct-index enqueue while preserving authoritative live checks.

**Architecture:** Split JobWaitingList from JobQueue. Producers publish Job and WaitKey before ready/occupancy. A block-uniform JobPromoter snapshots occupancy, keys, and only active counter planes into shared memory; the scan uses these only to prune candidates, then CASes ready and rereads the live Job and live dependency state.

**Tech Stack:** CUDA C++17, cuda::atomic, nvcc sm_89, Makefile gates, existing Qwen3.6 real-prefill profiler, gpu run on gpu_node.

---

### Task 1: Branch, design, and red tests

**Files:** docs/superpowers/specs/2026-08-21-issue136-waitlist-scan-design.md; tests/waitlist_snapshot_contracts.cu; Makefile; tests/phase3_contracts.cu

- [x] Create the isolated worktree/branch from exact current local HEAD:

~~~bash
git worktree add .worktrees/issue136-waitlist-scan -b codex/issue136-waitlist-scan HEAD
~~~

Expected: branch codex/issue136-waitlist-scan at local base d5aa021.

- [x] Record the approved issue design and measured A/B/1024 policy in the spec file.
- [ ] Add a standalone CUDA contract runner with six named cases: bitmap/ready agreement after churn; stale occupancy/key tolerance; monotone snapshot miss-not-falsify; slot reuse; bounded-probe fallback counting; WaitKey/counter-plane bounds.
- [ ] Add a waitlist-snapshot-contracts Make target and explicit ABI assertions. Do not link the production daemon into this test.
- [ ] Run the new target on gpu_node before implementation. Expected red result: missing WaitKey/WaitCounterPlane/snapshot symbols, not a test typo.
- [ ] Commit the red scaffold:

~~~bash
git add Makefile tests/phase3_contracts.cu tests/waitlist_snapshot_contracts.cu docs/superpowers/specs/2026-08-21-issue136-waitlist-scan-design.md
git commit -m "test(issue136): add waitlist snapshot contract scaffold"
~~~

### Task 2: Add sidecar layouts and pure helpers

**Files:** include/config.cuh; include/buffer_types.cuh; tests/phase3_contracts.cu; tests/waitlist_snapshot_contracts.cu

- [ ] Add WAITLIST_OCCUPANCY_WORDS = (JOBQUEUE_CAPACITY + 31) / 32 and WAITLIST_DIRECT_PROBE_LIMIT = 8.
- [ ] Define WaitKey exactly 8 bytes with dep_tile, dep_col, dep_row, stage_idx, padding; add host/device FromJob.
- [ ] Define WaitCounterPlane with row_finished, col_finished, tile_done, jobs_finished/expected, tile_rows/cols; assert size 1552 bytes.
- [ ] Add host/device ReadyFromSnapshot for TileLocal, RowStripe, CrossStripe, and FullBarrier.
- [ ] Replace only the JobWaitingList alias with a dedicated struct that retains old fields and adds keys, occ, and direct_probe_fallbacks. Keep JobQueue and PromotionQueue unchanged.
- [ ] Run layout/packing cases green, then commit:

~~~bash
git add include/config.cuh include/buffer_types.cuh tests/phase3_contracts.cu tests/waitlist_snapshot_contracts.cu
git commit -m "feat(issue136): add waitlist occupancy and dependency sidecars"
~~~

### Task 3: Implement producer publication and direct-index probing

**Files:** src/scheduler_daemons.cu lines 348-430, 1895-1908, 3263-3280; tests/waitlist_snapshot_contracts.cu

- [ ] Add a red device case that fills the eight direct-probe slots, forces a fallback, and checks the counter; add churn/quiesce checks for popcount(occ)==count and ready != 0 for set bits.
- [ ] In try_enqueue_waiting, start at ticket modulo capacity, probe eight slots, increment direct_probe_fallbacks on bounded failure, then use the existing full-capacity fallback.
- [ ] After claiming ready=2, write the Job and WaitKey, fence, update count/published counters, store ready=1 release, then set the occupancy bit with release.
- [ ] Reset occupancy and fallback counters in InitScoreboard and ScoreBoardResetter.
- [ ] Run the producer test through one gpu run reservation, verify green, and commit:

~~~bash
git add src/scheduler_daemons.cu tests/waitlist_snapshot_contracts.cu
git commit -m "perf(issue136): direct-index waitlist enqueue publication"
~~~

### Task 4: Implement the occupancy-pruned authoritative consumer

**Files:** src/scheduler_daemons.cu lines 3460-3590; tests/waitlist_snapshot_contracts.cu; tests/phase5a_step2_source_contracts.sh

- [ ] Add red stale-bit and slot-reuse cases. A stale hint must never promote; a reused job must promote after its live dependency becomes ready.
- [ ] Pass a snapshot to PromoteReadyWaitingJobs. Scan occupancy first, evaluate WaitKey/counter hint second, CAS ready third, then read the live Job and run live IsWaitingJobReady.
- [ ] On live-readiness or PromotionQueue failure restore ready=1 and retain occupancy. On success clear occupancy while ready=2, then store ready=0; this prevents a new producer bit from being cleared by the retiring consumer.
- [ ] Keep profile accounting, counting authoritative readiness after the live check.
- [ ] Run consumer/churn tests green through gpu run, run source contracts, and commit:

~~~bash
git add src/scheduler_daemons.cu tests/waitlist_snapshot_contracts.cu tests/phase5a_step2_source_contracts.sh
git commit -m "perf(issue136): prune waitlist scan with occupancy hints"
~~~

### Task 5: Implement block-uniform snapshot windows

**Files:** src/scheduler_daemons.cu lines 3460-3710; include/buffer_types.cuh; tests/waitlist_snapshot_contracts.cu; tests/phase5a_step2_source_contracts.sh

- [ ] Add a red monotone-snapshot case: an old counter plane may defer, never falsely promote; a fresh next-round plane must promote.
- [ ] Define the snapshot ABI for 1024 keys, 32 occupancy words, per-stage WaitCounterPlane, stage-valid/dependency metadata, epoch, tail, and valid flag. Keep the key/counter arrays in per-WaitList HBM scratch because the unified persistent `omni_entry` must retain its two-CTA resource envelope; keep the compact occupancy/mask window CTA-local.
- [ ] Snapshot occupancy every round; on epoch/tail change copy all keys coalesced; after occupancy load refresh occupied 8-byte keys to close tail-reservation/reuse races; copy only counter planes named by active keys.
- [ ] Refactor production and profile JobPromoter loops to shared this_sb/sb_active/nonempty/keep_running state. Every thread reaches every snapshot and post-promotion barrier; no barrier is reachable after a per-thread continue.
- [ ] Reject an epoch-mismatched hint; retain the live CAS/Job/IsWaitingJobReady authority.
- [ ] Run all six focused cases green, build the full source gate set, and commit:

~~~bash
git add include/buffer_types.cuh src/scheduler_daemons.cu tests/waitlist_snapshot_contracts.cu tests/phase5a_step2_source_contracts.sh
git commit -m "perf(issue136): snapshot waitlist keys and completion planes"
~~~

### Task 6: GPU-node gates and evidence

**Files:** docs/superpowers/specs/2026-08-21-issue136-waitlist-scan-results.md; ignored golden/real/issue136-waitlist-scan/

- [ ] Run pytest, git diff --check, and all existing source contracts. Record the already-observed pre-existing Step-2 source-contract failure separately.
- [ ] Sync to an explicit issue-specific remote path such as /data/ljy/software/gpu_daemon-issue136-waitlist-scan with rsync exclusions for .git and build, never rsync --delete, and never touch the shared checkout.
- [ ] Build focused tests and coord, wheel, movement, step6p5, pipeline, workerop, sop, tapid-pyshim, profile-pyshim, and core-profile targets with PATH=/usr/local/cuda/bin:$PATH and ARCH=sm_89.
- [ ] Run every CUDA executable through gpu run. Run multi-GPU gates with the available list; if fewer than four GPUs exist, accept native [SKIP] without bypassing gates.
- [ ] Save gate output, GPU count, commit, remote path, and pre-existing failures in the results report, then commit the report.

### Task 7: 4/32/64 A/B and conditional 1024 benchmark

**Files:** docs/superpowers/specs/2026-08-21-issue136-waitlist-scan-results.md; ignored golden/real/issue136-waitlist-scan/bench/

- [ ] Verify the immutable Qwen3.6-27B revision and exact 4, 32, and 64-token reference artifacts.
- [ ] Build exact-base and candidate libraries in separate remote directories; record absolute paths and SHA-256 hashes.
- [ ] Run interleaved paired base/candidate measurements with the same reservation, GPU, checkpoint, prompt, warmups, repeats, and profile-off timing mode. Save raw reports and correctness metrics.
- [ ] Report medians, spread, absolute/percentage deltas, rel_rms/rel_max, and the significance decision. Treat improvement as significant only when paired median beats observed spread without correctness drift.
- [ ] Run candidate 1024-token bench only if 4/32/64 shows a significant improvement; otherwise record explicit omission.
- [ ] Before claiming completion, rerun every claimed verification command, read exit codes/final summaries, run git diff --check and git status, then update the results report with facts versus inference.
