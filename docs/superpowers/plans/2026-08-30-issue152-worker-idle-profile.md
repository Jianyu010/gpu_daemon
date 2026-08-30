# Issue 152 Worker-idle Profiler Implementation Plan

**Goal:** Restore worker-idle intervals and active-worker peaks from worker-owned
transitions without regressing profile-build wall time.

**Architecture:** Track per-worker idle membership in worker-local registers,
serialize only all-idle boundary transitions in a packed device atomic, balance
scoreboard activity with per-dispatch tokens, and handshake all 80 workers plus
JobIssuer before reset replaces the sidecar. Keep all changes behind
`TAPID_TEST_CORE_PROFILE`.

### Task 1: Add failing profiler transition contracts

**Files:**
- Modify: `tests/core_profile_test.cu`
- Modify: `python/tests/test_core_profile_source.py`

- [x] Add a CUDA kernel that drives idle join/leave/capture-close with explicit
  timestamps and asserts known total/longest/entry values.
- [x] Add a scoreboard activity kernel that asserts current zero and peak two.
- [x] Add source contracts for worker-path joins/leaves and terminal capture
  closure.
- [x] Run on `gpu_node` and record RED before implementation.

### Task 2: Implement worker-owned transitions

**Files:**
- Modify: `include/core_profile.cuh`
- Modify: `src/workers.cu`
- Modify: `src/scheduler_daemons.cu`
- Modify: `src/device_agent.cu`
- Modify: `python/tapid/bench/core_profile.py`

- [x] Bump sidecar schema and update C++/ctypes layouts.
- [x] Implement packed idle-fleet enter/leave/capture-close helpers.
- [x] Initialize reset-time membership and open at capture publication.
- [x] Join after an empty sweep, leave on dequeue, and join the terminal worker
  before cleanup.
- [x] Maintain per-scoreboard current/peak active workers around body execution.
- [x] Add reset epoch/acknowledgement and idempotent capture close.
- [x] Add concurrent 80-worker and capture-boundary lifecycle cases.
- [x] Run the CUDA gate and Python/source contracts to GREEN.

### Task 3: Verify and benchmark

- [x] Build base/candidate profile libraries from detached worktrees with
  identical flags.
- [x] Run interleaved 4-token profile A/B, three rounds.
- [x] Run interleaved 64-token profile A/B, three rounds.
- [x] Run interleaved 1024-token profile A/B, three rounds.
- [x] Record exact SHAs, library hashes, raw paths, per-round wall/correctness,
  restored metrics, and the merge verdict.

### Task 4: Review and conditionally integrate

- [x] Run relevant GPU and source/Python verification from the final commit.
- [x] Request independent review and fix the sidecar race by failing closed when
  JobIssuer cannot quiesce; record the resulting acceptance failure.
- [ ] Create a PR targeting `substrate_refactor` with the complete A/B record.
- [ ] Merge only on restored metrics, correctness, and no repeatable wall
  regression; otherwise leave the PR open.
