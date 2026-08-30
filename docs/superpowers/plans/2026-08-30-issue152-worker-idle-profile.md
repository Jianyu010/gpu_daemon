# Issue 152 Worker-idle Profiler Implementation Plan

**Goal:** Restore worker-idle intervals and active-worker peaks from worker-owned
transitions without regressing profile-build wall time.

**Architecture:** Track per-worker idle membership, serialize only all-idle
boundary transitions in a packed device atomic, and track scoreboard activity at
dispatch/body boundaries. Keep all changes behind `TAPID_TEST_CORE_PROFILE`.

### Task 1: Add failing profiler transition contracts

**Files:**
- Modify: `tests/core_profile_test.cu`
- Modify: `python/tests/test_core_profile_source.py`

- [ ] Add a CUDA kernel that drives idle join/leave/capture-close with explicit
  timestamps and asserts known total/longest/entry values.
- [ ] Add a scoreboard activity kernel that asserts current zero and peak two.
- [ ] Add source contracts for worker-path joins/leaves and terminal capture
  closure.
- [ ] Run on `gpu_node` and record RED before implementation.

### Task 2: Implement worker-owned transitions

**Files:**
- Modify: `include/core_profile.cuh`
- Modify: `src/workers.cu`
- Modify: `src/scheduler_daemons.cu`
- Modify: `src/device_agent.cu`
- Modify: `python/tapid/bench/core_profile.py`

- [ ] Bump sidecar schema and update C++/ctypes layouts.
- [ ] Implement packed idle-fleet enter/leave/capture-close helpers.
- [ ] Initialize reset-time membership and open at capture publication.
- [ ] Join after an empty sweep, leave on dequeue, and join the terminal worker
  before cleanup.
- [ ] Maintain per-scoreboard current/peak active workers around body execution.
- [ ] Run the CUDA gate and Python/source contracts to GREEN.

### Task 3: Verify and benchmark

- [ ] Build base/candidate profile libraries from detached worktrees with
  identical flags.
- [ ] Run interleaved 4-token profile A/B, three rounds.
- [ ] Run interleaved 64-token profile A/B, three rounds.
- [ ] Run interleaved 1024-token profile A/B, three rounds.
- [ ] Record exact SHAs, library hashes, raw paths, per-round wall/correctness,
  restored metrics, and the merge verdict.

### Task 4: Review and conditionally integrate

- [ ] Run relevant GPU and source/Python verification from the final commit.
- [ ] Request independent review and fix all Critical/Important findings.
- [ ] Create a PR targeting `substrate_refactor` with the complete A/B record.
- [ ] Merge only on restored metrics, correctness, and no repeatable wall
  regression; otherwise leave the PR open.
