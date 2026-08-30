# Issue 152: worker-owned idle profiling design

## Problem

PR #150 removed `ScoreBoardWatcher`, including the scan that opened the
`all_workers_idle_ns` interval and sampled `peak_active_workers`. `CleanupTail`
still closes an open interval at the capture boundary, so every graph-substrate
profile currently reports zero for both metrics.

The metric must be restored without adding an atomic to every empty poll. The
profile build is already close to production wall time and must remain so.

## Selected design

Use the worker acquire path, as proposed in issue #152. Each profile worker has
a single-writer `fleet_idle_member` flag. A worker joins the idle fleet after a
full scoreboard sweep acquires no job; repeated empty polls observe the flag and
perform no atomic. Its next successful dequeue leaves the idle fleet.

Profile reset starts all workers as idle members. When JobIssuer opens a capture,
it opens the initial all-idle interval before publishing `capture_start_ns`.
This represents the period between source claim and the first worker dequeue and
also makes membership well-defined before workers race the newly instantiated
frontier. The terminal worker joins the idle fleet after retiring the final body
and before `CleanupTail` closes the capture.

The fleet count is one device-scope atomic word. Its high bit is a short-lived
transition lock and its low bits are the member count. Ordinary join/leave
transitions use CAS. The `79 -> 80` join and `80 -> 79` leave acquire the lock,
write or close the interval timestamp, then publish the unlocked count. This
prevents a first active worker from observing the count before the last idle
worker has published `all_workers_idle_entered_ns`.

`peak_active_workers` is restored independently and exactly. A profile-only
scoreboard counter increments at dispatch and decrements at body completion;
dispatch atomically updates its high-water mark. This is one additional pair of
profile-only atomics per job, not production overhead.

## ABI and lifecycle

The sidecar schema advances from v4 to v5. C++ and Python ctypes mirrors add:

- the packed idle-fleet state in `CoreSbwProfile`;
- `fleet_idle_member` in each `CoreWorkerProfile`, consuming existing padding;
- `current_active_workers` in each `CoreScoreboardProfile`.

`ResetCoreProfile` initializes all member flags and the packed fleet count while
the mode is Off. Capture-end serialization closes an open interval only when the
fleet count is exactly `N_WORKERS_PER_DEVICE`, clears the timestamp, publishes
`capture_end_ns`, and releases the transition lock.

## Tests

The standalone CUDA core-profile gate uses explicit synthetic timestamps:

1. close the reset-time initial idle interval;
2. re-enter the all-idle state for a known 500 ns interval;
3. close at the capture boundary;
4. assert total, longest, entry count, cleared timestamp, and unlocked member
   count;
5. simulate two scoreboard dispatches and completions and assert peak two and
   current zero.

Source/Python tests verify schema and ctypes layout. The existing real profile
runner then proves nonzero idle and active-worker values.

## Benchmark decision

Build base and candidate profile libraries identically from detached worktrees.
For 4, 64, and 1024 tokens, run three order-rotated interleaved rounds inside one
GPU reservation per token count. Record wall median/min/max/spread, correctness,
idle totals/longest/entries, and peak workers.

Merge only if the metrics become nonzero and bounded, all correctness/gates pass,
and profile-build wall time shows no repeatable regression. Otherwise leave the
PR open and unmerged.
