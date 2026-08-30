# Issue 152: worker-owned idle profiling design

## Problem

PR #150 removed `ScoreBoardWatcher`, including the scan that opened the
`all_workers_idle_ns` interval and sampled `peak_active_workers`. `CleanupTail`
still closes an open interval at the capture boundary, so every graph-substrate
profile currently reports zero for both metrics.

The metric must be restored without adding an atomic to every empty poll. The
profile build is already close to production wall time and must remain so.

## Selected design

Use the worker acquire path, as proposed in issue #152. Each worker CTA keeps a
register-local `fleet_idle_member` flag for the current capture. A worker joins
the idle fleet on the first full scoreboard sweep that acquires no job; repeated
empty polls observe the local flag and perform no idle-state atomic or HBM read.
One amortized reset-epoch read remains every 64 empty polls so a host-driven
lifecycle transition cannot strand a persistent worker. Its next successful
dequeue leaves the idle fleet.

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
scoreboard counter increments at dispatch and dispatch returns a shared token.
Body completion consumes that token and decrements even if the capture ended
while the body was running; a capture that starts mid-body has no token and
therefore cannot underflow the counter. Dispatch atomically updates the
high-water mark. This is one additional pair of profile-only atomics per job,
not production overhead.

## ABI and lifecycle

The sidecar schema advances from v4 to v5. C++ and Python ctypes mirrors add:

- the packed idle-fleet state in `CoreSbwProfile`;
- `current_active_workers` in each `CoreScoreboardProfile`.
- a reset epoch, acknowledgement count, and issuer-pause word in `CoreProfile`.

`ResetCoreProfile` first publishes mode Off and a JobIssuer pause, then advances
the reset epoch. All 80 persistent workers acknowledge after their last
old-sidecar access. JobIssuer acknowledges at an existing CTA-collective boundary
after every issuer lane's possible old-sidecar write, then remains paused. Only
after all 81 writers acknowledge does the host replace the sidecar in mode Off,
which also releases JobIssuer, initialize the packed fleet count, and finally
publish the requested mode. Worker acknowledgements also reset register-local
capture and membership state. A 10 s timeout releases JobIssuer and fails
explicitly rather than racing a writer or stranding the daemon.

Capture-end serialization closes an open interval only when the fleet count is
exactly `N_WORKERS_PER_DEVICE`, clears the timestamp, publishes `capture_end_ns`,
and releases the transition lock. It rechecks `capture_end_ns` after acquiring
the lock, so duplicate terminal cleanup is idempotent.

## Tests

The standalone CUDA core-profile gate uses explicit synthetic timestamps:

1. close the reset-time initial idle interval;
2. re-enter the all-idle state for a known 500 ns interval;
3. close at the capture boundary;
4. assert total, longest, entry count, cleared timestamp, and unlocked member
   count;
5. race all 80 threads through both the enter and leave boundaries;
6. call capture close twice and require the first boundary to remain;
7. simulate capture-start/end around bodies and require balanced activity
   counters; and
8. simulate two scoreboard dispatches and completions and assert peak two and
   current zero; and
9. race a delayed issuer-side write against reset, requiring the write to precede
   acknowledgement and the replacement to remain final.

Source/Python tests verify schema, v4/v5 ctypes compatibility, reset handshake,
and dispatch-token plumbing. A real warmup-plus-measurement run exercises the
80-worker reset acknowledgement and proves nonzero idle/active metrics.

## Benchmark decision

Build base and candidate profile libraries identically from detached worktrees.
For 4, 64, and 1024 tokens, run three order-rotated interleaved rounds inside one
GPU reservation per token count. Record wall median/min/max/spread, correctness,
idle totals/longest/entries, and peak workers.

Merge only if the metrics become nonzero and bounded, all correctness/gates pass,
and profile-build wall time shows no repeatable regression. Otherwise leave the
PR open and unmerged.
