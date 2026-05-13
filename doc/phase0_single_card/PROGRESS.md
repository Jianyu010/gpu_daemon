# Phase 0 Progress

**Status: COMPLETE**

---

## Checklist

### Core Daemon Infrastructure
- [x] `omni_entry` mega-kernel with `blockIdx.x` dispatch
- [x] `ShouldRun()` — stop_flag polling (pinned-mapped)
- [x] `DeviceConfig` `__constant__` struct wired up
- [x] `ThreadLayout` / `LinearThreadLayout` utility
- [x] `Termination()` error path with DaemonStatus writeback

### JobIssuer (Block 0)
- [x] `FetchBuffer` — round-robin status-CAS buffer acquisition
- [x] `FetchScoreBoard` — poll for free scoreboard slot
- [x] `InitOutBuffer` — metadata copy from input to output buffer
- [x] `ComputeTotalTile` — 2D tile count from matrix dimensions
- [x] `JobDecoder` — flat tile index → 2D (row_beg, col_beg, row_end, col_end)
- [x] `InitScoreboard` — bind input/output, set n_expected, in_use=1
- [x] `try_enqueue` — CAS-tail lock-free enqueue with ready-flag handshake
- [x] Striped tile loop across all threads in block
- [x] `ControlDispatch` integration for tile bound filling

### ScoreBoardWatcher (Block 1)
- [x] Scan all scoreboards each iteration
- [x] `CheckJobDone` — completion condition with active_workers bitmask
- [x] `BufferCleaner` — parallel input matrix zeroing (all threads)
- [x] `ScoreBoardResetter` — zero all scoreboard fields, in_use=0
- [x] Output buffer `B_FILLING → B_READY` transition
- [x] Input buffer `B_STALED → B_CLEANED` transition
- [x] Debug status writes to `SBWatcherStatus` for host visibility

### PersistentCore Workers (Blocks 6+)
- [x] Per-worker dedicated `JobQueue` (eliminates dequeue contention)
- [x] Dequeue with ready-flag spin + slot release
- [x] `active_workers[w]` bitmask set/clear around compute
- [x] `n_jobs_finished.fetch_add(1)` on completion
- [x] `WorkerDispatch(func_type, ...)` dispatch call

### Buffer State Machines
- [x] `TokenInBuffer`: B_STALED → B_READY → B_INUSE → B_STALED → B_CLEANED cycle
- [x] `TokenOutBuffer`: B_CLEANED → B_FILLING → B_READY → B_STALED cycle
- [x] `B_ERROR` terminal state on fatal daemon failure
- [x] `thread_scope_system` atomics on all shared-buffer status fields

### Host Infrastructure
- [x] `DeviceAgent` — allocates all pinned-mapped and device buffers
- [x] `DeviceAgent::LaunchKernels` — cooperative kernel launch
- [x] `DeviceAgent::StartMoveIn` — host thread polling TokenQueue → TokenInBuffer
- [x] `DeviceAgent::StartMoveOut` — host thread polling TokenOutBuffer → output
- [x] `HostScheduler::DataFeeder` — token generation, expert routing, burst pacing
- [x] `HostScheduler::WireUpCrossDevicePointers` — `DeviceConfig` upload via `cudaMemcpyToSymbol`
- [x] `ExpertRouterMap` — shared pinned-mapped 2D lookup (home experts initialized at startup)

### Kernels
- [x] `MatrixSum` — element-wise A + B
- [x] `Gemm` — tiled matrix multiply
- [x] `Softmax` — row-wise softmax
- [x] `ReLU`, `GELU`, `SiLU` — element-wise activations

### Known Limitations (resolved in later phases)
- [x] FuncType hardcoded to MatrixSum → fixed in Phase 2 (WorkerDispatch registry)
- [ ] Pipeline shape is hardcoded (one stage) → Phase 3 (PipelineDescriptor)
- [ ] No cross-device coordination → Phase 1 (HelpRequester/Provider)
