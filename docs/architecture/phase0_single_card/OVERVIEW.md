# Phase 0 — Single-Card Mega-Kernel

## Goal

Establish the foundational execution model: one persistent CUDA kernel per GPU that
internally specializes blocks into schedulers and workers. Prove that the pinned-mapped
state machine approach can sustain a full token-processing pipeline — input → tile jobs
→ compute → output → recycle — without host-driven kernel relaunches.

## Status: COMPLETE

---

## Delivered Components

### On-Device Daemons

| Block | Name | Role |
|-------|------|------|
| 0 | `JobIssuer` | Polls `TokenInBuffer` for `B_READY`, decomposes matrix into tiles, initializes `ScoreBoard`, enqueues `Job` per tile into per-worker `JobQueue` |
| 1 | `ScoreBoardWatcher` | Polls all `ScoreBoard` slots; on completion calls `BufferCleaner` to zero input, marks output `B_READY`, resets scoreboard |

Helper functions called within daemon blocks (not separate blocks):
- `BufferCleaner` — parallel zeroing of input matrix (called by ScoreBoardWatcher)
- `JobDecoder` — converts flat tile index to 2D `(row_beg, col_beg, row_end, col_end)` bounds
- `ControlDispatch` — fills tile bounds into `Job` based on `DirectiveType` (initially only `Standard2D`)
- `FetchBuffer`, `FetchScoreBoard` — round-robin polling helpers

### On-Device Workers

Blocks 6 through 6+N-1, each running `PersistentCore`:
- Dequeues `Job` from own dedicated `JobQueue`
- Calls `WorkerDispatch(job.func_type, ...)` to compute the tile
- Increments `n_jobs_finished` on the `ScoreBoard`

### Host Threads (per DeviceAgent)

| Thread | Role |
|--------|------|
| `MoveIn` | Monitors token arrival queue; copies token data into `TokenInBuffer` slots, sets `B_READY` |
| `MoveOut` | Polls `TokenOutBuffer` for `B_READY`; reads results; marks `B_STALED` |
| `DataFeeder` | (HostScheduler-level) generates/routes token data to target device's `TokenInBuffer` |

### Key Data Structures

- `TokenInBuffer` / `TokenOutBuffer` — pinned-mapped, 5-state status machine
- `Job` — tile bounds + expert + func_type + directive_type + ScoreBoard pointer
- `Slot` / `JobQueue` — per-worker MPSC ring buffer (lock-free CAS tail)
- `ScoreBoard` — batch tracking: n_expected, n_published, n_finished, active_workers bitmap
- `DeviceConfig` — `__constant__` struct holding all device-side pointers
- `DaemonStatus` — status/return_code for host-visible daemon health

## Key Design Decisions

**Why per-worker dedicated JobQueues?**
Initial design used a shared JobQueue with multiple workers dequeuing. This created
dequeue contention under high tile counts. Switched to N dedicated queues with
round-robin assignment by JobIssuer (`tile_idx % N_WORKERS`). Eliminates all dequeue
contention; each worker is the sole consumer of its queue.

**Why poll with `__nanosleep` instead of spin?**
GPU persistent threads burning warp slots on a pure spin loop starve workers of SMs.
`__nanosleep(NANOSLEEP_POLL_DELAY_NS)` yields the SM slot between poll iterations.

**Why separate ScoreBoardWatcher from JobIssuer?**
JobIssuer is latency-sensitive (enqueuing must complete before workers can start).
Completion handling (zeroing input buffer, recycling scoreboard) involves a parallel
memory-clear pass (`BufferCleaner`) that would block the next batch's issue if combined.

## Files

```
include/buffer_types.cuh        — TokenInBuffer, TokenOutBuffer, Job, ScoreBoard, JobQueue
include/device_config.cuh       — DeviceConfig __constant__ struct
include/scheduler_daemons.cuh   — JobIssuer, ScoreBoardWatcher declarations
include/workers.cuh             — PersistentCore declaration
include/auxiliary.cuh           — ThreadLayout, ShouldRun, LinearThreadLayout
include/control_registry.cuh    — ControlDispatch, DirectiveType
include/func_registry.cuh       — WorkerDispatch, FuncType
src/scheduler_daemons.cu        — JobIssuer, ScoreBoardWatcher, BufferCleaner impl
src/workers.cu                  — PersistentCore impl
src/device_agent.cu             — DeviceAgent: alloc, launch, MoveIn/MoveOut threads
src/host_scheduler.cu           — HostScheduler: DataFeeder, LaunchAll, WireUp
src/main.cu                     — Entry point
src/kernels/                    — gemm.cu, softmax.cu, matrix_sum.cu, activations.cu
```
