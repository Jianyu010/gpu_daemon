# gpu_daemon

`gpu_daemon` is a multi-GPU persistent-kernel inference runtime with **automatic load rebalancing**. Each GPU runs a fixed set of device daemons that collectively self-arrange workload distribution — detecting hot spots, negotiating cross-device weight migration, and updating routing topology at runtime — without host intervention. The host only feeds token batches; the system decides where to compute them.

---

## File Structure

```text
include/
  config.cuh                  compile-time constants (N_DEVICES, expert dims, buffer sizes)
  buffer_types.cuh             all shared structs: TokenInBuffer, JobQueue, ExpertRouterMap, …
  auxiliary.cuh                thread layout helpers, status enums
  device_config.cuh            DeviceConfig __constant__ struct — per-device state bundle
  device_agent.cuh / .cu       host-side per-GPU manager (alloc, launch, host threads)
  host_scheduler.cuh / .cu     multi-GPU coordinator (peer access, routing, data feeder)
  scheduler_daemons.cuh / .cu  JobIssuer, ScoreBoardWatcher
  coordinate_daemons.cuh / .cu HelpRequesterDaemon, HelpProviderDaemon
  workers.cuh / .cu            PersistentCore
src/main.cu                    entry point
```

---

## Key Components

### Device Daemons & Workers (CUDA kernel blocks)

All state is accessed via `extern __constant__ DeviceConfig d_config` — zero kernel arguments.

| Component           | Block  | Role                                                                        |
| ------------------- | ------ | --------------------------------------------------------------------------- |
| JobIssuer           | 0      | fetches `B_READY` input buffer → tiles into Jobs → enqueues onto JobQueue   |
| ScoreBoardWatcher   | 1      | polls ScoreBoards → recycles input/output buffers when all jobs finish      |
| HelpRequesterDaemon | 2      | detects hot spot via ScoreBoard occupancy → posts help request              |
| HelpProviderDaemon  | 3      | detects idle state → accepts request → triggers host weight DMA             |
| Worker × N          | 4..N+3 | dequeue Job → `FindExpertById` → `GEMMCompute`                              |

### Host Threads (per GPU unless noted)

| Thread                   | Role                                                                            |
| ------------------------ | ------------------------------------------------------------------------------- |
| DrainTokenQueue          | FIFO dequeue → `cudaMemcpy` into next clean `TokenInBuffer`                     |
| MonitorAndMoveDataToHost | reads finished output buffers, validates results                                |
| MemcpyMonitor            | drives `HostMemcpyQueue` (cross-GPU weight copies via `cudaMemcpyPeerAsync`)    |
| DataFeeder *(shared)*    | generates token batches, round-robins to eligible devices via `ExpertRouterMap` |

---

## Buffer Lifecycle

```text
TokenInBuffer

  B_CLEANED ──[DrainTokenQueue]──► B_FILLING ──► B_READY
      ▲                                               │
      │                                     [JobIssuer claims] → B_INUSE
      │                                               │
      └──[ScoreBoardWatcher zeroes matrix]──── B_STALED


TokenOutBuffer

  B_CLEANED ──[JobIssuer allocates]──► B_FILLING ──► B_READY
      ▲                                                   │
      └──[MonitorAndMoveDataToHost reads + zeroes]────────┘
```

---

## Job Lifecycle Scenario

One complete cycle: token batch arrives → tiled into jobs → computed → buffers recycled.

```text
DrainTokenQueue        JobIssuer               Worker[k]          ScoreBoardWatcher
      │                    │                       │                      │
      │──cudaMemcpy──► B_READY                     │                      │
      │              FetchBuffer(B_READY)           │                      │
      │                    │── alloc ScoreBoard     │                      │
      │                    │── alloc out buffer     │                      │
      │                    │── tile & enqueue ──► Job in JobQueue          │
      │                    │   (n_jobs_expected=T)  │                      │
      │                    │                   dequeue Job                 │
      │                    │                   GEMMCompute                 │
      │                    │                   sb->n_jobs_finished++       │
      │                    │                       │            CheckJobDone(sb) == true
      │                    │                       │            output → B_READY
      │                    │                       │            input  → B_CLEANED
      │◄──────────────────── B_CLEANED ────────────────────────────────────┘
```

---

## Hot-Spot Coordination Protocol

When one device is overloaded and another is idle, the coordination daemons negotiate weight migration autonomously and update the routing topology so the DataFeeder distributes traffic to both.

```text
Device A (overloaded)                        Device B (idle)
─────────────────────                        ───────────────
HotSpotIdentifier: pending ≥ threshold
HelpRequesterPoster: enqueue HR_PENDING ───────────────────►
                                             HelpRequestSeeker: finds HR_PENDING
                                             HelpGrantPoster: CAS → HR_ACCEPTED
                                               alloc swap slot, post HG_PENDING
                                               router_map[expert][B] = 1
HelpGrantPermitter: CAS HG_PENDING → HG_GRANTED ◄──
                                             HelpGrantTracker: post HostMemcpyInstruction
                                             MemcpyMonitor: cudaMemcpyPeerAsync (weights A→B)
                                             SE_ACTIVE, HR_FULFILLED
──────────────────────────────────────────────────────────────────────────────────────────
DataFeeder: eligible = {A, B} → round-robin traffic to both devices
```

---

## Build

```bash
make
./build/persistent_test <gpu0> <gpu1>
```

Requires CUDA 12, `sm_80`. Run `make clean && make` when switching between build environments (e.g., macOS → Docker).
