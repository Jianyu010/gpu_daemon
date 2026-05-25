# gpu_daemon

`gpu_daemon` is a multi-GPU persistent-kernel inference runtime with **automatic load rebalancing** built on two core mechanisms:

1. **Daemon-Worker on-device Job Scheduling** — a set of persistent CUDA blocks per GPU act as daemons that tile incoming token batches into jobs and distribute them across 100 dedicated per-worker queues, eliminating dequeue contention entirely.
2. **Help Requester–Provider non-host orchestration** — when a device detects a hotspot, its coordination daemons negotiate weight migration with an idle peer over P2P atomics, trigger a host `cudaMemcpyPeerAsync` directly from the GPU, and update the routing topology — all without host-side scheduling logic.

The host only feeds token batches and executes DMAs on demand; every routing and load-balancing decision originates on-device.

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
  coordinate_daemons.cuh / .cu HelpRequester, HelpRequestTracker, HelpProvider, HelpGrantTracker
  workers.cuh / .cu            PersistentCore
src/main.cu                    entry point
```

---

## On-Device Architecture

All state is accessed via `extern __constant__ DeviceConfig d_config` — zero kernel arguments.

### 1. Job Scheduling — Daemon-Worker Layer

```text
Block 0   JobIssuer           fetches B_READY input → tiles into Jobs → enqueues onto per-worker JobQueues
Block 1   ScoreBoardWatcher   polls ScoreBoards → recycles input/output buffers when all jobs finish
Block 6   HostCommandDecoder consumes runtime pipeline commands
Blocks N_DAEMON_BLOCKS…N_DAEMON_BLOCKS+N-1
          Worker × 100 each dequeues its own JobQueue → FindExpertById → GEMMCompute
```

**Per-worker dedicated queues:** each of the 100 workers owns one `JobQueue` (capacity 128). The JobIssuer distributes tiles round-robin (`tile_idx % N_WORKERS`), so every worker dequeues from its private queue with no contention. There is no shared dequeue lock.

**Job lifecycle:**

```text
JobIssuer                        Worker[k]               ScoreBoardWatcher
    │                                │                           │
    ├─ FetchBuffer(B_READY) ─► B_INUSE                          │
    ├─ alloc ScoreBoard (n_jobs_expected = T)                    │
    ├─ alloc TokenOutBuffer                                      │
    ├─ tile & enqueue ──────────────►│                          │
    │   (round-robin to jq[k])       │                          │
    │                           dequeue Job                      │
    │                           GEMMCompute                      │
    │                           sb->n_jobs_finished++            │
    │                                │         CheckJobDone(sb) == true
    │                                │         out → B_READY
    │                                │         in  → B_CLEANED
```

### 2. Help Coordination — Non-Host Orchestration

```text
Block 2   HelpRequester        hotspot detection (ScoreBoard occupancy ≥ threshold) → posts HR_PENDING
Block 3   HelpRequestTracker   drives the requester side of the HelpRequest state machine
Block 4   HelpProvider         idle detection → scans peer HelpRequestQueues → posts HelpGrant
Block 5   HelpGrantTracker     drives the provider side; triggers host memcpy; updates router map
```

**GPU-initiated host action:** when Block 5 confirms a grant (HG_GRANTED), it writes a `HostMemcpyInstruction` into a pinned-mapped `HostMemcpyQueue` and spin-waits until the host's `MemcpyMonitor` thread sets `instr.done = 1` after `cudaStreamSynchronize`. Only then does Block 5 call `SwapStateActivator()` to mark the swap slot active and update the `ExpertRouterMap`. This ensures the DataFeeder never routes tokens to a provider before its weights have arrived.

#### HelpRequest state machine (one slot per active request, lives on requester's device)

```text
HR_EMPTY
  │  [Block 2 – hotspot detected, home device only]
  ▼
HR_PENDING ──[Block 4 peer CAS]──► HR_CLAIMED
  │                                    │
  │                          [Block 3 CAS HG_PENDING→HG_GRANTED]
  │                                    ▼
  │                               HR_GRANTED
  │                                    │
  │                          [Block 5 memcpy done → SwapStateActivator]
  │                                    ▼
  │                               HR_FULFILLED
  │                                    │
  │         [Block 3: hotspot persists?]│[hotspot gone → CAS HG_ACTIVE→HG_REVOKED]
  │                                    ▼
  │                               HR_STALED
  │                                    │
  │                    [Block 5 P2P-writes HR_CANCELED after drain]
  │                                    ▼
  │                               HR_CANCELED
  │                                    │
  │                          [Block 3 cleans slot]
  └────────────────────────────────────▼
                                   HR_EMPTY
```

#### HelpGrant state machine (one slot per active grant, lives on provider's device)

```text
HG_EMPTY
  │  [Block 4 – idle, claim succeeded]
  ▼
HG_PENDING ──[provider busy?]──► HG_ABORTED ──[Block 5 cleanup]──► HG_EMPTY
  │
  │  [Block 3 CAS → HG_GRANTED]
  ▼
HG_GRANTED ──[provider busy?]──► HG_ABORTED
  │
  │  [Block 5: TriggerHostMemcpy → spin-wait → SwapStateActivator]
  ▼
HG_ACTIVE
  │  [provider idle too long → self-revoke]    [requester revokes]
  ├──────────────────────────────────────────► HG_REVOKED
  │                                                │
  │                             [Block 5: clear router map]
  │                             [Block 5: JobDrainer – wait n_act_job==0]
  │                             [Block 5: P2P-write HR_CANCELED to requester]
  │                             [Block 5: free swap slot, clean grant]
  └──────────────────────────────────────────────► HG_EMPTY
```

#### Coordination sequence (Device A overloaded, Device B idle)

```text
Device A (overloaded)                              Device B (idle)
─────────────────────                              ───────────────
Block 2: pending ≥ HOTSPOT_SB_THRESHOLD
Block 2: post HR_PENDING ─────────────────────────►
                                                   Block 4: scan peer HRQ, find HR_PENDING
                                                   Block 4: CAS HR_PENDING → HR_CLAIMED
                                                   Block 4: alloc swap slot (SE_MIGRATING)
                                                   Block 4: post HG_PENDING
Block 3: CAS HG_PENDING → HG_GRANTED, HR_GRANTED ◄─
                                                   Block 5: sees HG_GRANTED
                                                   Block 5: write HostMemcpyInstruction → HostMemcpyQueue
                                                   Block 5: spin-wait done == 1
                                                       │
                                          ┌────────────┘
                                          │ [Host MemcpyMonitor thread]
                                          │ cudaMemcpyPeerAsync(weights A→B)
                                          │ cudaStreamSynchronize
                                          │ instr.done = 1
                                          └───────────────────────────────────────────►
                                                   Block 5: SwapStateActivator
                                                     router_map[expert][B] = 1  (SE_ACTIVE)
                                                     HR_FULFILLED
──────────────────────────────────────────────────────────────────────────────────────────
DataFeeder: eligible = {A, B} → shortest-queue round-robin to both devices
```

---

## Host Threads (per GPU unless noted)

| Thread                     | Role                                                                                   |
| -------------------------- | -------------------------------------------------------------------------------------- |
| `DrainTokenQueue`          | FIFO dequeue → `cudaMemcpy` into next clean `TokenInBuffer`                            |
| `MonitorAndMoveDataToHost` | reads finished `TokenOutBuffer` (B_READY), validates results, zeroes and recycles      |
| `MemcpyMonitor`            | polls `HostMemcpyQueue`; executes `cudaMemcpyPeerAsync`; signals `done=1` to GPU       |
| `DataFeeder` *(shared)*    | phase-driven token feeder; routes each expert to eligible devices via `ExpertRouterMap`|

---

## Buffer Lifecycle

```text
TokenInBuffer

  B_CLEANED ──[DrainTokenQueue]──► B_FILLING ──► B_READY
      ▲                                               │
      │                                     [JobIssuer claims] → B_INUSE → B_STALED
      │                                                                         │
      └──────────────────────[ScoreBoardWatcher zeroes matrix]──────────────────┘


TokenOutBuffer

  B_CLEANED ──[JobIssuer allocates]──► B_FILLING ──► B_READY
      ▲                                                   │
      └──[MonitorAndMoveDataToHost reads + zeroes]────────┘
```

---

## Build

```bash
make
./build/persistent_test <gpu0> <gpu1> <gpu2>
```

Requires CUDA 12, `sm_80`. Run `make clean && make` when switching between build environments (e.g., macOS → Docker).
