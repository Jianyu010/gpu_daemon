# tapid Architecture

**tapid** — Topology-flexible Asynchronous Programming Infrastructure on Devices

This document is the canonical design reference for the tapid system. It describes the
permanent architectural choices that govern all implementation phases. Treat it as
immutable: update only when a foundational design decision changes, not when a phase
adds new features on top of an existing layer.

---

## Overview

tapid is a runtime execution system for LLM inference on multi-GPU clusters. The goal is
to run a full transformer forward pass as a continuously-running service across N GPUs —
with no kernel relaunches between batches, no host-initiated scheduling per token, and
no recompilation required when the user changes the pipeline shape or tuning parameters.

The system is structured around a **Mega-Kernel** on each GPU, coordinated by a
lightweight **Host Process** through shared pinned-mapped memory. GPUs communicate
directly with each other via P2P atomics, escalating to host-mediated transport only
when data crosses NVLink topology boundaries.

---

## Core Design Philosophy

### 1. The Mega-Kernel Model

Every XPU runs a single persistent CUDA kernel (`omni_entry`) that launches at startup
and never exits. The traditional model — one kernel launch per operation — is replaced by
an internal block dispatch model:

- The kernel is launched with enough blocks to cover all daemons + all workers.
- Each block checks `blockIdx.x` at entry and branches into its assigned role.
- Roles never change at runtime. Each block is permanently specialized.

This eliminates kernel launch overhead entirely. Scheduling becomes a matter of updating
shared memory state, not launching new GPU work.

```
cudaLaunchCooperativeKernel(omni_entry, N_DAEMONS + N_WORKERS, THREADS_PER_BLOCK, ...)
                                │
                    ┌───────────┴──────────┐
                    │  blockIdx.x dispatch  │
                    └───────────────────────┘
                   /            |            \
           daemon blocks   more daemons   worker blocks
           (scheduling,    (coordination)  (compute)
            tracking)
```

No `dlopen`. No dynamic kernel registration at runtime. All kernel implementations are
compiled in; the dispatch table (`WorkerDispatch`, `ControlDispatch`) selects which one
runs based on job metadata.

**GPU runtime limitation:** Because GPUs have no `dlopen`, new kernel implementations
require recompilation. What is tunable at runtime without recompilation: pipeline stage
order, per-stage tiling parameters (Phase 3), and numeric thresholds/delays (Phase 4
RuntimeConfig). Any logic not encoded in the compiled binary cannot be added at runtime.
Host-side observable + react (Python callbacks on metric thresholds) lives entirely on
the host and is documented in Phase 5.

---

### 2. Daemon-Worker Separation

Blocks are partitioned into two categories with no overlap:

**Daemon blocks** handle scheduling, completion tracking, and cross-device coordination.
They never touch the compute data directly. They manipulate state machines, enqueue jobs,
and react to state transitions.

**Worker blocks** dequeue one job at a time, execute the kernel specified by
`job.func_type`, and atomically increment the completion counter. They never communicate
with other workers or with daemons — only through the ScoreBoard and JobQueue.

This separation means:
- Compute throughput never stalls waiting for coordination logic.
- Coordination logic never starves because workers are running long jobs.
- Adding a new kernel type touches only the worker dispatch table, not the daemon logic.

---

### 3. MDMP: Multi-Daemon, Multi-Pipeline

Multiple daemon blocks run concurrently and independently within the same kernel launch.
Each daemon owns one concern:

| Block | Daemon | Concern |
|-------|--------|---------|
| 0 | JobIssuer | Tile decomposition; job enqueue per token batch |
| 1 | ScoreBoardWatcher | Completion detection; buffer recycling; input zeroing |
| 2 | HelpRequester | Hotspot detection; cross-device help request posting |
| 3 | HelpRequestTracker | Request state machine advancement |
| 4 | HelpProvider | Idle detection; help grant claiming |
| 5 | HelpGrantTracker | Weight migration; grant lifecycle management |

No daemon calls another daemon's function. They communicate only through shared data
structures (JobQueues, ScoreBoards, HelpRequestQueues, HelpGrantLists) in pinned-mapped
memory. This makes each daemon independently testable and replaceable.

Worker blocks (6 through 6+N-1) each run an independent dequeue-compute-complete loop.
There is no work-stealing or inter-worker communication; each worker has its own dedicated
`JobQueue`.

The result is a permanently parallel execution model: scheduling, tracking, coordination,
and computation all proceed simultaneously without any barrier synchronizing them.

---

### 4. Pinned-Mapped State Machine Communication

All host↔XPU and XPU↔XPU (via host) communication uses a single mechanism:
**pinned-mapped buffers with atomic state transitions**.

A pinned-mapped buffer is a host allocation (`cudaHostAlloc` with `cudaHostAllocMapped`)
that is directly addressable from both CPU and GPU without explicit `cudaMemcpy`. Under
CUDA Unified Virtual Addressing (UVA), the device pointer is identical across all GPUs.

Every shared data structure is a state machine:
- A `status` or `state` field is the transition variable.
- Transitions use `compare_exchange_strong` (`cuda::atomic`, `thread_scope_system`).
- Writers call `__threadfence_system()` before publishing a status change to guarantee
  all field writes are visible before the status is observed by readers on any device.
- Readers spin-poll on the status field with `__nanosleep` yielding between iterations.

```
Producer                          Shared Buffer                       Consumer
─────────                         ─────────────                       ────────
write all fields
__threadfence_system()
status.store(READY, release) ──► status.load(acquire)  ──► observe READY
                                                              read fields
```

This pattern is used for:
- `TokenInBuffer` / `TokenOutBuffer` — host↔XPU token data flow
- `JobQueue` / `Slot` — JobIssuer→Worker per-tile job delivery
- `ScoreBoard` — JobIssuer→ScoreBoardWatcher batch tracking
- `HelpRequestQueue` — HelpRequester→HelpProvider cross-device coordination
- `HelpGrantList` — HelpProvider→HelpGrantTracker grant lifecycle
- `SwapExpertMap` — expert weight migration slot tracking
- `HostMemcpyQueue` — HelpGrantTracker→MemcpyMonitor weight copy requests
- `HostDrainSignal` — HelpGrantTracker→DrainTokenQueue drain handshake

---

### 5. P2P Direct XPU-XPU Coordination

Within a node (GPUs connected via NVLink), XPUs coordinate directly without host
involvement on the control plane:

- **`HelpRequestSeeker`** reads peer `HelpRequestQueue` buffers via P2P pointer reads.
  The queue is a pinned-mapped buffer; under UVA, all GPUs can address it directly.
- **`HelpGrantPoster`** CAS-writes into the requester's `HelpRequest` slot via P2P.
- **`HelpGrantTracker`** P2P-writes `HR_CANCELED` into the requester's slot to signal
  retraction completion.

Only the **data plane** (expert weight tensor transfer, O(GB)) escalates to host-mediated
copy via `HostMemcpyQueue` → `MemcpyMonitor` → `cudaMemcpyPeerAsync`. The reason is
that streaming large tensors through SM (shared memory pipes) would occupy compute
bandwidth needed for inference.

The control/data plane split:
```
Control plane  (O(bytes))  ─►  P2P atomic reads/writes  (GPU-direct, no host)
Data plane     (O(GB))     ─►  HostMemcpyQueue → cudaMemcpyPeerAsync (host relay)
```

---

### 6. Compile-Time Registry, Runtime Flexibility

Because GPUs have no `dlopen`, new kernel implementations require recompilation. tapid
accepts this constraint and provides clean registration macros:

```cpp
REGISTER_WORKER(FuncType::MyKernel, my_kernel_function);   // adds case to WorkerDispatch
REGISTER_CONTROL(DirectiveType::MySplit, my_tile_splitter); // adds case to ControlDispatch
```

What does *not* require recompilation:
- The order of kernels in a pipeline (Phase 3: `PipelineDescriptor`)
- Per-stage tiling parameters (Phase 3: `StageDirective`)
- Tunable runtime parameters: thresholds, polling delays, retry limits (Phase 4: `RuntimeConfig`)
- Adding or removing experts at runtime

Runtime flexibility lives in the **pipeline descriptor** (Phase 3, pinned-mapped) and
**RuntimeConfig** (Phase 4, HBM-resident). The `HostCommandDecoder` daemon (Phase 3)
processes `UPDATE_CONFIG` commands from the host and writes new values into the HBM
`RuntimeConfig` struct. All other GPU code reads `RuntimeConfig` from HBM — no PCIe
crossing on the hot path.

---

## System Architecture

### Block Layout (Single Device)

```
┌─────────────────────────────────────────────────────────────────┐
│                 omni_entry  (one launch, persistent)            │
├────────────────────────────┬────────────────────────────────────┤
│    SCHEDULER DAEMONS       │       COORDINATION DAEMONS         │
│                            │                                    │
│  Block 0    Block 1        │  Block 2  Block 3  Block 4  Block 5│
│  ┌────────┐ ┌────────────┐ │  ┌──────┐ ┌──────┐ ┌──────┐ ┌────┐│
│  │Job-    │ │ScoreBoard  │ │  │Help  │ │Help  │ │Help  │ │Help││
│  │Issuer  │ │Watcher     │ │  │Req-  │ │Req-  │ │Prov- │ │Grnt││
│  │        │ │+Buffer-    │ │  │uester│ │Trkr  │ │ider  │ │Trkr││
│  └────────┘ │Cleaner     │ │  └──────┘ └──────┘ └──────┘ └────┘│
│             └────────────┘ │                                    │
│                            │  (Phase 3 adds: HostCmdDecoder)    │
│                            │  (Phase 6 adds: NetworkProxy)      │
├────────────────────────────┴────────────────────────────────────┤
│                       WORKER BLOCKS                             │
│  Block 6    Block 7    Block 8    ...    Block 6+N-1            │
│  ┌────────┐ ┌────────┐ ┌────────┐       ┌──────────┐           │
│  │Worker 0│ │Worker 1│ │Worker 2│  ...  │Worker N-1│           │
│  │JobQueue│ │JobQueue│ │JobQueue│       │JobQueue  │           │
│  └────────┘ └────────┘ └────────┘       └──────────┘           │
└─────────────────────────────────────────────────────────────────┘
```

### Multi-Device System Architecture

```
HOST PROCESS
┌──────────────────────────────────────────────────────────────────────┐
│  HostScheduler                                                        │
│                                                                       │
│  ┌────────────┐    ┌─────────────────────────────────────────────┐   │
│  │ DataFeeder │    │ DeviceAgent[0]          DeviceAgent[1] ...   │   │
│  │ (thread)   │    │ ┌──────┐ ┌───────┐     ┌──────┐ ┌───────┐  │   │
│  │            │    │ │MoveIn│ │MoveOut│     │MoveIn│ │MoveOut│  │   │
│  │ ExpertRtr  │    │ └──────┘ └───────┘     └──────┘ └───────┘  │   │
│  │ Map lookup │    │ ┌───────────────────┐   ┌───────────────┐   │   │
│  └────────────┘    │ │  MemcpyMonitor    │   │ MemcpyMonitor │   │   │
│                    │ └───────────────────┘   └───────────────┘   │   │
│                    └─────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────────────────┬─┘
                     │ Pinned-Mapped (UVA)                           │
          ┌──────────▼──────────┐                   ┌───────────────▼──┐
          │     GPU 0           │◄── P2P atomics ──►│     GPU 1        │
          │  Mega-Kernel        │                   │  Mega-Kernel      │
          └─────────────────────┘                   └──────────────────┘
```

### Token Processing Pipeline (End-to-End)

```
HOST                          SHARED STATE                    XPU MEGA-KERNEL
────                          ────────────                    ───────────────

DataFeeder
  │ consults ExpertRouterMap
  │ picks target device
  │ memcpy to TokenInBuffer[i]
  └─────────────────────────► TokenInBuffer[i]
                               status: B_STALED → B_READY
                                                              JobIssuer (Block 0)
                                                                polls B_READY
                                                                B_READY → B_INUSE
                                                                fetch TokenOutBuffer (B_CLEANED → B_FILLING)
                                                                fetch ScoreBoard (in_use=0 → 1)
                                                                decompose matrix into tiles
                                                                set job.func_type from buffer
                                                                ControlDispatch sets tile bounds
                                                                enqueue Job into JobQueue[tile%N]
                                                                B_INUSE → B_STALED

                                                              Worker[k] (Block 6+k)
                                                                dequeue Job from JobQueue[k]
                                                                WorkerDispatch(job.func_type, ...)
                                                                n_jobs_finished.fetch_add(1)

                                                              ScoreBoardWatcher (Block 1)
                                                                polls all ScoreBoards
                                                                when n_finished == n_expected:
                                                                  output.status: B_FILLING → B_READY
                                                                  BufferCleaner zeros input matrix
                                                                  input.status: B_STALED → B_CLEANED
                                                                  reset ScoreBoard (in_use → 0)

MoveOut
  polls TokenOutBuffer B_READY ◄──── TokenOutBuffer[i]
  reads result                        status: B_FILLING → B_READY
  B_READY → B_STALED

MoveIn (feeds next token)             TokenInBuffer[i]
  sees B_CLEANED                ◄──── status: B_STALED → B_CLEANED
  writes new data
  B_CLEANED → B_READY
```

---

## State Machine Designs

### Token Buffer State Machine

```
                  ┌──── DataFeeder writes new data ────┐
                  │                                     │
B_CLEANED ────────┘                              B_STALED
    ▲                                                │
    │                                                │ JobIssuer picks up
  SBWatcher zeros                                    │
  input matrix                                       ▼
    │                                            B_INUSE
    │                                                │
    │                                                │ JobIssuer done issuing
    └──────────────────────────────────── B_STALED ──┘
                                              │
                                    (tracked by SBWatcher;
                                     cleaned after all jobs finish)

OutputBuffer path:
B_CLEANED → B_FILLING (JobIssuer claims it)
B_FILLING → B_READY   (SBWatcher after all jobs complete)
B_READY   → B_STALED  (MoveOut reads result)
B_STALED  → B_CLEANED (not currently used; recycled via SBWatcher path)
```

### Help Request State Machine (HelpRequestQueue)

```
HR_EMPTY
   │ HelpRequester: HotSpot detected, CAS tail to post
   ▼
HR_PENDING
   │ HelpProvider: CAS HR_PENDING → HR_CLAIMED (one provider wins)
   ▼
HR_CLAIMED
   │ HelpRequestTracker: calls HelpGrantPermitter
   │ → CAS grant.status HG_PENDING → HG_GRANTED
   ▼
HR_GRANTED
   │ (weight transfer in progress via HostMemcpyQueue)
   │ HelpGrantTracker: SwapStateActivator sets HR_FULFILLED
   ▼
HR_FULFILLED ──[hotspot gone, threshold drops]──► HR_STALED
   │                                                 │
   │                                    HelpGrantTracker: HG_ACTIVE → HG_REVOKED
   │                                    drain jobs, P2P-write HR_CANCELED
   │                                                 │
   └──[provider self-retract or abort]──────────────►▼
                                               HR_CANCELED
                                                    │ HelpRequestTracker: HelpRequestCleaner
                                                    ▼
                                               HR_EMPTY
```

### Help Grant State Machine (HelpGrantList)

```
HG_EMPTY
   │ HelpGrantPoster: allocate swap slot, fill fields, publish
   ▼
HG_PENDING ──[provider gets busy before requester confirms]──► HG_ABORTED
   │                                                                │ HelpAbortHandler
   │ HelpGrantPermitter: CAS HG_PENDING → HG_GRANTED               │ swap → SE_EMPTY
   ▼                                                                │ req → HR_CANCELED
HG_GRANTED ──[provider gets busy after requester confirms]──► HG_ABORTED (same path)
   │
   │ HelpGrantTracker: TriggerHostMemcpy (blocking wait)
   │ HostMemcpyQueue → MemcpyMonitor → cudaMemcpyPeerAsync
   │ SwapStateActivator: swap → SE_ACTIVE, update router map
   ▼
HG_ACTIVE ──[requester revokes (hotspot gone)]──► HG_REVOKED
   │       └──[provider idle timeout self-revoke]──► HG_REVOKED
   │
   │ HelpGrantTracker HG_REVOKED path:
   │   1. clear router map
   │   2. signal HostDrainSignal, wait for host ACK
   │   3. JobDrainer: wait n_act_job == 0
   │   4. P2P-write HR_CANCELED to requester
   │   5. free swap slot (SE_ACTIVE → SE_EMPTY)
   │   6. reset drain signal
   ▼
HG_EMPTY
```

---

## Cross-Device Coordination

### Expert Load Balancing

The system implements a **demand-driven expert weight migration** protocol. An expert's
weight tensor normally lives on its home device. When that device becomes a hotspot
(pending batches exceed `HOTSPOT_SB_THRESHOLD`), it borrows compute from an idle device:

1. **Requester** detects hotspot via scoreboard scan → posts `HR_PENDING` to own HRQ.
2. **Provider** detects idle state → scans all peer HRQs → CAS to claim a request.
3. Provider allocates a swap slot, posts `HG_PENDING` → triggers host weight copy.
4. After copy, provider activates swap slot, updates `ExpertRouterMap`.
5. `DataFeeder` now splits incoming tokens between home and provider devices.
6. When hotspot clears, requester revokes → provider drains, cleans, releases.

Design invariants:
- Only the **home device** posts help requests (it has the source weight tensor).
- Only the **provider** updates the router map (after weights are confirmed present).
- No GPU ever routes tokens to a device before that device has the weights ready.

### ExpertRouterMap

A pinned-mapped 2D array (`expert_id × device_id → 0|1`) visible to both host and all
GPUs. The host `DataFeeder` reads it to decide which device to send each token batch.
Provider GPUs write to it (their column only) via P2P. No host involvement in
inter-device expert routing decisions after initial setup.

---

## Future: Distributed Transport (Phase 6)

For multi-node deployments, the P2P atomic model must escalate to NVSHMEM or host-relay
when peers are not NVLink-reachable. The **Transport Abstraction Layer (TAL)** wraps all
cross-device state accesses behind a strategy selection:

```
Intra-node NVLink  →  P2P atomic (current)
Cross-node GPU     →  NVSHMEM symmetric memory (control plane only)
Cross-node data    →  Host NetworkDaemon + UCX/RDMA (data plane)
```

TAL selection is determined at startup from `NodeTopology` (populated by host) and is
read-only from the GPU during operation. Only the host `NetworkDaemon` mutates topology
(via `NetworkProxyDaemon` command queue) in response to cluster join/leave events.

See `doc/phase6_distributed/` for the complete design.

---

## Vision: tapid Python Interface

The end-state for users:

```python
rt = DaemonClient()

# Set pipeline: which kernels run, in which order
rt.set_pipeline("attn_stage", [FuncType.Gemm, FuncType.LayerNorm, FuncType.Softmax])

# Tune tiling parameters without recompiling
rt.update_directive("attn_stage", {"tiling": TilingStrategy.SplitK, "tile_mb": 128})

# Tune runtime parameters: thresholds, polling delays, retry limits
rt.update_config("hotspot_sb_threshold", 2)
rt.update_config("nanosleep_poll_delay_ns", 128)

# Observe metrics and react in Python (host-side; no GPU logic change required)
rt.on_metric("n_active_workers", lambda v: print(f"workers busy: {v}") if v > 80 else None)
```

`set_pipeline`, `update_directive`, and `update_config` serialize to `HostCommand`
entries in a pinned-mapped `HostCommandQueue`. The `HostCommandDecoder` daemon (Phase 3)
polls this queue and applies updates atomically. No GPU binary is touched. No kernel is
relaunched.

`on_metric` registers a Python callback on the host — the host monitor thread reads
pinned-mapped metric projections and invokes callbacks. This is entirely host-side logic;
no new GPU code is required. See Phase 5.

---

## Core Invariants

These invariants must be preserved across all implementation phases:

1. **Single `__constant__` access**: All device state accessed through
   `__constant__ DeviceConfig d_config`. No kernel arguments for shared pointers.

2. **Pinned-mapped for all shared state**: Host↔GPU and GPU↔GPU (via host) coordination
   uses only `cudaHostAllocMapped` buffers. No on-device `cudaMalloc` for state
   machines that the host must observe.

3. **`thread_scope_system` for cross-boundary atomics**: Any atomic on a pinned-mapped
   buffer visible to host or peer GPUs must use `cuda::thread_scope_system`.
   Intra-device (block-local) state uses `cuda::thread_scope_device`.

4. **`__threadfence_system()` before status publish**: Every state transition that must
   be observable from outside the current device calls `__threadfence_system()` before
   the release store.

5. **P2P writes for GPU↔GPU control**: Cross-device control-plane transitions (CAS on
   peer HRQ/HGL slots) go direct via P2P. No host round-trip on the critical path.

6. **Router map updated only after weights land**: `ExpertRouterMap` is written by the
   provider only after `SwapStateActivator` confirms the weight tensor is in place.
   DataFeeder routing and weight availability are always in sync.

7. **NVSHMEM atomics exclusively on symmetric addresses** (Phase 6): Never mix NVSHMEM
   atomics with CUDA `thread_scope_system` CAS on the same address across nodes.

8. **TAL transport selection is host-only-mutable** (Phase 6): GPU daemons read
   `NodeTopology` but only `NetworkProxyDaemon` applies host-issued topology updates.
   GPU never self-modifies the topology.
