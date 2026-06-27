# tapid Roadmap v0

**tapid** — Topology-flexible Asynchronous Programming Infrastructure on Devices

This document captures the architecture plan for turning the GPU_Daemon demo into a user-facing service library.

---

## Vision

A user imports `tapid` in Python, defines a pipeline of computation stages using pre-compiled function types, and submits it to the runtime — no recompilation required. Due to the absence of `dlopen` on GPUs, the user cannot insert entirely new kernel implementations or scheduling logic at runtime. What is tunable without recompilation: stage order, per-stage tiling parameters, and numeric runtime parameters (thresholds, delays, retry limits). Host-side observable + react (Python callbacks on metric thresholds) requires no new GPU code and is entirely host-side logic.

```python
rt = DaemonClient()

rt.set_pipeline("attn_stage", [
    FuncType.Gemm,
    FuncType.LayerNorm,
    FuncType.Softmax,
    FuncType.Copy,
])

rt.update_directive("attn_stage", {
    "tiling":  TilingStrategy.SplitK,
    "tile_mb": 128,
})

rt.update_config("hotspot_sb_threshold", 2)
rt.update_config("nanosleep_poll_delay_ns", 128)
```

For users who want to add new kernel implementations, compile-time registration macros are provided:

```cpp
REGISTER_WORKER(FuncType::Gemm, gemm_kernel);
REGISTER_CONTROL(DirectiveType::BatchGemm, issue_batch_gemm);
```

---

## Current Architecture (as of v0)

The demo has one hardcoded pipeline: `JobIssuer → JobDecoder (2D GEMM tiling) → PersistentCore → GEMMCompute`. Every step is statically compiled. The kernel layout in `omni_entry` is:

```
Block 0   – JobIssuer
Block 1   – ScoreBoardWatcher
Block 2   – HelpRequester
Block 3   – HelpRequestTracker
Block 4   – HelpProvider
Block 5   – HelpGrantTracker
Blocks 6+ – PersistentCore workers (N_WORKERS_PER_DEVICE blocks)
```

Host-to-GPU communication uses pinned-mapped buffers. The `DeviceConfig` `__constant__` struct holds all device-side pointers. The inter-node help system (Requester/Provider/Tracker) handles load rebalancing via P2P expert weight migration triggered by `HostMemcpyInstruction` entries written by the GPU and processed by the host `MemcpyMonitor` thread.

---

## Phase 1 — Compile-Time Function Registry ✅ COMPLETE

**Goal:** Replace the hardcoded `GEMMCompute()` call in `PersistentCore` with a runtime-dispatchable table keyed by `FuncType`.

### Data model changes

Add `FuncType func_type` to the `Job` struct in `buffer_types.cuh`:

```cpp
struct Job {
    // ... existing fields (tile bounds, expert id, ptrs, scoreboard ref) ...
    FuncType func_type;   // <-- new
};
```

### New files

**`include/func_registry.cuh`** — worker-side dispatch:
```cpp
enum class FuncType : uint8_t {
    Gemm, LayerNorm, Softmax, Copy
};

__device__ void WorkerDispatch(FuncType ft, Job& job, ExpertHead* eh) {
    switch (ft) {
        case FuncType::Gemm:      gemm_kernel(job, eh);       break;
        case FuncType::LayerNorm: layer_norm_kernel(job, eh);  break;
        case FuncType::Softmax:   softmax_kernel(job, eh);     break;
        case FuncType::Copy:      copy_kernel(job, eh);        break;
    }
}

// Compile-time registration macro. Adding a new FuncType requires recompilation.
#define REGISTER_WORKER(ft, fn) // expands to a case in WorkerDispatch
```

**`include/control_registry.cuh`** — issuer-side dispatch:
```cpp
enum class DirectiveType : uint8_t { BatchGemm, SplitKGemm, /* ... */ };
enum class TilingStrategy : uint8_t { Standard, SplitK };

__device__ void ControlDispatch(DirectiveType dt, JobState& state) { /* switch */ }

#define REGISTER_CONTROL(dt, fn) // expands to a case in ControlDispatch
```

### File changes

| File | Change |
|---|---|
| `include/workers.cuh` | Replace `GEMMCompute()` call with `WorkerDispatch(job.func_type, job, expert_head)` |
| `workers.cu` | Same — remove direct GEMMCompute invocation |
| `buffer_types.cuh` | Add `FuncType func_type` to `Job` |

### Deliverable
Workers can execute different kernels based on a flag in the Job struct. All kernel implementations are compiled in; the flag selects which one runs.

---

## Phase 2 — Pipeline Representation + HostCommandDecoder Daemon ✅ COMPLETE

**Goal:** The pipeline (ordered sequence of FuncTypes + per-stage directives) lives in a pinned-mapped buffer that the host can update at runtime without touching the GPU binary.

### New data structures (add to `buffer_types.cuh`)

```cpp
#define MAX_PIPELINE_STAGES 16
#define CMD_QUEUE_DEPTH     32
#define CMD_PAYLOAD_BYTES   128

struct StageDirective {
    FuncType        func;
    TilingStrategy  tiling;
    uint32_t        tile_mb, tile_nb, tile_kb;
};

struct PipelineDescriptor {
    uint32_t       n_stages;
    StageDirective stages[MAX_PIPELINE_STAGES];
    atomic<uint32_t, thread_scope_system> version;  // host bumps on each update
};

struct HostCommand {
    enum Type : uint8_t {
        SET_PIPELINE, UPDATE_DIRECTIVE, UPDATE_CONFIG
    } type;
    uint8_t  payload[CMD_PAYLOAD_BYTES];
    atomic<uint32_t, thread_scope_system> ready;  // 0=empty, 1=pending, 2=consumed
};

struct HostCommandQueue {
    HostCommand slots[CMD_QUEUE_DEPTH];
    // SPSC: host is producer, HostCommandDecoder daemon is consumer
};
```

### New daemon: HostCommandDecoder (Block 6)

Shift existing block numbering up by 1 (Blocks 7+ become PersistentCore workers).

Responsibilities:
- Poll `HostCommandQueue` (pinned-mapped, host writes)
- `SET_PIPELINE` → overwrite `PipelineDescriptor`, bump version
- `UPDATE_DIRECTIVE` → patch a specific stage's `StageDirective` in-place
- `UPDATE_CONFIG` → write one field into HBM `RuntimeConfig` (Phase 3 / RuntimeConfig)
- Issue `__threadfence_system()` after pipeline updates; `__threadfence_device()` after config writes

### Changes to `DeviceConfig` (`device_config.cuh`)

```cpp
PipelineDescriptor* pipeline;   // pinned-mapped
HostCommandQueue*   hcq;        // pinned-mapped
RuntimeConfig*      rt_cfg;     // HBM (cudaMalloc); GPU reads tunable params here
```

### Changes to `JobIssuer` (`scheduler_daemons.cu`)

- Read `pipeline->stages[stage_idx]` to determine `FuncType` and tiling strategy per job
- Set `job.func_type = stage.func` before enqueue
- Handle multi-stage token flow (see architectural decision below)

### Changes to `device_agent.cu`

- Allocate pinned `PipelineDescriptor`, `HostCommandQueue`
- `cudaMalloc` `RuntimeConfig`; seed from `config.cuh` defaults
- Add host-side command serialization thread

### Architecture Decision: Stage Chaining

> **Decide this before implementing Phase 2.**

Two options:

**Option A — Sequential per token (recommended to start):**
Token goes through all N stages before the next token enters. Stage N+1's input is stage N's output. Requires `TokenOutBuffer` of stage N to be handed back as `TokenInBuffer` of stage N+1. Scoreboard tracks completion of all stages together.

**Option B — Parallel/pipelined stages:**
Each stage is an independent op on different tokens simultaneously. Higher throughput but requires a DAG of scoreboards and more complex buffer management.

Start with Option A. The scoreboard-per-batch model extends naturally.

---

## Phase 3 — RuntimeConfig ✅ COMPLETE

**Goal:** Move runtime-tunable constants out of `config.cuh` into a HBM-resident
`RuntimeConfig` struct updated via `UPDATE_CONFIG` host commands. GPU hot-path reads
come from HBM (fast); host writes go through the `HostCommandQueue` pinned-mapped
channel and are applied by `HostCommandDecoder` (block 6). No PCIe on the read path.

**GPU limitation note:** All kernel logic is fixed at compile time (no `dlopen`). What
`RuntimeConfig` enables is tuning the *numeric parameters* of existing compiled logic —
thresholds, delays, retry limits — not inserting new logic. Any behavior not present in
the compiled binary requires recompilation.

### New data structures

```cpp
struct RuntimeConfig {
    uint32_t hotspot_sb_threshold;        // was HOTSPOT_SB_THRESHOLD in config.cuh
    uint32_t nanosleep_poll_delay_ns;     // was NANOSLEEP_POLL_DELAY_NS
    uint32_t nanosleep_slot_wait_ns;      // was NANOSLEEP_SLOT_WAIT_NS
    uint32_t provider_idle_retract_iters; // was PROVIDER_IDLE_RETRACT_ITERS
    uint64_t omni_retry_limit;            // was OMNI_RETRY_LIMIT
};

enum class ConfigField : uint32_t {
    HotspotSbThreshold, NanosleepPollDelayNs, NanosleepSlotWaitNs,
    ProviderIdleRetractIters, OmniRetryLimit,
};

struct UpdateConfigPayload { ConfigField field; uint32_t _pad; uint64_t value; };
```

### Data flow

Host calls `update_config(field, value)` → writes `UPDATE_CONFIG` into `HostCommandQueue`
(pinned-mapped) → Block 6 reads command (one PCIe read, rare) → writes to HBM
`RuntimeConfig` → `__threadfence_device()` → ack. All other GPU code reads from HBM.

---

## Phase 4 — Python Bindings (`tapid` library)

**Goal:** `DaemonClient` Python class that serializes user commands into `HostCommandQueue`,
and a host-side metric observation system for observable + react patterns.

### New files

```
python/
  tapid/
    __init__.py
    client.py      — DaemonClient class
    types.py       — FuncType, TilingStrategy, ConfigField enums
    _native.so     — pybind11 or ctypes bridge
```

### `DaemonClient` sketch

```python
class DaemonClient:
    def __init__(self):
        self._lib = ctypes.CDLL("libtapid.so")
        self._handle = self._lib.tapid_connect()

    def set_pipeline(self, name: str, funcs: list[FuncType]):
        # serialize to HostCommand(SET_PIPELINE), write to shared queue

    def update_directive(self, stage: str, params: dict):
        # serialize to HostCommand(UPDATE_DIRECTIVE)

    def update_config(self, field: str | ConfigField, value: int):
        # serialize to HostCommand(UPDATE_CONFIG)

    def on_metric(self, metric: str, callback):
        # register host-side Python callback; host monitor thread evaluates
        # pinned-mapped metric projections and invokes callback when threshold crossed
        # (entirely host-side; no GPU code change required)
```

### Host-Side Observable + React

GPU daemons project key metrics into pinned-mapped memory (n_active_workers,
scoreboard occupancy, queue depths, etc.). The host monitor thread reads these values at
HOST_MONITOR_SLEEP_MS cadence. `on_metric` registers a Python callback against a
metric name + threshold; the monitor thread invokes it when the condition is met.

This is entirely host-side logic. No new GPU code or HostCommandQueue roundtrip is
required. The GPU's behavior does not change — only the host's reaction does.

### Host ↔ Python IPC

- **Shared-memory mapped file** — simplest, sufficient for single-process use
- **Unix socket** — upgrade path if multi-process or remote client is needed

---

## Phase 5 — Distributed Transport Layer (RDMA / NVSHMEM)

**Goal:** Extend the coordination system across node boundaries for distributed/serverless deployment.
Workers that cannot reach remote state via SM escalate to a `NetworkProxyDaemon` block; the host
`NetworkDaemon` thread executes the operation via UCX/RDMA. NVSHMEM is the fast path for
control-plane signals; host-relay is the data path for large weight migration.

### The Escalation Ladder (central invariant)

Every cross-device operation picks the cheapest transport that is topologically reachable:

```
SM  →  P2P atomic (intra-node NVLink)  →  NVSHMEM (cross-node GPU-initiated)  →  NetworkProxy host relay
```

Adding a new transport = adding a new `TransportStrategy` case. Nothing else changes.

### 5a — Transport Abstraction Layer (TAL)

New file: `include/transport.cuh`

```cpp
enum class TransportStrategy : uint8_t {
    P2P_ATOMIC,   // intra-node NVLink — direct pointer r/w (current behavior)
    NVSHMEM,      // cross-node GPU-initiated symmetric memory
    HOST_RELAY,   // cross-node host-daemon-mediated (UCX/RDMA)
};

struct NodePeerInfo {
    uint32_t         global_rank;       // NVSHMEM PE or UCX endpoint index
    TransportStrategy strategy;
    bool             alive;             // updated by HeartBeat
};

struct NodeTopology {
    uint32_t    local_device_id;
    uint32_t    n_peers;
    NodePeerInfo peers[MAX_CLUSTER_NODES];
};
```

Add `NodeTopology* topology` to `DeviceConfig`.

`HelpProvider` and `HelpRequester` call `TAL_ScanHelpRequestQueue(peer_id)` before any
cross-device operation. The `strategy` field drives dispatch:

```cpp
__device__ void TAL_ScanHelpRequestQueue(int peer_id, HelpRequestQueue* out) {
    NodePeerInfo& p = d_config.topology->peers[peer_id];
    if (p.strategy == TransportStrategy::P2P_ATOMIC) {
        *out = *d_config.peer_hrq[peer_id];                         // existing path
    } else if (p.strategy == TransportStrategy::NVSHMEM) {
        nvshmem_getmem(out, sym_hrq_addr, sizeof(HelpRequestQueue), p.global_rank);
    } else {
        CrossNodeCmd_PostFetch(peer_id, CMD_FETCH_HRQ);             // escalate to NetworkProxy
        // spin-wait on CrossNodeResponseQueue slot
    }
}
```

### 5b — NVSHMEM Integration

**Control-plane only** — state machine CAS transitions, heartbeat signals, small metadata.
Do not route weight tensors through NVSHMEM; use host-relay for those.

Changes:
- Allocate `HelpRequestQueue` and `HeartBeatSlot` as NVSHMEM symmetric memory
  (`nvshmem_malloc`) so all PEs can address them.
- Replace P2P CAS in `HelpProvider` with `nvshmem_uint32_atomic_compare_swap(..., pe)` when
  `strategy == NVSHMEM`.
- Use `nvshmemx_putmem_on_stream` for small metadata pushes.

> **Correctness note:** Do NOT mix NVSHMEM atomics with CUDA `thread_scope_system` atomics on
> the same address across nodes. Symmetric NVSHMEM addresses must be accessed exclusively through
> NVSHMEM primitives for cross-PE operations.

`DeviceConfig` additions:
```cpp
HelpRequestQueue* sym_hrq;    // nvshmem_malloc'd — symmetric address
HeartBeatSlot*    sym_hb;     // per-device heartbeat slot, symmetric
```

### 5c — NetworkProxyDaemon (new Block 7)

GPU block that proxies "SM cannot reach this" operations to the host `NetworkDaemon` thread.
Mirrors the existing `MemcpyMonitor` pattern: GPU writes command, host executes, GPU polls done.

```cpp
struct CrossNodeCommand {
    enum Type : uint8_t {
        FETCH_HRQ,      // fetch remote HelpRequestQueue state
        POST_HELPGRANT, // write HelpGrant CAS to remote node
        MIGRATE_WEIGHT, // trigger inter-node weight DMA (GPUDirect RDMA)
        CLUSTER_UPDATE, // join/leave event — update NodeTopology
    } type;
    uint32_t  target_rank;
    uint8_t   payload[XNODE_CMD_PAYLOAD_BYTES];
    atomic<uint32_t, thread_scope_system> state; // EMPTY → PENDING → DONE
};

struct CrossNodeCommandQueue {
    CrossNodeCommand slots[XNODE_CMD_QUEUE_DEPTH];
};
```

**GPU side (NetworkProxyDaemon block):** polls `CrossNodeCommandQueue` (pinned-mapped), classifies
and forwards commands; writes results back via `CrossNodeResponseQueue` (pinned-mapped).

**Host side (NetworkDaemon thread, per-node):**
- `FETCH_HRQ` → `ucx_get` / RDMA read from remote pinned buffer
- `MIGRATE_WEIGHT` → GPUDirect RDMA write (large tensor, async); fall back to host-bounce if
  `nvidia_peermem` + RDMA-capable NIC not available
- `CLUSTER_UPDATE` → UCX AM broadcast to all live peers
- Sets `state = DONE` when complete

### 5d — HeartBeat + ClusterRegistry

Extend `ScoreBoardWatcher` (Block 1) to also post heartbeat, or promote to a dedicated block.

```cpp
struct HeartBeatSlot {
    atomic<uint64_t, thread_scope_system> last_tick;  // host wall-clock (not GPU clock64 — not synchronized across nodes)
    uint32_t  node_id;
};

struct ClusterRegistry {
    HeartBeatSlot slots[MAX_CLUSTER_NODES];
    atomic<uint32_t, thread_scope_system> n_live;
};
```

- Every `HEARTBEAT_INTERVAL_MS`, Block 1 writes to `sym_hb[local_pe]` via `nvshmem_put` to all PEs.
- `HelpProvider` checks `topology->peers[i].alive` before scanning any peer's HRQ.
- Host `NetworkDaemon` monitors timeouts; posts `CMD_CLUSTER_UPDATE` when a node goes silent.
- `NetworkProxyDaemon` (Block 7) applies the update: marks `alive = false`, removes from routing.

**Abort path (critical for serverless churn):** `HelpGrantTracker` must check `alive` before
calling `SwapStateActivator`. A migration fulfilled to a dead node leaves a stale `ExpertRouterMap`
entry routing tokens into the void.

### Updated Block Layout (Phase 5)

```
Block 0   – JobIssuer
Block 1   – ScoreBoardWatcher / HeartBeatDaemon (extended)
Block 2   – HelpRequester          (TAL-aware)
Block 3   – HelpRequestTracker     (TAL-aware)
Block 4   – HelpProvider           (TAL-aware)
Block 5   – HelpGrantTracker       (TAL-aware, abort path checks alive flag)
Block 6   – HostCommandDecoder     (Phase 2)
Block 7   – NetworkProxyDaemon     (Phase 5, NEW)
Blocks 8+ – PersistentCore workers
```

---

## Implementation Order

```
Step 1   buffer_types.cuh      Add FuncType to Job; add StageDirective, PipelineDescriptor,
                               HostCommand, HostCommandQueue
Step 2   func_registry.cuh     New file: FuncType enum, WorkerDispatch, REGISTER_WORKER macro
Step 3   control_registry.cuh  New file: DirectiveType enum, TilingStrategy, REGISTER_CONTROL macro
Step 4   workers.cu            Replace GEMMCompute() with WorkerDispatch(job.func_type, ...)
Step 5   scheduler_daemons.cu  JobIssuer reads pipeline->stages[i]; sets job.func_type per tile
Step 6   device_config.cuh     Add pipeline*, hcq* pointers; add RuntimeConfig* rt_cfg
Step 7   device_agent.cu       Allocate pinned pipeline/hcq; cudaMalloc RuntimeConfig; seed defaults;
                               add host command thread
Step 8   coordinate_daemons.cu Add HostCommandDecoder block (new Block 6, poll hcq);
                               ApplySetPipeline, ApplyUpdateDirective, ApplyUpdateConfig
Step 9   host_scheduler.cu     Wire HostCommandDecoder host thread; add update_config() API
Step 10  scheduler_daemons.cu  Migrate HOTSPOT_SB_THRESHOLD, NANOSLEEP_*, OMNI_RETRY_LIMIT,
                               PROVIDER_IDLE_RETRACT_ITERS reads to d_config.rt_cfg->field
Step 11  python/tapid/         DaemonClient, enums, ctypes/pybind11 bridge; on_metric host-side
                               observable + react system
Step 11  include/transport.cuh New file: TransportStrategy, NodePeerInfo, NodeTopology
Step 12  buffer_types.cuh      Add CrossNodeCommand, CrossNodeCommandQueue/ResponseQueue,
                               HeartBeatSlot, ClusterRegistry
Step 13  device_config.cuh     Add topology*, xnode_cmd_q*, xnode_resp_q*, cluster_registry*
Step 14  coordinate_daemons.cu Wrap HelpProvider/Requester cross-device ops with TAL_* calls
Step 15  coordinate_daemons.cu Add NetworkProxyDaemon block (Block 7)
Step 16  device_agent.cu       nvshmem_init; nvshmem_malloc for sym_hrq, sym_hb
Step 17  host_scheduler.cu     Add NetworkDaemon thread (UCX init, poll CrossNodeCommandQueue)
Step 18  scheduler_daemons.cu  Extend ScoreBoardWatcher to post heartbeat via nvshmem_put
Step 19  host_scheduler.cu     HeartBeat timeout monitor; post CMD_CLUSTER_UPDATE on silence
Step 20  coordinate_daemons.cu HelpGrantTracker abort path: check alive before SwapStateActivator
```

---

## Key Risks & Open Questions

| Question | Recommendation |
|---|---|
| Sequential vs. parallel stages per token | Sequential first — fits existing scoreboard-per-batch model |
| Stage chaining buffer management | Decide before Phase 2: reuse `TokenOutBuffer` as next stage's `TokenInBuffer`, or allocate intermediate buffers |
| FuncTypes to ship compiled-in | Gemm, LayerNorm, Softmax, Copy — covers transformer inference |
| Python ↔ runtime IPC mechanism | Shared-memory mapped file to start; Unix socket for multi-process later |
| HostCommandDecoder block numbering | Renumber PersistentCore workers to start at Block 7 (was Block 6); Phase 5 pushes to Block 8 |
| RuntimeConfig HBM vs pinned-mapped | HBM (cudaMalloc): GPU hot path reads at HBM bandwidth. Pinned-mapped would cost ~2-3 µs per access across PCIe — unacceptable for nanosleep delay params read in tight loops |
| Host-side metric observation cadence | HOST_MONITOR_SLEEP_MS (1 ms default, runtime-tunable); on_metric callbacks fire on the host monitor thread, not GPU |
| Thread safety of PipelineDescriptor updates | Version counter + reader checks version before/after read; retry on mismatch |
| NVSHMEM symmetric memory vs. pinned-mapped for HRQ | NVSHMEM for cross-node; keep pinned-mapped for intra-node (avoid NVSHMEM overhead on fast path) |
| UCX vs. MPI for host-relay transport | UCX — lower latency, no collective overhead, integrates cleanly with RDMA stacks |
| GPUDirect RDMA for weight migration | Requires `nvidia_peermem` driver + RDMA-capable NIC; fall back to host-bounce buffer if unavailable |
| Heartbeat clock source | Use host wall-clock for inter-node heartbeats; `clock64()` is not synchronized across nodes |
| NVSHMEM PE numbering vs. CUDA device IDs | Keep a `global_rank → local_device_id` mapping in `NodeTopology`; never conflate them |
| Serverless node churn during active weight migration | `HelpGrantTracker` must abort in-flight grants if target node goes dead (check `alive` before `SwapStateActivator`) |

---

## Invariants to Preserve

- All device state accessed through `__constant__ DeviceConfig d_config` — no kernel arguments
- Pinned-mapped buffers for all host↔GPU shared state
- `thread_scope_system` atomics for cross-device and host-visible flags
- `thread_scope_device` atomics for block-local state
- `__threadfence_system()` before any status publish visible to host or peer GPUs
- P2P writes for GPU↔GPU direct state transitions (avoid host round-trips on critical path)
- NVSHMEM atomics exclusively on symmetric addresses for cross-PE operations — never mix with CUDA `thread_scope_system` CAS on the same address across nodes
- TAL transport selection is read-only from the GPU; only host `NetworkDaemon` mutates `NodeTopology` (via `CMD_CLUSTER_UPDATE` → `NetworkProxyDaemon`)
