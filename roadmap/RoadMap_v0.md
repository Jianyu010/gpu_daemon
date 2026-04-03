# tapid Roadmap v0

**tapid** — Topology-flexible Asynchronous Programming Infrastructure on Devices

This document captures the architecture plan for turning the GPU_Daemon demo into a user-facing service library.

---

## Vision

A user imports `tapid` in Python, defines a pipeline of computation stages using pre-compiled function types, and submits it to the runtime — no recompilation required. Due to the absence of `dlopen` on GPUs, the user cannot insert entirely new kernel implementations at runtime, but can freely reorder stages, adjust tiling parameters, and configure event-driven behaviors.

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

rt.update_event("kv_cache_ready", {
    "threshold": 64,
    "reset_policy": "zero",
})

rt.register_event(
    name    = "overload_alert",
    trigger = EventSpec(flag_type="threshold", threshold=0.9),
    action  = ActionSpec(job=FuncType.Rebalance, rank="auto"),
)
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

## Phase 1 — Compile-Time Function Registry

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
    Gemm, LayerNorm, Softmax, Copy, Rebalance
};

__device__ void WorkerDispatch(FuncType ft, Job& job, ExpertHead* eh) {
    switch (ft) {
        case FuncType::Gemm:      gemm_kernel(job, eh);       break;
        case FuncType::LayerNorm: layer_norm_kernel(job, eh);  break;
        case FuncType::Softmax:   softmax_kernel(job, eh);     break;
        case FuncType::Copy:      copy_kernel(job, eh);        break;
        case FuncType::Rebalance: rebalance_kernel(job, eh);   break;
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

## Phase 2 — Pipeline Representation + HostCommandDecoder Daemon

**Goal:** The pipeline (ordered sequence of FuncTypes + per-stage directives) lives in a pinned-mapped buffer that the host can update at runtime without touching the GPU binary.

### New data structures (add to `buffer_types.cuh`)

```cpp
#define MAX_PIPELINE_STAGES 16
#define CMD_QUEUE_DEPTH     32
#define CMD_PAYLOAD_BYTES   128
#define MAX_EVENTS          16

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
        SET_PIPELINE, UPDATE_DIRECTIVE, UPDATE_EVENT, REGISTER_EVENT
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
- `UPDATE_EVENT` → patch an entry in `EventRegistry` (Phase 3)
- `REGISTER_EVENT` → append a new entry to `EventRegistry`
- Issue `__threadfence_system()` after each update so all other blocks observe the new state

### Changes to `DeviceConfig` (`device_config.cuh`)

```cpp
PipelineDescriptor* pipeline;       // pinned-mapped
HostCommandQueue*   hcq;            // pinned-mapped
EventRegistry*      event_registry; // pinned-mapped (Phase 3)
```

### Changes to `JobIssuer` (`scheduler_daemons.cu`)

- Read `pipeline->stages[stage_idx]` to determine `FuncType` and tiling strategy per job
- Set `job.func_type = stage.func` before enqueue
- Handle multi-stage token flow (see architectural decision below)

### Changes to `device_agent.cu`

- Allocate pinned `PipelineDescriptor`, `HostCommandQueue`, `EventRegistry`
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

## Phase 3 — Event System

**Goal:** Named events with threshold-based triggers and action dispatch (issue a job, trigger rebalance, etc.).

### New data structures

```cpp
struct EventSpec {
    enum FlagType : uint8_t { Threshold, RateLimit, Absolute } flag_type;
    float threshold;
    char  reset_policy[16];  // e.g., "zero"
};

struct ActionSpec {
    FuncType func;
    uint32_t rank;  // UINT32_MAX means "auto" (route to hotspot device)
};

struct EventEntry {
    char      name[32];
    EventSpec trigger;
    ActionSpec action;
    bool      active;
};

struct EventRegistry {
    EventEntry entries[MAX_EVENTS];
    atomic<uint32_t, thread_scope_device> n_events;
};
```

### Event monitoring

Two options:
- **Extend `ScoreBoardWatcher`** to check event conditions after each batch completion (simpler)
- **New `EventMonitor` daemon block** (cleaner separation)

When a trigger condition fires:
- Issue a special job with `func_type = action.func` into the appropriate worker queue
- `FuncType::Rebalance` signals `HelpRequester` directly (or posts a synthetic hotspot)
- `rank="auto"` maps to the device identified by `HotSpotIdentifier`

---

## Phase 4 — Python Bindings (`tapid` library)

**Goal:** `DaemonClient` Python class that serializes user commands into `HostCommandQueue`.

### New files

```
python/
  tapid/
    __init__.py
    client.py      — DaemonClient class
    types.py       — FuncType, TilingStrategy, EventSpec, ActionSpec enums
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

    def update_event(self, name: str, params: dict):
        # serialize to HostCommand(UPDATE_EVENT)

    def register_event(self, name: str, trigger: EventSpec, action: ActionSpec):
        # serialize to HostCommand(REGISTER_EVENT)
```

### Host ↔ Python IPC

- **Shared-memory mapped file** — simplest, sufficient for single-process use
- **Unix socket** — upgrade path if multi-process or remote client is needed

---

## Implementation Order

```
Step 1   buffer_types.cuh      Add FuncType to Job; add StageDirective, PipelineDescriptor,
                               HostCommand, HostCommandQueue, EventEntry, EventRegistry
Step 2   func_registry.cuh     New file: FuncType enum, WorkerDispatch, REGISTER_WORKER macro
Step 3   control_registry.cuh  New file: DirectiveType enum, TilingStrategy, REGISTER_CONTROL macro
Step 4   workers.cu            Replace GEMMCompute() with WorkerDispatch(job.func_type, ...)
Step 5   scheduler_daemons.cu  JobIssuer reads pipeline->stages[i]; sets job.func_type per tile
Step 6   device_config.cuh     Add pipeline*, hcq*, event_registry* pointers to DeviceConfig
Step 7   device_agent.cu       Allocate pinned pipeline/hcq/event_registry; add host command thread
Step 8   coordinate_daemons.cu Add HostCommandDecoder block (new Block 6, poll hcq)
Step 9   host_scheduler.cu     Wire HostCommandDecoder host thread into DeviceAgent lifecycle
Step 10  python/tapid/         DaemonClient, enums, ctypes/pybind11 bridge
```

---

## Key Risks & Open Questions

| Question | Recommendation |
|---|---|
| Sequential vs. parallel stages per token | Sequential first — fits existing scoreboard-per-batch model |
| Stage chaining buffer management | Decide before Phase 2: reuse `TokenOutBuffer` as next stage's `TokenInBuffer`, or allocate intermediate buffers |
| FuncTypes to ship compiled-in | Gemm, LayerNorm, Softmax, Copy, Rebalance — covers transformer inference |
| Python ↔ runtime IPC mechanism | Shared-memory mapped file to start; Unix socket for multi-process later |
| `rank="auto"` in ActionSpec | Map to current hotspot device from `HotSpotIdentifier` output |
| HostCommandDecoder block numbering | Renumber PersistentCore workers to start at Block 7 (was Block 6) |
| Thread safety of PipelineDescriptor updates | Version counter + reader checks version before/after read; retry on mismatch |

---

## Invariants to Preserve

- All device state accessed through `__constant__ DeviceConfig d_config` — no kernel arguments
- Pinned-mapped buffers for all host↔GPU shared state
- `thread_scope_system` atomics for cross-device and host-visible flags
- `thread_scope_device` atomics for block-local state
- `__threadfence_system()` before any status publish visible to host or peer GPUs
- P2P writes for GPU↔GPU direct state transitions (avoid host round-trips on critical path)
