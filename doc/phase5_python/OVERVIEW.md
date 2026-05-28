# Phase 5 — Python tapid Bindings

## Goal

`DaemonClient` — a Python class that provides the full user-facing API. Users import
`tapid`, instantiate a client, and call `set_pipeline`, `update_directive`,
`update_config`, and `on_metric` without touching C++. Control-plane calls serialize
into `HostCommand` entries delivered to `HostCommandQueue`. Metric observation calls
register host-side Python callbacks that fire when pinned-mapped metric projections
cross user-defined thresholds.

## Status: NOT STARTED

---

## GPU Runtime Limitation (reiterated for Python users)

All GPU kernel logic is fixed at compile time — no `dlopen`. Python cannot inject new
kernel implementations or scheduling logic into the running GPU binary. What the Python
API can do:

- **Reorder or replace pipeline stages** (`set_pipeline`, `update_directive`) — changes
  which pre-compiled kernels run and in which order
- **Tune numeric parameters** (`update_config`) — changes thresholds, delays, retry
  limits in the HBM-resident `RuntimeConfig` struct
- **Observe metrics and react in Python** (`on_metric`) — entirely host-side; the host
  monitor thread reads pinned-mapped metric projections and invokes Python callbacks

`on_metric` does NOT change GPU behavior. It only changes what the *host* does in
response to observed GPU state.

---

## User API (Target)

```python
import tapid
from tapid import DaemonClient, FuncType, TilingStrategy, ConfigField

rt = DaemonClient()

# Control pipeline shape — no recompilation needed
rt.set_pipeline("attn_stage", [
    FuncType.Gemm,
    FuncType.LayerNorm,
    FuncType.Softmax,
])

rt.update_directive("attn_stage", {
    "tiling":  TilingStrategy.SplitK,
    "tile_mb": 128,
    "tile_nb": 64,
})

# Tune GPU runtime parameters
rt.update_config("hotspot_sb_threshold", 2)    # lower threshold → more aggressive rebalancing
rt.update_config("nanosleep_poll_delay_ns", 64) # tighter daemon polling

# Host-side observable + react (no GPU code change)
rt.on_metric("n_active_workers",
    condition=lambda v: v > 80,
    action=lambda v: print(f"[alert] workers overloaded: {v}/100"))

rt.on_metric("scoreboard_occupancy",
    condition=lambda v: v > 0.85,
    action=lambda v: rt.update_config("hotspot_sb_threshold", 1))
```

---

## Host-Side Observable + React

GPU daemons project key metrics into pinned-mapped memory at runtime. The host monitor
thread (already running at `HOST_MONITOR_SLEEP_MS` cadence) reads these projections.

`on_metric` registers a Python callback against a metric name and condition function.
On each monitor tick the host evaluates all registered conditions; those that return
`True` invoke their `action` callback on the monitor thread.

**Available metrics (projected by GPU daemons into pinned-mapped memory):**

| Metric | Source | Notes |
|--------|--------|-------|
| `n_active_workers` | `WorkerStatusBoard` | count of workers with active jobs |
| `scoreboard_occupancy` | `ScoreBoardWatcherStatus` | fraction of scoreboards in use |
| `help_request_count` | `HelpRequestQueue.count` | pending cross-device help requests |
| `heartbeat` | `ScoreBoardWatcherStatus.heartbeat` | SBWatcher liveness indicator |

Additional metrics can be added by projecting fields into existing pinned-mapped structs
(e.g., `DaemonStatus`, `WorkerStatusBoard`). No GPU recompilation required — the monitor
thread just reads more fields.

This pattern is conceptually distinct from a GPU-side event system: the GPU does not
react autonomously; the host observes and reacts. Latency is bounded by
`HOST_MONITOR_SLEEP_MS` (default 1 ms), which is acceptable for operator-facing alerts
and adaptive tuning but not for sub-millisecond scheduling decisions.

---

## Package Structure

```
python/tapid/
  __init__.py       — re-exports DaemonClient, FuncType, TilingStrategy, ConfigField
  client.py         — DaemonClient class (set_pipeline, update_directive, update_config, on_metric)
  types.py          — Python enums mirroring C++ enums (FuncType, DirectiveType, ConfigField)
  monitor.py        — MetricMonitor: host thread that reads pinned-mapped metrics, fires callbacks
  _bridge.py        — ctypes wrapper around libtapid.so  (or pybind11 alternative)
  _native.so        — (if pybind11) compiled extension module
```

---

## IPC Mechanism Options

### Option A — Shared Memory Mapped File (recommended for single-process)
- `libtapid.so` opens the same pinned-mapped buffer that the runtime's `DeviceAgent`
  created, via a named shared memory region or a known file path.
- `DaemonClient` writes `HostCommand` entries directly into the mapped region.
- Zero-copy: no socket, no serialization overhead beyond the `HostCommand` struct size.

### Option B — Unix Domain Socket
- Runtime exposes a socket; `DaemonClient` connects and sends serialized commands.
- Runtime's command thread deserializes and calls `SendCommand`.
- Enables multi-process use (Python in one process, C++ runtime in another).
- Higher latency than shared memory but more flexible.

**Decision**: start with Option A. Upgrade to Option B if multi-process or remote
client use cases emerge.

---

## ctypes vs pybind11

| | ctypes | pybind11 |
|-|--------|----------|
| Build complexity | None (no compilation step) | Requires cmake/setuptools |
| Type safety | Manual struct packing | Automatic via C++ bindings |
| Performance | Adequate for control-plane ops | Negligible difference at this rate |
| Debugging | Harder (raw bytes) | Easier (Python exception on type mismatch) |

**Decision**: ctypes first (simpler), switch to pybind11 if the API surface grows large
or type errors become a maintenance burden.

---

## Enum Alignment

Python enums must match C++ `uint8_t`/`uint32_t` values exactly:

```python
# types.py
from enum import IntEnum

class FuncType(IntEnum):
    MatrixSum = 0
    ElemMul   = 1
    Gemm      = 2
    Softmax   = 3
    ReLU      = 4
    GELU      = 5
    SiLU      = 6

class ConfigField(IntEnum):
    HotspotSbThreshold       = 0
    NanosleepPollDelayNs     = 1
    NanosleepSlotWaitNs      = 2
    ProviderIdleRetractIters  = 3
    OmniRetryLimit           = 4

class TilingStrategy(IntEnum):
    Standard2D = 0
    SplitK     = 1
```

Any change to C++ enum ordering must be reflected here. Consider generating `types.py`
from a shared definition file (e.g., parsing `buffer_types.cuh`) to prevent drift.
