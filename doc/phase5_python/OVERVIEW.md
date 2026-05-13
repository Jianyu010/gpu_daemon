# Phase 5 — Python tapid Bindings

## Goal

`DaemonClient` — a Python class that provides the full user-facing API. Users import
`tapid`, instantiate a client, and call `set_pipeline`, `update_directive`,
`update_event`, `register_event` without touching C++. Internally, each call serializes
into a `HostCommand` entry and delivers it to the runtime's `HostCommandQueue`.

## Status: NOT STARTED

---

## User API (Target)

```python
import tapid
from tapid import DaemonClient, FuncType, TilingStrategy, EventSpec, ActionSpec

rt = DaemonClient()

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

rt.update_event("kv_ready", {"threshold": 64, "reset_policy": "zero"})

rt.register_event(
    name    = "overload",
    trigger = EventSpec(flag_type="threshold", threshold=0.9),
    action  = ActionSpec(job=FuncType.Rebalance, rank="auto"),
)
```

---

## Package Structure

```
python/tapid/
  __init__.py       — re-exports DaemonClient, FuncType, TilingStrategy, EventSpec, ActionSpec
  client.py         — DaemonClient class
  types.py          — Python enums mirroring C++ enums (FuncType, DirectiveType, etc.)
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

Python enums must match C++ `uint8_t` values exactly:

```python
# types.py
from enum import IntEnum

class FuncType(IntEnum):
    MatrixSum = 0
    Gemm      = 1
    Softmax   = 2
    ReLU      = 3
    GELU      = 4
    SiLU      = 5

class TilingStrategy(IntEnum):
    Standard2D = 0
    SplitK     = 1
```

Any change to C++ enum ordering must be reflected here. Consider generating `types.py`
from a shared definition file (e.g., parsing `buffer_types.cuh`) to prevent drift.
