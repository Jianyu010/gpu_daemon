# Phase 5 Progress

**Status: NOT STARTED**

---

## Prerequisite Decisions

- [ ] **IPC mechanism**: shared memory mapped file (Option A) vs Unix socket (Option B)
      → Recommendation: Option A (single-process)
- [ ] **Binding approach**: ctypes vs pybind11
      → Recommendation: ctypes first
- [ ] **shm_path convention**: `/dev/shm/tapid_hcq` or configurable via env var?

---

## Implementation Checklist

### Runtime C API (tapid_capi.h / tapid_capi.cpp)
- [ ] `tapid_connect(shm_path)` — open/create shared memory region, return handle
- [ ] `tapid_set_pipeline(handle, func_types, n)` — serialize + send SET_PIPELINE
- [ ] `tapid_update_directive(handle, stage_idx, ...)` — serialize + send UPDATE_DIRECTIVE
- [ ] `tapid_update_event(handle, name, ...)` — serialize + send UPDATE_EVENT
- [ ] `tapid_register_event(handle, name, trigger, action)` — serialize + send REGISTER_EVENT
- [ ] `tapid_disconnect(handle)` — close shm
- [ ] Build as `libtapid.so`

### Runtime Shared Memory Exposure (device_agent.cu)
- [ ] `shm_open` + `ftruncate` + `mmap` for `HostCommandQueue` in `DeviceAgent::Initialize`
- [ ] `cudaHostRegister` the mapped region so GPU can also access it
- [ ] `shm_unlink` on shutdown
- [ ] Pass shm path to host command serialization thread

### Python Package (python/tapid/)
- [ ] `__init__.py` — public API exports
- [ ] `types.py` — FuncType, TilingStrategy, EventSpec, ActionSpec Python enums/dataclasses
- [ ] `_bridge.py` — ctypes wrapper loading `libtapid.so`
- [ ] `client.py` — DaemonClient class (set_pipeline, update_directive, update_event, register_event, close)
- [ ] `setup.py` / `pyproject.toml` — package metadata

### Enum Drift Prevention
- [ ] `scripts/gen_python_types.py` — parse buffer_types.cuh, emit types.py
- [ ] Makefile target: `python/tapid/types.py: include/buffer_types.cuh`
- [ ] CI step: verify types.py matches buffer_types.cuh on every build

### Tests
- [ ] Python script: instantiate DaemonClient, call set_pipeline, verify runtime updates pipeline
- [ ] Python script: update_directive changes tiling params
- [ ] Python script: register_event + trigger condition → verify action dispatched
- [ ] Multi-call stress test: rapid fire set_pipeline calls, verify no corruption
- [ ] Import test: `python3 -c "import tapid; print(tapid.FuncType.Gemm)"` works
