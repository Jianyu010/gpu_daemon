# Phase 5 — Python Bindings Implementation

## DaemonClient Sketch (ctypes approach)

```python
# client.py
import ctypes
import mmap
import struct
from .types import FuncType, TilingStrategy

CMD_QUEUE_DEPTH   = 32
CMD_PAYLOAD_BYTES = 128
CMD_SLOT_SIZE     = 1 + CMD_PAYLOAD_BYTES + 4  # type(1) + payload(128) + ready(4)

class DaemonClient:
    def __init__(self, shm_path: str = "/dev/shm/tapid_hcq"):
        self._lib  = ctypes.CDLL("libtapid.so")
        self._shm  = open(shm_path, "r+b")
        self._mmap = mmap.mmap(self._shm.fileno(), 0)

    def _send_command(self, cmd_type: int, payload: bytes) -> None:
        assert len(payload) <= CMD_PAYLOAD_BYTES
        payload = payload.ljust(CMD_PAYLOAD_BYTES, b'\x00')
        for i in range(CMD_QUEUE_DEPTH):
            offset = i * CMD_SLOT_SIZE
            ready  = struct.unpack_from("<I", self._mmap, offset + 1 + CMD_PAYLOAD_BYTES)[0]
            if ready in (0, 2):   # empty or consumed — slot available
                struct.pack_into("<B", self._mmap, offset, cmd_type)
                self._mmap[offset + 1 : offset + 1 + CMD_PAYLOAD_BYTES] = payload
                self._mmap.flush()
                struct.pack_into("<I", self._mmap, offset + 1 + CMD_PAYLOAD_BYTES, 1)
                self._mmap.flush()
                return
        raise RuntimeError("HostCommandQueue full — retry")

    def set_pipeline(self, name: str, funcs: list[FuncType]) -> None:
        n = len(funcs)
        # Pack: uint32_t n_stages, then n * StageDirective (func:u8, tiling:u8, mb:u32, nb:u32, kb:u32)
        payload = struct.pack("<I", n)
        for ft in funcs:
            payload += struct.pack("<BBIII", int(ft), 0, 0, 0, 0)
        self._send_command(0, payload)  # 0 = SET_PIPELINE

    def update_directive(self, stage_idx: int, params: dict) -> None:
        payload = struct.pack(
            "<IBIII",
            stage_idx,
            int(params.get("tiling", TilingStrategy.Standard2D)),
            params.get("tile_mb", 0),
            params.get("tile_nb", 0),
            params.get("tile_kb", 0),
        )
        self._send_command(1, payload)  # 1 = UPDATE_DIRECTIVE

    def update_event(self, name: str, params: dict) -> None:
        name_bytes = name.encode()[:31].ljust(32, b'\x00')
        flag_map   = {"threshold": 0, "rate_limit": 1, "absolute": 2}
        flag_type  = flag_map.get(params.get("flag_type", "threshold"), 0)
        threshold  = params.get("threshold", 0.0)
        reset      = params.get("reset_policy", "zero").encode()[:15].ljust(16, b'\x00')
        payload = name_bytes + struct.pack("<Bf", flag_type, threshold) + reset
        self._send_command(2, payload)  # 2 = UPDATE_EVENT

    def register_event(self, name: str, trigger: "EventSpec", action: "ActionSpec") -> None:
        name_bytes = name.encode()[:31].ljust(32, b'\x00')
        flag_type  = {"threshold": 0, "rate_limit": 1, "absolute": 2}[trigger.flag_type]
        reset      = trigger.reset_policy.encode()[:15].ljust(16, b'\x00')
        rank       = 0xFFFFFFFF if action.rank == "auto" else int(action.rank)
        payload = (name_bytes
                   + struct.pack("<Bf", flag_type, trigger.threshold)
                   + reset
                   + struct.pack("<BI", int(action.job), rank))
        self._send_command(3, payload)  # 3 = REGISTER_EVENT

    def close(self) -> None:
        self._mmap.close()
        self._shm.close()
```

---

## libtapid.so — Shared Library

A thin C wrapper around the runtime's `DeviceAgent` command path, compiled as a shared
library. This lets non-Python callers (Go, Rust, other C programs) also issue commands.

```c
// tapid_capi.h
extern "C" {
    void* tapid_connect(const char* shm_path);
    int   tapid_set_pipeline(void* handle, uint8_t* func_types, int n_stages);
    int   tapid_update_directive(void* handle, int stage_idx, int tiling,
                                 uint32_t mb, uint32_t nb, uint32_t kb);
    void  tapid_disconnect(void* handle);
}
```

---

## Runtime-Side: Exposing the HostCommandQueue

`DeviceAgent` creates the shared memory region at initialization:

```cpp
// In DeviceAgent::Initialize():
int fd = shm_open("/tapid_hcq", O_CREAT | O_RDWR, 0600);
ftruncate(fd, sizeof(HostCommandQueue));
h_hcq_ = (HostCommandQueue*)mmap(nullptr, sizeof(HostCommandQueue),
                                  PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
close(fd);
// Also map as pinned for GPU access:
// cudaHostRegister(h_hcq_, sizeof(HostCommandQueue), cudaHostRegisterMapped);
```

The Python `DaemonClient` opens the same `/dev/shm/tapid_hcq` path with `mmap`.
Both processes share the same physical memory pages; writes from Python are visible to
the runtime's host thread immediately (cache-coherent on x86).

---

## Enum Drift Prevention

A build step generates `python/tapid/types.py` from `include/buffer_types.cuh` by
parsing the enum definitions with a simple regex. This prevents Python enums from
diverging when C++ enum values change order.

Makefile target:

```makefile
python/tapid/types.py: include/buffer_types.cuh scripts/gen_python_types.py
    python3 scripts/gen_python_types.py $< > $@
```

Until this script exists, `types.py` is maintained manually and must be updated
whenever `buffer_types.cuh` enums change.
