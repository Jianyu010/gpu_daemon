# Phase 4.5 — IPC Socket Implementation

## Protocol Header (include/ipc_protocol.h)

```cpp
#pragma once
#include <cstdint>

static constexpr uint32_t IPC_MAGIC = 0x54415049;  // "TAPI"

enum class RequestType : uint8_t {
    SubmitToken     = 0x01,
    SetPipeline     = 0x02,
    UpdateDirective = 0x03,
    UpdateConfig    = 0x04,
    FetchResult     = 0x05,
    Ping            = 0x06,
    Shutdown        = 0x07,
};

enum class ResponseStatus : uint8_t {
    Ok      = 0x00,
    Timeout = 0x01,
    Error   = 0x02,
    Pong    = 0x03,
};

// All multi-byte fields are native byte order (same machine).
struct RequestHeader {
    uint32_t    magic;        // IPC_MAGIC
    RequestType type;
    uint8_t     _pad[3];
    uint32_t    payload_len;  // bytes following this header
};

struct ResponseHeader {
    uint32_t       magic;
    ResponseStatus status;
    uint8_t        _pad[3];
    uint32_t       payload_len;
};

// Inline payload structs — cast from raw bytes after reading payload_len bytes.

struct SubmitTokenPayload {
    uint64_t request_id;   // client-chosen; key for later FetchResult
    uint32_t expert_hint;  // routing hint; passed straight to SubmitToken
    uint32_t n_floats;
    // float data[n_floats] follows immediately in the socket stream
};
// No SubmitTokenResponse struct: SubmitToken returns void. Server acks with an
// empty-payload OK frame. Client already owns request_id.

struct FetchResultRequest {
    uint64_t request_id;
    uint32_t timeout_ms;
};

struct FetchResultResponse {
    uint64_t request_id;
    uint32_t n_floats;
    // float data[n_floats] follows immediately in the socket stream
};
```

All control-plane payloads (SetPipeline, UpdateDirective, UpdateConfig) reuse the existing
`SetPipelinePayload`, `UpdateDirectivePayload`, `UpdateConfigPayload` structs from
`buffer_types.cuh` **verbatim** — the socket payload bytes ARE those structs. Wire format
is byte-identical to the in-process command payload format. Reference (do not redefine —
include `buffer_types.cuh`):

```cpp
// from buffer_types.cuh — DO NOT redefine in ipc_protocol.h
struct StageDirective {           // fixed 20-byte ABI (static_assert enforced)
    FuncType func;                // uint8: MatrixSum,ElemMul,Gemm,Softmax,ReLU,GELU,SiLU
    DirectiveType directive;      // uint8: Standard2D, SplitK
    StageDependency dep;          // uint8: TileLocal,RowStripe,CrossStripe,FullBarrier
    uint8_t reserved0;
    KernelParams params;          // 16-byte union (gemm/norm/act/comm)
};
struct SetPipelinePayload {       // 324 bytes: 4 + 16*20
    uint32_t n_stages;
    StageDirective stages[MAX_PIPELINE_STAGES];   // MAX = 16
};
struct UpdateDirectivePayload {   // 24 bytes
    uint32_t stage_idx;
    StageDirective directive;
};
struct UpdateConfigPayload {      // 8 bytes
    ConfigField field;            // uint32: 0..4
    uint32_t    value;
};
```

> **ABI note:** server casts payload bytes → struct and calls the scheduler. Because
> `StageDirective` is a fixed 20-byte layout enforced by `static_assert`, the Python
> client MUST pack the same byte layout (see protocol.py below). Any change to these
> structs breaks both the in-process command path AND the wire format — update both.

---

## IpcServer Class (include/ipc_server.cuh)

```cpp
#pragma once
#include <atomic>
#include <string>
#include <thread>

class HostScheduler;

class IpcServer {
public:
    IpcServer(HostScheduler* sched, std::string socket_path);
    ~IpcServer();

    void Start();
    void Stop();

private:
    void AcceptLoop();
    void HandleClient(int client_fd);

    // Returns false on EOF or fatal error.
    bool ReadFrame(int fd, uint8_t& type, std::vector<uint8_t>& payload);
    bool WriteFrame(int fd, uint8_t status, const void* data, size_t len);
    bool WriteError(int fd, const char* msg);
    void WriteResult(int fd, HostCommandResult r);   // maps result enum → frame

    HostScheduler*    sched_;
    std::string       socket_path_;
    int               server_fd_{-1};
    std::atomic<bool> running_{false};
    std::thread       accept_thread_;
};
```

---

## IpcServer Implementation Notes (src/ipc_server.cu)

### Socket setup in `Start()`

```cpp
void IpcServer::Start() {
    server_fd_ = socket(AF_UNIX, SOCK_STREAM, 0);
    // ... error check ...

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, socket_path_.c_str(), sizeof(addr.sun_path) - 1);

    unlink(socket_path_.c_str());  // remove stale socket file if present
    bind(server_fd_, (struct sockaddr*)&addr, sizeof(addr));
    listen(server_fd_, /*backlog=*/16);

    running_.store(true);
    accept_thread_ = std::thread(&IpcServer::AcceptLoop, this);
}
```

### Accept loop

```cpp
void IpcServer::AcceptLoop() {
    while (running_.load()) {
        // Use select() with 1-second timeout so Stop() is noticed promptly.
        fd_set rfds; FD_ZERO(&rfds); FD_SET(server_fd_, &rfds);
        struct timeval tv{1, 0};
        if (select(server_fd_ + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;

        int client_fd = accept(server_fd_, nullptr, nullptr);
        if (client_fd < 0) continue;

        std::thread([this, client_fd]() { HandleClient(client_fd); }).detach();
    }
}
```

### Frame codec

`ReadFrame` must handle partial reads (TCP-like guarantee for stream sockets):

```cpp
bool IpcServer::ReadFrame(int fd, uint8_t& type, std::vector<uint8_t>& payload) {
    RequestHeader hdr{};
    if (!ReadExact(fd, &hdr, sizeof(hdr))) return false;
    if (hdr.magic != IPC_MAGIC) return false;

    type = static_cast<uint8_t>(hdr.type);
    payload.resize(hdr.payload_len);
    return hdr.payload_len == 0 || ReadExact(fd, payload.data(), hdr.payload_len);
}

// ReadExact: loop until all bytes received or error/EOF.
static bool ReadExact(int fd, void* buf, size_t n) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = read(fd, (char*)buf + done, n - done);
        if (r <= 0) return false;
        done += r;
    }
    return true;
}
```

### HandleClient dispatch

```cpp
void IpcServer::HandleClient(int fd) {
    uint8_t type;
    std::vector<uint8_t> payload;

    while (ReadFrame(fd, type, payload)) {
        switch (static_cast<RequestType>(type)) {

        case RequestType::Ping:
            WriteFrame(fd, (uint8_t)ResponseStatus::Pong, nullptr, 0);
            break;

        case RequestType::SubmitToken: {
            auto* p = reinterpret_cast<SubmitTokenPayload*>(payload.data());
            const float* data = reinterpret_cast<const float*>(p + 1);
            // SubmitToken returns void — copies data, queues, returns immediately.
            sched_->SubmitToken(p->request_id, data, p->n_floats, p->expert_hint);
            WriteFrame(fd, (uint8_t)ResponseStatus::Ok, nullptr, 0);   // ack only
            break;
        }

        case RequestType::FetchResult: {
            auto* p = reinterpret_cast<FetchResultRequest*>(payload.data());
            auto result = sched_->FetchResult(
                p->request_id,
                std::chrono::milliseconds(p->timeout_ms));
            if (result.empty()) {
                WriteFrame(fd, (uint8_t)ResponseStatus::Timeout, nullptr, 0);
            } else {
                // Assemble header + float data into one contiguous buffer, one write.
                FetchResultResponse hdr{p->request_id, (uint32_t)result.size()};
                std::vector<uint8_t> out(sizeof(hdr) + result.size() * sizeof(float));
                memcpy(out.data(), &hdr, sizeof(hdr));
                memcpy(out.data() + sizeof(hdr), result.data(),
                       result.size() * sizeof(float));
                WriteFrame(fd, (uint8_t)ResponseStatus::Ok, out.data(), out.size());
            }
            break;
        }

        case RequestType::SetPipeline: {
            auto* p = reinterpret_cast<SetPipelinePayload*>(payload.data());
            std::vector<StageDirective> stages(p->stages, p->stages + p->n_stages);
            HostCommandResult r = sched_->set_pipeline(
                stages, std::chrono::milliseconds(1000));
            WriteResult(fd, r);
            break;
        }

        case RequestType::UpdateDirective: {
            auto* p = reinterpret_cast<UpdateDirectivePayload*>(payload.data());
            HostCommandResult r = sched_->update_directive(
                p->stage_idx, p->directive, std::chrono::milliseconds(1000));
            WriteResult(fd, r);
            break;
        }

        case RequestType::UpdateConfig: {
            auto* p = reinterpret_cast<UpdateConfigPayload*>(payload.data());
            HostCommandResult r = sched_->update_config(
                p->field, p->value, std::chrono::milliseconds(1000));
            WriteResult(fd, r);
            break;
        }

        case RequestType::Shutdown:
            WriteFrame(fd, (uint8_t)ResponseStatus::Ok, nullptr, 0);
            sched_->Stop();   // or signal main thread to begin shutdown
            return;           // close this client connection

        default:
            WriteError(fd, "unknown request type");
            break;
        }
    }
    close(fd);
}

// Map HostCommandResult → response frame. Ok → OK; anything else → ERROR + name.
void IpcServer::WriteResult(int fd, HostCommandResult r) {
    if (r == HostCommandResult::Ok) {
        WriteFrame(fd, (uint8_t)ResponseStatus::Ok, nullptr, 0);
    } else {
        const char* name =
            r == HostCommandResult::InvalidType    ? "InvalidType"   :
            r == HostCommandResult::InvalidPayload  ? "InvalidPayload" :
            r == HostCommandResult::Timeout         ? "Timeout"        : "Pending";
        WriteError(fd, name);
    }
}
```

---

## HostScheduler Additions

Only two new methods. `SubmitToken`, `FetchResult`, `set_pipeline`, `update_directive`,
`update_config` already exist with the signatures shown in OVERVIEW.md — IpcServer calls
them unchanged.

```cpp
// host_scheduler.cuh
#include "ipc_server.cuh"

class HostScheduler {
    // ... existing public API (SubmitToken / FetchResult / set_pipeline /
    //     update_directive / update_config) unchanged ...

    void StartIpcServer(const std::string& path = "/tmp/tapid.sock");
    void StopIpcServer();

private:
    std::unique_ptr<IpcServer> ipc_server_;
};
```

```cpp
// host_scheduler.cu
void HostScheduler::StartIpcServer(const std::string& path) {
    ipc_server_ = std::make_unique<IpcServer>(this, path);
    ipc_server_->Start();
}
void HostScheduler::StopIpcServer() {
    if (ipc_server_) { ipc_server_->Stop(); ipc_server_.reset(); }
}
```

**`request_id` is client-supplied** — IpcServer passes it straight through to
`SubmitToken` and `FetchResult`. No server-side ID counter. Client owns uniqueness within
its session. `ResultStore` is already keyed on this id.

**Thread-safety check:** multiple `HandleClient` threads may call `SubmitToken`
concurrently. Confirm the feeder-queue enqueue inside `SubmitToken` is mutex-guarded
(it pushes to `feeder_queue_`). `FetchResult` / `ResultStore` already use mutex + condvar.
`set_pipeline`/`update_config` serialize through `SendCommand`'s `command_mutex_`.

---

## `tapid` Main Binary (src/tapid_main.cu)

```cpp
int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 1; }
    std::string cmd = argv[1];

    if (cmd == "start") {
        HostScheduler sched;
        int gpu_ids[N_DEVICES] = {/* parsed from argv */};
        sched.Initialize(gpu_ids);
        sched.LaunchAll();
        sched.StartIpcServer(socket_path);               // binds /tmp/tapid.sock

        // Write PID file
        std::ofstream("/tmp/tapid.pid") << getpid() << "\n";

        // Poll until SIGTERM (global atomic flag) or a client SHUTDOWN request.
        while (!g_stop.load() &&
               !sched.IpcShutdownRequested() &&
               !sched.IsAllStopped()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }

        sched.Shutdown();   // calls StopIpcServer() internally, then tears down
        unlink("/tmp/tapid.pid");

    } else if (cmd == "stop") {
        // Read PID, send SIGTERM
        std::ifstream f("/tmp/tapid.pid");
        pid_t pid; f >> pid;
        kill(pid, SIGTERM);

    } else if (cmd == "ping") {
        // Connect, send PING, measure latency, print
        ...
    }
}
```

---

## Python Client Implementation (python/tapid/client.py)

```python
import socket
import struct
import time
from dataclasses import dataclass
from typing import Optional

MAGIC = 0x54415049
# C header is 12 bytes: magic(4) + type(1) + _pad[3] + payload_len(4).
# "=I B 3x I" → uint32, uint8, 3 pad bytes, uint32  (no implicit alignment with "=")
HDR = struct.Struct("=IB3xI")
assert HDR.size == 12

class RequestType:
    SubmitToken     = 0x01
    SetPipeline     = 0x02
    UpdateDirective = 0x03
    UpdateConfig    = 0x04
    FetchResult     = 0x05
    Ping            = 0x06
    Shutdown        = 0x07

class ResponseStatus:
    Ok      = 0x00
    Timeout = 0x01
    Error   = 0x02
    Pong    = 0x03


class DaemonClient:
    def __init__(self, socket_path: str = "/tmp/tapid.sock"):
        self._path = socket_path
        self._sock: Optional[socket.socket] = None

    def connect(self):
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.connect(self._path)

    def close(self):
        if self._sock:
            self._sock.close()
            self._sock = None

    def __enter__(self): self.connect(); return self
    def __exit__(self, *_): self.close()

    # ---- public API ----

    def ping(self) -> float:
        """Returns round-trip latency in milliseconds."""
        t0 = time.monotonic()
        self._send(RequestType.Ping, b"")
        status, _ = self._recv()
        assert status == ResponseStatus.Pong
        return (time.monotonic() - t0) * 1000

    def submit(self, request_id: int, data: list[float],
               expert_hint: int = 0) -> None:
        """Send float array to GPU, tagged with caller-chosen request_id.
        Fire-and-forget: server acks immediately; result fetched later via fetch().
        Payload = SubmitTokenPayload {request_id u64, expert_hint u32, n_floats u32} + floats."""
        floats = struct.pack(f"={len(data)}f", *data)
        hdr = struct.pack("=QII", request_id, expert_hint, len(data))
        self._send(RequestType.SubmitToken, hdr + floats)
        status, _ = self._recv()
        assert status == ResponseStatus.Ok

    def fetch(self, request_id: int, timeout_ms: int = 5000) -> list[float]:
        """Block until GPU result is ready. Returns float list."""
        payload = struct.pack("=QI", request_id, timeout_ms)
        self._send(RequestType.FetchResult, payload)
        status, data = self._recv()
        if status == ResponseStatus.Timeout:
            raise TimeoutError(f"request {request_id} timed out")
        assert status == ResponseStatus.Ok
        rid, n = struct.unpack_from("=QI", data)
        floats = struct.unpack_from(f"={n}f", data, offset=12)
        return list(floats)

    def update_config(self, field: int, value: int):
        """UpdateConfigPayload {field u32, value u32}. field ∈ ConfigField 0..4."""
        payload = struct.pack("=II", field, value)
        self._send(RequestType.UpdateConfig, payload)
        self._expect_ok()

    def set_pipeline(self, stages: list["StageDirective"]):
        """SetPipelinePayload {n_stages u32, stages StageDirective[16]} — fixed 324 B.
        Pad the stages array to MAX_PIPELINE_STAGES=16 entries."""
        from .protocol import pack_stage, MAX_PIPELINE_STAGES, STAGE_SIZE
        body = struct.pack("=I", len(stages))
        for s in stages:
            body += pack_stage(s)
        body += b"\x00" * (STAGE_SIZE * (MAX_PIPELINE_STAGES - len(stages)))
        self._send(RequestType.SetPipeline, body)
        self._expect_ok()

    def update_directive(self, stage_idx: int, stage: "StageDirective"):
        """UpdateDirectivePayload {stage_idx u32, directive StageDirective}."""
        from .protocol import pack_stage
        self._send(RequestType.UpdateDirective,
                   struct.pack("=I", stage_idx) + pack_stage(stage))
        self._expect_ok()

    def _expect_ok(self):
        status, payload = self._recv()
        if status != ResponseStatus.Ok:
            raise RuntimeError(f"command failed: {payload.decode(errors='replace')}")

    # ---- frame codec ----

    def _send(self, req_type: int, payload: bytes):
        self._sock.sendall(HDR.pack(MAGIC, req_type, len(payload)) + payload)

    def _recv(self) -> tuple[int, bytes]:
        magic, status, plen = HDR.unpack(self._recvexact(HDR.size))
        assert magic == MAGIC
        payload = self._recvexact(plen) if plen else b""
        return status, payload

    def _recvexact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("server closed connection")
            buf.extend(chunk)
        return bytes(buf)
```

---

## Python Enums (python/tapid/types.py)

Mirror the C++ enums exactly — values must match `buffer_types.cuh` byte-for-byte.

```python
from enum import IntEnum
from dataclasses import dataclass, field

class FuncType(IntEnum):       # uint8 — order MUST match buffer_types.cuh
    MatrixSum = 0
    ElemMul   = 1
    Gemm      = 2
    Softmax   = 3
    ReLU      = 4
    GELU      = 5
    SiLU      = 6

class DirectiveType(IntEnum):  # uint8
    Standard2D = 0
    SplitK     = 1

class StageDependency(IntEnum):  # uint8
    TileLocal   = 0
    RowStripe   = 1
    CrossStripe = 2
    FullBarrier = 3

class ConfigField(IntEnum):    # uint32
    HotspotSbThreshold       = 0
    NanosleepPollDelayNs     = 1
    NanosleepSlotWaitNs      = 2
    ProviderIdleRetractIters = 3
    OmniRetryLimit           = 4

@dataclass
class StageDirective:
    func: FuncType
    directive: DirectiveType = DirectiveType.Standard2D
    dep: StageDependency = StageDependency.TileLocal
    params: tuple = (0, 0, 0, 0)   # KernelParams union → 4× uint32 (raw view)
```

> **Enum drift is the #1 risk.** These values are hand-mirrored. If C++ reorders a
> `FuncType`, Python silently sends the wrong kernel. Mitigation (future): generate
> `types.py` by parsing `buffer_types.cuh`. For now, a unit test asserting known values
> guards against accidental reorder.

---

## Wire Packing (python/tapid/protocol.py)

`StageDirective` is the fixed 20-byte C ABI: `func u8, directive u8, dep u8, reserved u8,
KernelParams params (16 B = 4× u32)`. The `KernelParams` union is treated as 4 raw u32s
on the wire (`params.raw[4]`); the C++ side reinterprets the union per `func`.

```python
import struct
from .types import StageDirective

MAX_PIPELINE_STAGES = 16
# func(B) directive(B) dep(B) reserved(B) + 4× u32 params  → 4 + 16 = 20 bytes
STAGE = struct.Struct("=BBBB4I")
STAGE_SIZE = STAGE.size
assert STAGE_SIZE == 20, "StageDirective must be 20 bytes to match C++ ABI"

def pack_stage(s: StageDirective) -> bytes:
    p = tuple(s.params) + (0, 0, 0, 0)   # pad/truncate to 4 u32
    return STAGE.pack(int(s.func), int(s.directive), int(s.dep), 0,
                      p[0], p[1], p[2], p[3])

def unpack_stage(b: bytes) -> StageDirective:
    func, directive, dep, _r, *params = STAGE.unpack(b)
    from .types import FuncType, DirectiveType, StageDependency
    return StageDirective(FuncType(func), DirectiveType(directive),
                          StageDependency(dep), tuple(params))
```

A round-trip test (`unpack_stage(pack_stage(s)) == s`) plus a `STAGE_SIZE == 20` assert
catch ABI drift on the Python side. A C++ `static_assert(sizeof(StageDirective)==20)`
already guards the native side.

---

## Integration with Existing HostScheduler Startup

```cpp
// In tapid_main or test binary, after existing init:
sched.Initialize(gpu_ids);  // existing — allocates devices, peer access, router map
sched.LaunchAll();          // existing — starts DataFeeder, MoveOut, MemcpyMonitor, GPU kernel

sched.StartIpcServer("/tmp/tapid.sock");  // NEW — binds socket, starts accept loop
// ... poll g_stop / IpcShutdownRequested() / IsAllStopped() ...
sched.Shutdown();           // existing — calls StopIpcServer() first, then tears down
```

No changes to `DeviceAgent`, `ResultStore`, `HostCommandQueue`, or GPU code.
`IpcServer` is a pure host-side layer that calls already-tested APIs.

---

## Struct Padding / Alignment Notes

`RequestHeader` and `ResponseHeader` use explicit `_pad[3]` after the `uint8_t` type
field to ensure `payload_len` is 4-byte aligned. Both sides use `=` (native, no swap)
in Python `struct` format since this is always localhost IPC. If TCP transport is added
later, switch to `!` (network order) and update both sides.
