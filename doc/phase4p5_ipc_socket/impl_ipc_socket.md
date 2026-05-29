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
    uint64_t request_id;
    uint32_t n_floats;
    // float data[n_floats] follows immediately in the socket stream
};

struct SubmitTokenResponse {
    uint64_t request_id;   // echo
};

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

All command payloads (SetPipeline, UpdateDirective, UpdateConfig) reuse the existing
`SetPipelinePayload`, `UpdateDirectivePayload`, `UpdateConfigPayload` structs from
`buffer_types.cuh` — copy them verbatim into the socket payload field. This keeps the
wire format identical to the in-process `HostCommand` payload format.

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
            uint64_t req_id = sched_->SubmitToken(p->request_id, data, p->n_floats);
            SubmitTokenResponse resp{req_id};
            WriteFrame(fd, (uint8_t)ResponseStatus::Ok, &resp, sizeof(resp));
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
                // Prefix result with FetchResultResponse header then float data
                FetchResultResponse hdr{p->request_id, (uint32_t)result.size()};
                // write header + data as two calls (or assemble into one buffer)
                WriteFrame(fd, (uint8_t)ResponseStatus::Ok, &hdr, sizeof(hdr));
                // TODO: extend WriteFrame to support scatter-gather or pre-allocate
            }
            break;
        }

        case RequestType::UpdateConfig: {
            // payload == UpdateConfigPayload — identical to HostCommand payload
            sched_->SendCommand(
                0,  // gpu_id 0 for now; extend to per-gpu routing later
                HostCommandType::UpdateConfig,
                payload.data(), payload.size(),
                std::chrono::milliseconds(2000));
            WriteFrame(fd, (uint8_t)ResponseStatus::Ok, nullptr, 0);
            break;
        }

        // SetPipeline, UpdateDirective: same pattern as UpdateConfig above.

        default:
            WriteError(fd, "unknown request type");
            break;
        }
    }
    close(fd);
}
```

---

## HostScheduler Additions

```cpp
// host_scheduler.cuh
#include "ipc_server.cuh"

class HostScheduler {
    // ... existing ...

    void StartIpcServer(const std::string& path = "/tmp/tapid.sock");
    void StopIpcServer();

    // Expose for IpcServer — thread-safe wrappers around existing internal calls
    uint64_t SubmitToken(uint64_t client_request_id,
                         const float* data, size_t n_floats);
    std::vector<float> FetchResult(uint64_t request_id,
                                   std::chrono::milliseconds timeout);

private:
    std::unique_ptr<IpcServer>  ipc_server_;
    std::atomic<uint64_t>       next_request_id_{1};
};
```

`SubmitToken` generates a monotonic `request_id` (ignores client-provided one for
uniqueness — echo client's id back, but key `ResultStore` on internal id). Or accept
client id directly if client guarantees uniqueness. Decision: **use client-provided
`request_id`** — simpler, client is responsible for uniqueness within a session.

---

## `tapid` Main Binary (src/tapid_main.cu)

```cpp
int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 1; }
    std::string cmd = argv[1];

    if (cmd == "start") {
        HostScheduler sched;
        sched.Init();
        sched.StartAll();
        sched.StartIpcServer();                          // binds /tmp/tapid.sock

        // Write PID file
        std::ofstream("/tmp/tapid.pid") << getpid() << "\n";

        // Block until SIGTERM
        sigset_t mask; sigemptyset(&mask); sigaddset(&mask, SIGTERM);
        int sig; sigwait(&mask, &sig);

        sched.StopIpcServer();
        sched.StopAll();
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
REQ_HDR = struct.Struct("=IBBB I")   # magic(4) type(1) pad(3) payload_len(4)
RESP_HDR = struct.Struct("=IBBB I")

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

    def submit(self, request_id: int, data: list[float]) -> int:
        """Send float array to GPU. Returns echoed request_id."""
        floats = struct.pack(f"={len(data)}f", *data)
        hdr = struct.pack("=QI", request_id, len(data))
        self._send(RequestType.SubmitToken, hdr + floats)
        status, payload = self._recv()
        assert status == ResponseStatus.Ok
        (rid,) = struct.unpack("=Q", payload)
        return rid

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
        payload = struct.pack("=II", field, value)
        self._send(RequestType.UpdateConfig, payload)
        status, _ = self._recv()
        assert status == ResponseStatus.Ok

    # ---- frame codec ----

    def _send(self, req_type: int, payload: bytes):
        hdr = struct.pack("=IBBBBI", MAGIC, req_type, 0, 0, 0, len(payload))
        self._sock.sendall(hdr + payload)

    def _recv(self) -> tuple[int, bytes]:
        hdr_bytes = self._recvexact(REQ_HDR.size)
        magic, status, _, _, _, plen = RESP_HDR.unpack(hdr_bytes)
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

## Integration with Existing HostScheduler Startup

```cpp
// In tapid_main or test binary, after existing init:
sched.Init();        // existing
sched.StartAll();    // existing — starts DataFeeder, MoveOut, MemcpyMonitor, GPU kernel

sched.StartIpcServer("/tmp/tapid.sock");  // NEW — binds socket, starts accept loop
// ... wait for SIGTERM ...
sched.StopIpcServer();   // NEW
sched.StopAll();         // existing
```

No changes to `DeviceAgent`, `ResultStore`, `HostCommandQueue`, or GPU code.
`IpcServer` is a pure host-side layer that calls already-tested APIs.

---

## Struct Padding / Alignment Notes

`RequestHeader` and `ResponseHeader` use explicit `_pad[3]` after the `uint8_t` type
field to ensure `payload_len` is 4-byte aligned. Both sides use `=` (native, no swap)
in Python `struct` format since this is always localhost IPC. If TCP transport is added
later, switch to `!` (network order) and update both sides.
