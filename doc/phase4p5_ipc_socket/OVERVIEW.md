# Phase 4.5 — IPC Socket Service

## Goal

Turn tapid into a persistent service process reachable via Unix Domain Socket. A Python
client (or any process) connects, submits jobs and config commands, and receives results
— without embedding the CUDA runtime in the client process.

After this phase: `tapid` is a daemon. Python calls `DaemonClient.connect()`, submits a
pipeline + data, and blocks until GPU result arrives over the socket.

## Status: NOT STARTED

---

## Motivation

Phases 1–4 built a complete in-process GPU pipeline:

```
SubmitToken → FeedRequest queue → DataFeeder → TokenInBuffer
TokenOutBuffer → MoveOut thread → ResultStore → FetchResult (blocking)
```

All of that exists and works. The missing layer is **network boundary**: making
`SubmitToken` and `FetchResult` callable from a separate Python process without
linking CUDA.

The service model (vs. embedded library) is the right choice for a shared 8-GPU
server because:
- GPU memory stays warm across user sessions (no re-init per script)
- Multiple users queue jobs without fighting over CUDA context
- Pipeline state (`PipelineDescriptor`, `RuntimeConfig`) persists across calls
- Clean separation: users never touch CUDA, only the socket protocol

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│  tapid  (C++ service process)                        │
│                                                      │
│  existing:  DataFeeder, MoveOut, ResultStore         │
│             HostCommandQueue → HostCommandDecoder     │
│                                                      │
│  new:  IpcServer thread                              │
│          accept() loop on /tmp/tapid.sock            │
│          per-client handler thread                   │
│          dispatch: SubmitToken | SendCommand         │
│          FetchResult → write response frame          │
└──────────────────────────────────────────────────────┘
              ↕  /tmp/tapid.sock  (Unix Domain Socket)
┌──────────────────────────────────────────────────────┐
│  Python DaemonClient  (separate process)             │
│  connects, sends framed request, reads framed result │
└──────────────────────────────────────────────────────┘
```

---

## Wire Protocol

Fixed-header framing. No external serialization library — plain `struct` over socket.

### Request frame (client → server)

```
┌──────────────┬──────────────┬──────────────┬───────────────┐
│ magic  4B    │ type   1B    │ payload_len 4B│ payload ...   │
└──────────────┴──────────────┴──────────────┴───────────────┘
magic = 0x54415049  ("TAPI")
```

**Request types:**

| Type | Value | Payload |
|------|-------|---------|
| `SUBMIT_TOKEN`     | 0x01 | `{request_id: uint64, n_floats: uint32, data: float[n_floats]}` |
| `SET_PIPELINE`     | 0x02 | `{n_stages: uint32, stages: StageDirective[n_stages]}` |
| `UPDATE_DIRECTIVE` | 0x03 | `{stage_idx: uint32, directive: StageDirective}` |
| `UPDATE_CONFIG`    | 0x04 | `{field: uint32, value: uint32}` (= `UpdateConfigPayload`) |
| `FETCH_RESULT`     | 0x05 | `{request_id: uint64, timeout_ms: uint32}` |
| `PING`             | 0x06 | empty |
| `SHUTDOWN`         | 0x07 | empty (admin only — can gate on uid check) |

### Response frame (server → client)

```
┌──────────────┬──────────────┬──────────────┬───────────────┐
│ magic  4B    │ status  1B   │ payload_len 4B│ payload ...   │
└──────────────┴──────────────┴──────────────┴───────────────┘
```

**Status codes:**

| Status | Value | Meaning |
|--------|-------|---------|
| `OK`      | 0x00 | success; payload contains result data |
| `TIMEOUT` | 0x01 | FetchResult timed out |
| `ERROR`   | 0x02 | bad request; payload is a null-terminated error string |
| `PONG`    | 0x03 | response to PING |

For `SUBMIT_TOKEN` response: payload = `{request_id: uint64}` (echo back for correlation).
For `FETCH_RESULT` OK response: payload = `{request_id: uint64, n_floats: uint32, data: float[n_floats]}`.

---

## New Files

```
src/ipc_server.cu        — IpcServer: accept loop, per-client handler, frame codec
include/ipc_server.cuh   — IpcServer class declaration
```

`IpcServer` is owned by `HostScheduler`. It holds a reference to `HostScheduler` for
`SubmitToken`, `FetchResult`, and `SendCommand` dispatch.

---

## `IpcServer` Class Sketch

```cpp
class IpcServer {
public:
    IpcServer(HostScheduler* sched, const std::string& socket_path);
    void Start();   // spawns accept thread
    void Stop();    // signals accept thread, closes fd, unlinks socket file

private:
    void AcceptLoop();
    void HandleClient(int client_fd);

    // Frame codec
    bool ReadFrame(int fd, uint8_t& type, std::vector<uint8_t>& payload);
    bool WriteFrame(int fd, uint8_t status, const void* data, size_t len);

    HostScheduler*  sched_;
    std::string     socket_path_;
    int             server_fd_{-1};
    std::atomic<bool> running_{false};
    std::thread     accept_thread_;
};
```

Each accepted connection gets its own `std::thread` running `HandleClient`. Threads are
detached; the socket fd is closed on handler exit. For the single-node use case (few
concurrent users) this is sufficient — no thread pool needed.

---

## `HostScheduler` Changes

Add to `HostScheduler`:

```cpp
void StartIpcServer(const std::string& socket_path = "/tmp/tapid.sock");
void StopIpcServer();

// Already exist — IpcServer calls these:
uint64_t SubmitToken(const float* data, size_t n);      // returns request_id
std::vector<float> FetchResult(uint64_t req_id,
                               std::chrono::milliseconds timeout);
HostCommandResult SendCommand(int gpu_id,
                              HostCommandType type,
                              const void* payload, size_t len,
                              std::chrono::milliseconds timeout);
```

`StartIpcServer` is called after `StartAll()` in the `tapid` main entry point (or test
binary). `StopIpcServer` is called in the shutdown path before `StopAll()`.

---

## `tapid` CLI Entry Point

New binary: `tapid` (thin wrapper around `HostScheduler` + `IpcServer`).

```
tapid start [--socket /tmp/tapid.sock] [--gpus 0,1,2,3]
tapid stop
tapid status
tapid ping
```

`tapid start` daemonizes (double-fork), writes PID to `/tmp/tapid.pid`, redirects
stdout/stderr to `/tmp/tapid.log`. Signal handlers: `SIGTERM` → graceful shutdown.

`tapid stop` reads `/tmp/tapid.pid`, sends `SIGTERM`.
`tapid status` sends `PING` to socket, prints latency + GPU count.
`tapid ping` same as status but exits 0/1 for scripting.

---

## Python `DaemonClient` (thin layer)

```python
# python/tapid/client.py
import socket, struct

MAGIC = 0x54415049
HDR = struct.Struct(">IBI")   # magic, type, payload_len

class DaemonClient:
    def __init__(self, socket_path="/tmp/tapid.sock"):
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.connect(socket_path)

    def submit(self, data: list[float]) -> int:
        """Send float array, return request_id."""
        ...

    def fetch(self, request_id: int, timeout_ms=5000) -> list[float]:
        """Block until result ready, return float array."""
        ...

    def set_pipeline(self, stages: list[StageDirective]): ...
    def update_directive(self, stage_idx: int, d: StageDirective): ...
    def update_config(self, field: ConfigField, value: int): ...
    def ping(self) -> float:
        """Returns round-trip latency in ms."""
        ...
```

No CUDA dependency. Pure Python sockets + struct.

---

## Concurrency Model

| Thread | Role |
|--------|------|
| `AcceptLoop` | blocks on `accept()`, spawns one `HandleClient` thread per connection |
| `HandleClient` (N) | reads request, dispatches, writes response; exits when client disconnects |
| `DataFeeder` | existing — feeds TokenInBuffer (unchanged) |
| `MoveOut` | existing — polls TokenOutBuffer, calls `ResultStore.Put` (unchanged) |
| `MemcpyMonitor` | existing — async D→H transfers (unchanged) |
| `HostCommandDecoder` GPU block | existing — processes HostCommandQueue (unchanged) |

`ResultStore` is already thread-safe (mutex + condvar). `SubmitToken` is the only new
shared path — needs a mutex or atomic counter for `request_id` generation if not already
present.

---

## Not in Scope

- TLS / authentication — single-node localhost socket; OS-level permissions sufficient
- Multi-GPU routing in `IpcServer` — `SendCommand` already takes `gpu_id`; initial
  implementation routes all data jobs to gpu 0, all config commands to specified gpu_id
- Job priority / fair queuing — FIFO via existing `FeedRequest` queue; scheduling is
  Phase 6 territory
- Remote socket (TCP) — Unix socket only; TCP upgrade is a config flag change, not an
  architecture change
