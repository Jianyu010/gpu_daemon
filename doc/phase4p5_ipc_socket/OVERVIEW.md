# Phase 4.5 — IPC Socket Service

## Goal

Turn tapid into a persistent service process reachable via Unix Domain Socket. A Python
client (or any process) connects, submits jobs and config commands, and receives results
— without embedding the CUDA runtime in the client process.

After this phase: `tapid` is a daemon. Python calls `DaemonClient.connect()`, submits a
pipeline + data, and blocks until GPU result arrives over the socket.

## Status: COMPLETE

Verified on Node_H200 (L20X sm_89, CUDA 13.0, 3× GPU), 2026-05-29. `ipc_e2e_runner --all`
→ 9/9 PASS (every request type + error/edge/concurrency); `tapid` daemon start/ping/status/
stop clean; Python `DaemonClient` submit(268 MB)/fetch returns correct GPU result. See
[PROGRESS.md](PROGRESS.html) for the full checklist and verification record.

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
│          dispatch → scheduler SubmitToken /          │
│                     set_pipeline / update_config      │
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
| `SUBMIT_TOKEN`     | 0x01 | `{request_id: uint64, expert_hint: uint32, n_floats: uint32, data: float[n_floats]}` |
| `SET_PIPELINE`     | 0x02 | `SetPipelinePayload` = `{n_stages: uint32, stages: StageDirective[16]}` (324 B fixed) |
| `UPDATE_DIRECTIVE` | 0x03 | `UpdateDirectivePayload` = `{stage_idx: uint32, directive: StageDirective}` (24 B) |
| `UPDATE_CONFIG`    | 0x04 | `UpdateConfigPayload` = `{field: uint32, value: uint32}` (8 B) |
| `FETCH_RESULT`     | 0x05 | `{request_id: uint64, timeout_ms: uint32}` |
| `PING`             | 0x06 | empty |
| `SHUTDOWN`         | 0x07 | empty (admin only — can gate on uid check) |

`StageDirective`, `SetPipelinePayload`, `UpdateDirectivePayload`, `UpdateConfigPayload`
are the **exact structs from `buffer_types.cuh`** — copied verbatim onto the wire. The
in-process command payload format and the socket payload format are byte-identical, so
the server does zero re-serialization: it casts the payload bytes and hands them to the
scheduler. `StageDirective` is a fixed 20-byte ABI (`static_assert` enforced).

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

For `SUBMIT_TOKEN`: scheduler `SubmitToken` returns `void` (fire-and-forget — copies data,
queues, returns immediately). Server replies `OK` with empty payload as an ack. The client
already holds the `request_id` it sent; no echo needed. Correlation happens later via
`FETCH_RESULT` keyed on that same `request_id`.

For `SET_PIPELINE` / `UPDATE_DIRECTIVE` / `UPDATE_CONFIG`: scheduler methods return
`HostCommandResult` (`Ok=1`, `InvalidType=2`, `InvalidPayload=3`, `Timeout=4`). Server maps
`Ok` → status `OK`, anything else → status `ERROR` with the result name in the payload.

For `FETCH_RESULT` OK response: payload = `{request_id: uint64, n_floats: uint32, data: float[n_floats]}`.
Empty result vector from `FetchResult` (timeout) → status `TIMEOUT`.

---

## New Files

```
src/ipc_server.cu        — IpcServer: accept loop, per-client handler, frame codec
include/ipc_server.cuh   — IpcServer class declaration
```

`IpcServer` is owned by `HostScheduler`. It holds a `HostScheduler*` and dispatches to its
existing public methods: `SubmitToken`, `FetchResult`, `set_pipeline`, `update_directive`,
`update_config`.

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
```

**These are the ONLY new methods on `HostScheduler`.** Everything IpcServer dispatches to
already exists and is already scheduler-level (fans out to devices internally — no per-GPU
routing in the IPC layer):

```cpp
// EXISTING — exact current signatures from host_scheduler.cuh:
void SubmitToken(uint64_t request_id, const float* data,
                 size_t n_elements, uint32_t expert_hint);          // returns void

std::vector<float> FetchResult(uint64_t request_id,
                               std::chrono::milliseconds timeout);

HostCommandResult set_pipeline(const std::vector<StageDirective>& stages,
                               std::chrono::milliseconds timeout);

HostCommandResult update_directive(uint32_t stage_idx,
                                   const StageDirective& directive,
                                   std::chrono::milliseconds timeout);

HostCommandResult update_config(ConfigField field, uint32_t value,
                                std::chrono::milliseconds timeout);
```

`StartIpcServer` is called after `LaunchAll()` in the `tapid` main entry point (or test
binary). `StopIpcServer` is called inside `Shutdown()` (which calls it first, before
tearing down the feeder and devices). Real scheduler lifecycle methods are
`Initialize` / `LaunchAll` / `Shutdown`.

**No `DeviceAgent::SendCommand` call from IpcServer.** `set_pipeline`/`update_directive`/
`update_config` already do the per-device fan-out with bounded retry. IpcServer stays
device-agnostic.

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

    def submit(self, request_id: int, data: list[float],
               expert_hint: int = 0) -> None:
        """Send float array tagged with caller-chosen request_id. Fire-and-forget;
        result retrieved later via fetch(request_id)."""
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

`ResultStore` is already thread-safe (mutex + condvar). `request_id` is **client-supplied**
(not server-generated) — the client owns uniqueness within its session, so no server-side
ID counter is needed. Verify `SubmitToken`'s feeder-queue enqueue is mutex-guarded for
concurrent callers (multiple `HandleClient` threads may call it at once).

---

## Not in Scope

- TLS / authentication — single-node localhost socket; OS-level permissions sufficient
- Multi-GPU routing in `IpcServer` — scheduler methods (`SubmitToken` with `expert_hint`,
  `set_pipeline`/`update_config` fan-out) already own device placement; IpcServer is
  device-agnostic and forwards the `expert_hint` the client supplies
- Job priority / fair queuing — FIFO via existing feeder queue; scheduling is
  Phase 6 territory
- Remote socket (TCP) — Unix socket only; TCP upgrade is a config flag change, not an
  architecture change
