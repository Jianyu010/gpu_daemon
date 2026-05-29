# Phase 4.5 Progress

**Status: NOT STARTED**

---

## Implementation Checklist

### Wire Protocol (include/ipc_protocol.h)
- [ ] `IPC_MAGIC` constant (`0x54415049`)
- [ ] `RequestType` enum (SUBMIT_TOKEN, SET_PIPELINE, UPDATE_DIRECTIVE, UPDATE_CONFIG, FETCH_RESULT, PING, SHUTDOWN)
- [ ] `ResponseStatus` enum (OK, TIMEOUT, ERROR, PONG)
- [ ] `RequestHeader` struct (magic, type, payload_len)
- [ ] `ResponseHeader` struct (magic, status, payload_len)
- [ ] `SubmitTokenPayload` struct (request_id, n_floats, data[])
- [ ] `FetchResultPayload` struct (request_id, timeout_ms)
- [ ] `FetchResultResponse` struct (request_id, n_floats, data[])

### IpcServer (src/ipc_server.cu + include/ipc_server.cuh)
- [ ] `IpcServer` class declaration in `ipc_server.cuh`
- [ ] Constructor: takes `HostScheduler*` + socket path
- [ ] `Start()`: creates Unix socket, binds, listens, spawns `AcceptLoop` thread
- [ ] `Stop()`: sets `running_ = false`, closes server fd, unlinks socket file, joins thread
- [ ] `AcceptLoop()`: blocks on `accept()`, spawns detached `HandleClient` thread per connection
- [ ] `HandleClient(fd)`: read-dispatch-write loop until client disconnects
- [ ] `ReadFrame(fd, type, payload)`: read header + payload with partial-read handling
- [ ] `WriteFrame(fd, status, data, len)`: write header + payload atomically
- [ ] Dispatch `SUBMIT_TOKEN` → `sched_->SubmitToken()`
- [ ] Dispatch `FETCH_RESULT` → `sched_->FetchResult()`
- [ ] Dispatch `SET_PIPELINE` → `sched_->SendCommand(SET_PIPELINE, ...)`
- [ ] Dispatch `UPDATE_DIRECTIVE` → `sched_->SendCommand(UPDATE_DIRECTIVE, ...)`
- [ ] Dispatch `UPDATE_CONFIG` → `sched_->SendCommand(UPDATE_CONFIG, ...)`
- [ ] Dispatch `PING` → write `PONG` response
- [ ] Dispatch `SHUTDOWN` → call `sched_->Stop()`
- [ ] Error frame on unknown type or malformed payload

### HostScheduler Changes (host_scheduler.cu / .cuh)
- [ ] Add `IpcServer` member (owned, nullable)
- [ ] `StartIpcServer(socket_path)` — called after `StartAll()`
- [ ] `StopIpcServer()` — called before `StopAll()`
- [ ] Verify `SubmitToken` is thread-safe (request_id generation under mutex or atomic)
- [ ] Verify `FetchResult` is thread-safe (ResultStore already uses condvar)

### `tapid` CLI Binary (src/tapid_main.cu)
- [ ] Parse args: `start`, `stop`, `status`, `ping`
- [ ] `start`: init `HostScheduler`, call `StartAll()`, `StartIpcServer()`, write PID to `/tmp/tapid.pid`, install `SIGTERM` handler
- [ ] `stop`: read PID from `/tmp/tapid.pid`, send `SIGTERM`
- [ ] `status` / `ping`: connect to socket, send PING, print latency
- [ ] Graceful shutdown on SIGTERM: `StopIpcServer()`, `StopAll()`, unlink PID file

### Python Client (python/tapid/)
- [ ] `python/tapid/__init__.py` — re-export `DaemonClient`, `StageDirective`, `ConfigField`
- [ ] `python/tapid/client.py` — `DaemonClient` class (connect, submit, fetch, set_pipeline, update_directive, update_config, ping)
- [ ] `python/tapid/types.py` — `StageDirective` dataclass, `ConfigField` IntEnum, `FuncType` IntEnum, `TilingStrategy` IntEnum
- [ ] `python/tapid/protocol.py` — frame encode/decode helpers (struct-based, no deps)
- [ ] `python/setup.py` or `pyproject.toml` — installable package, no C extension needed

### Tests
- [ ] `tests/ipc_roundtrip_test` — C++ test: start IpcServer, connect raw socket, send PING, verify PONG
- [ ] `tests/ipc_submit_fetch_test` — C++ test: submit token, fetch result, verify values match self-test data
- [ ] `tests/test_daemon_client.py` — Python test: `DaemonClient.ping()`, `submit` + `fetch` roundtrip

### Verification
- [ ] `tapid start` daemonizes, `/tmp/tapid.pid` written
- [ ] `tapid ping` returns <1 ms on localhost
- [ ] Python `DaemonClient` submits 1 job, receives correct GPU result
- [ ] Multiple concurrent Python clients do not corrupt results (ResultStore keyed by request_id)
- [ ] `tapid stop` triggers clean shutdown (no hung threads, no zombie GPU process)
