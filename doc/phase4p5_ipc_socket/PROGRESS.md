# Phase 4.5 Progress

**Status: NOT STARTED**

---

## Implementation Checklist

### Wire Protocol (include/ipc_protocol.h)
- [ ] `#include "buffer_types.cuh"` — reuse `StageDirective`/`SetPipelinePayload`/`UpdateDirectivePayload`/`UpdateConfigPayload` verbatim; DO NOT redefine
- [ ] `IPC_MAGIC` constant (`0x54415049`)
- [ ] `RequestType` enum (SubmitToken, SetPipeline, UpdateDirective, UpdateConfig, FetchResult, Ping, Shutdown)
- [ ] `ResponseStatus` enum (Ok, Timeout, Error, Pong)
- [ ] `RequestHeader` struct (magic u32, type u8, _pad[3], payload_len u32) — 12 B
- [ ] `ResponseHeader` struct (magic u32, status u8, _pad[3], payload_len u32) — 12 B
- [ ] `SubmitTokenPayload` struct (request_id u64, expert_hint u32, n_floats u32, data[] follows)
- [ ] `FetchResultRequest` struct (request_id u64, timeout_ms u32)
- [ ] `FetchResultResponse` struct (request_id u64, n_floats u32, data[] follows)

### IpcServer (src/ipc_server.cu + include/ipc_server.cuh)
- [ ] `IpcServer` class declaration in `ipc_server.cuh`
- [ ] Constructor: takes `HostScheduler*` + socket path
- [ ] `Start()`: creates Unix socket, binds, listens, spawns `AcceptLoop` thread
- [ ] `Stop()`: sets `running_ = false`, closes server fd, unlinks socket file, joins thread
- [ ] `AcceptLoop()`: blocks on `accept()`, spawns detached `HandleClient` thread per connection
- [ ] `HandleClient(fd)`: read-dispatch-write loop until client disconnects
- [ ] `ReadFrame(fd, type, payload)`: read header + payload with partial-read handling
- [ ] `WriteFrame(fd, status, data, len)`: write header + payload atomically
- [ ] Dispatch `SubmitToken` → `sched_->SubmitToken(request_id, data, n_floats, expert_hint)` (void) → ack OK
- [ ] Dispatch `FetchResult` → `sched_->FetchResult(request_id, timeout)` → OK+data, or TIMEOUT on empty
- [ ] Dispatch `SetPipeline` → `sched_->set_pipeline(stages, timeout)` → `WriteResult`
- [ ] Dispatch `UpdateDirective` → `sched_->update_directive(stage_idx, directive, timeout)` → `WriteResult`
- [ ] Dispatch `UpdateConfig` → `sched_->update_config(field, value, timeout)` → `WriteResult`
- [ ] `WriteResult(fd, HostCommandResult)` helper — Ok→OK, else→ERROR+name
- [ ] Dispatch `Ping` → write `PONG` response
- [ ] Dispatch `Shutdown` → ack OK, call `sched_->Stop()`, close connection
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
- [ ] `python/tapid/__init__.py` — re-export `DaemonClient`, `StageDirective`, `FuncType`, `DirectiveType`, `ConfigField`
- [ ] `python/tapid/client.py` — `DaemonClient` class (connect, submit, fetch, set_pipeline, update_directive, update_config, ping); 12-byte `HDR = struct.Struct("=IB3xI")`
- [ ] `python/tapid/types.py` — `FuncType` (7 values), `DirectiveType`, `StageDependency`, `ConfigField` IntEnums; `StageDirective` dataclass
- [ ] `python/tapid/protocol.py` — `pack_stage`/`unpack_stage` (20-byte `=BBBB4I`), `MAX_PIPELINE_STAGES=16`, `STAGE_SIZE` assert
- [ ] `python/setup.py` or `pyproject.toml` — installable package, no C extension needed

### Tests
- [ ] `tests/ipc_roundtrip_test` — C++ test: start IpcServer, connect raw socket, send PING, verify PONG
- [ ] `tests/ipc_submit_fetch_test` — C++ test: submit token, fetch result, verify values match self-test data
- [ ] `tests/test_daemon_client.py` — Python test: `DaemonClient.ping()`, `submit` + `fetch` roundtrip
- [ ] `tests/test_protocol_abi.py` — Python test: `STAGE_SIZE == 20`, `unpack_stage(pack_stage(s)) == s`, header == 12 B
- [ ] C++ `static_assert` already guards `sizeof(StageDirective)==20` and `SetPipelinePayload==324` — confirm Python matches by sending one `set_pipeline` and reading back via pipeline status

### Verification
- [ ] `tapid start` daemonizes, `/tmp/tapid.pid` written
- [ ] `tapid ping` returns <1 ms on localhost
- [ ] Python `DaemonClient` submits 1 job, receives correct GPU result
- [ ] Multiple concurrent Python clients do not corrupt results (ResultStore keyed by request_id)
- [ ] `tapid stop` triggers clean shutdown (no hung threads, no zombie GPU process)
