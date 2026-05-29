# Phase 4.5 Progress

**Status: COMPLETE** — verified on Node_H200 (L20X, CUDA 13.0, sm_89, 3× GPU), 2026-05-29.

---

## Implementation Checklist

### Wire Protocol (include/ipc_protocol.h)
- [x] `#include "buffer_types.cuh"` — reuse `StageDirective`/`SetPipelinePayload`/`UpdateDirectivePayload`/`UpdateConfigPayload` verbatim; DO NOT redefine
- [x] `IPC_MAGIC` constant (`0x54415049`)
- [x] `RequestType` enum (SubmitToken, SetPipeline, UpdateDirective, UpdateConfig, FetchResult, Ping, Shutdown)
- [x] `ResponseStatus` enum (Ok, Timeout, Error, Pong)
- [x] `RequestHeader` struct (magic u32, type u8, _pad[3], payload_len u32) — 12 B
- [x] `ResponseHeader` struct (magic u32, status u8, _pad[3], payload_len u32) — 12 B
- [x] `SubmitTokenPayload` struct (request_id u64, expert_hint u32, n_floats u32, data[] follows)
- [x] `FetchResultRequest` struct (request_id u64, timeout_ms u32)
- [x] `FetchResultResponse` struct (request_id u64, n_floats u32, data[] follows)

### IpcServer (src/ipc_server.cu + include/ipc_server.cuh)
- [x] `IpcServer` class declaration in `ipc_server.cuh`
- [x] Constructor: takes `HostScheduler*` + socket path
- [x] `Start()`: creates Unix socket, binds, listens, spawns `AcceptLoop` thread
- [x] `Stop()`: sets `running_ = false`, closes server fd, unlinks socket file, joins thread
- [x] `AcceptLoop()`: blocks on `accept()`, spawns detached `HandleClient` thread per connection
- [x] `HandleClient(fd)`: read-dispatch-write loop until client disconnects
- [x] `ReadFrame(fd, type, payload)`: read header + payload with partial-read handling
- [x] `WriteFrame(fd, status, data, len)`: write header + payload atomically
- [x] Dispatch `SubmitToken` → `sched_->SubmitToken(request_id, data, n_floats, expert_hint)` (void) → ack OK
- [x] Dispatch `FetchResult` → `sched_->FetchResult(request_id, timeout)` → OK+data, or TIMEOUT on empty
- [x] Dispatch `SetPipeline` → `sched_->set_pipeline(stages, timeout)` → `WriteResult`
- [x] Dispatch `UpdateDirective` → `sched_->update_directive(stage_idx, directive, timeout)` → `WriteResult`
- [x] Dispatch `UpdateConfig` → `sched_->update_config(field, value, timeout)` → `WriteResult`
- [x] `WriteResult(fd, HostCommandResult)` helper — Ok→OK, else→ERROR+name
- [x] Dispatch `Ping` → write `PONG` response
- [x] Dispatch `Shutdown` → ack OK, call `sched_->Stop()`, close connection
- [x] Error frame on unknown type or malformed payload

### HostScheduler Changes (host_scheduler.cu / .cuh)
- [x] Add `IpcServer` member (owned, nullable)
- [x] `StartIpcServer(socket_path)` — called after `StartAll()`
- [x] `StopIpcServer()` — called before `StopAll()`
- [x] Verify `SubmitToken` is thread-safe (request_id generation under mutex or atomic)
- [x] Verify `FetchResult` is thread-safe (ResultStore already uses condvar)

### `tapid` CLI Binary (src/tapid_main.cu)
- [x] Parse args: `start`, `stop`, `status`, `ping`
- [x] `start`: init `HostScheduler`, call `StartAll()`, `StartIpcServer()`, write PID to `/tmp/tapid.pid`, install `SIGTERM` handler
- [x] `stop`: read PID from `/tmp/tapid.pid`, send `SIGTERM`
- [x] `status` / `ping`: connect to socket, send PING, print latency
- [x] Graceful shutdown on SIGTERM: `StopIpcServer()`, `StopAll()`, unlink PID file

### Python Client (python/tapid/)
- [x] `python/tapid/__init__.py` — re-export `DaemonClient`, `StageDirective`, `FuncType`, `DirectiveType`, `ConfigField`
- [x] `python/tapid/client.py` — `DaemonClient` class (connect, submit, fetch, set_pipeline, update_directive, update_config, ping); 12-byte `HDR = struct.Struct("=IB3xI")`
- [x] `python/tapid/types.py` — `FuncType` (7 values), `DirectiveType`, `StageDependency`, `ConfigField` IntEnums; `StageDirective` dataclass
- [x] `python/tapid/protocol.py` — `pack_stage`/`unpack_stage` (20-byte `=BBBB4I`), `MAX_PIPELINE_STAGES=16`, `STAGE_SIZE` assert
- [x] `python/setup.py` or `pyproject.toml` — installable package, no C extension needed

### Tests
- [x] `tests/ipc_e2e_runner.cu` — single C++ runner with `--case`/`--all`; covers all four cases below (replaces the originally-planned separate `ipc_roundtrip_test`/`ipc_submit_fetch_test`)
  - [x] `ping` — connect raw socket, send PING, verify PONG + measure rtt
  - [x] `submit-fetch` — submit a full token batch (67,108,864 floats, expert 1), fetch result, verify n_floats and request_id
  - [x] `update-config` — valid update → Ok, restore → Ok, zero value → Error(InvalidPayload)
  - [x] `set-pipeline` — 1-stage Gemm via 324-byte SetPipelinePayload wire path → Ok
- [x] `python/tests/test_daemon_client.py` — live Python test: `DaemonClient.ping()`, `update_config` round-trip, `submit` + `fetch` roundtrip
- [x] `python/tests/test_protocol_abi.py` — Python ABI guard: `STAGE_SIZE == 20`, header == 12 B, `unpack_stage(pack_stage(s)) == s`, frozen enum values
- [x] C++ `static_assert` guards `sizeof(StageDirective)==20`, `SetPipelinePayload==324`, and (new) all packed IPC header/payload sizes

### Verification (Node_H200, L20X sm_89, CUDA 13.0, 3× GPU, 2026-05-29)
- [x] `make ipc-e2e tapid all phase4-e2e ARCH=sm_89` — all targets build clean
- [x] `ipc_e2e_runner 0 1 2 --all` → ping/submit-fetch/update-config/set-pipeline **ALL PASS** (submit-fetch returned 122880 floats, first=2.000)
- [x] `tapid start 0 1 2 --socket /tmp/tapid.sock` runs as service, writes `/tmp/tapid.pid`, binds socket
- [x] `tapid ping`/`tapid status` return PONG at ~0.04–0.10 ms on localhost
- [x] Python `DaemonClient` over the live daemon: ping + update_config + submit(268 MB)/fetch → **ALL PASS**, correct GPU result
- [x] `tapid stop` → SIGTERM → graceful shutdown: socket + PID file removed, GPUs freed (0 MiB), no zombie process
- [x] Phase 4 regression (`phase4_e2e_runner --all`) still PASS with IpcServer linked in
- [ ] Concurrent multi-client stress (multiple simultaneous `DaemonClient`s) — not yet exercised; ResultStore is request_id-keyed and HandleClient is per-thread, but concurrency under load remains unverified

---

## Notes / Findings

- **ABI bug caught at compile time:** the first build failed a `static_assert` —
  `IpcFetchResultRequest`/`IpcFetchResultResponse` (`uint64 + uint32`) padded to 16 bytes
  under natural alignment, but the Python client packs them as 12 bytes (`=QI`). Fixed by
  wrapping all IPC header/payload structs in `#pragma pack(push,1)`. The buffer_types.cuh
  control-plane payloads needed no packing (their sizes are already multiples of 4-byte
  alignment: StageDirective=20, SetPipelinePayload=324, UpdateConfigPayload=8).
- **Scheduler API names** differ from the early design sketch: real lifecycle is
  `Initialize` / `LaunchAll` / `Shutdown` (not `Init`/`StartAll`/`StopAll`). `IpcServer`
  and `tapid_main` use the real names.
- **Daemon init is slow** (~seconds: dummy expert weight generation for 3 GPUs). Clients
  must wait for the socket file to appear before connecting; `tapid status` is the
  readiness check.
- **Build wiring:** `main.cu` and `tapid_main.cu` both define `main()`. Makefile now keeps
  an `ENTRY_OBJS` set excluded from `LIB_CU_OBJS`; each binary links exactly one entrypoint.
