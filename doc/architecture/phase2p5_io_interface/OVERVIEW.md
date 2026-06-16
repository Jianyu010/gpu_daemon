# Phase 2.5 — Real I/O Interface

## Goal

Decouple the data path from the test harness. After this phase:

- External callers submit requests via `SubmitToken(request_id, data, n)`.
  `DataFeeder` is the pinned-buffer bridge — `SubmitToken` feeds its queue.
- `MoveOut` auto-saves each completed result to a `ResultStore` (in-RAM map keyed
  by `request_id`) before the `TokenOutBuffer` slot is recycled. Results are never
  lost to buffer overwrite.
- Callers retrieve results via `FetchResult(request_id)`, which blocks until the
  result is ready or a timeout elapses.
- `expert_id` is internal routing metadata, not exposed to callers. Output is
  identified by `request_id` only.
- `CompareResults` moves out of the production move-out path and remains only as
  a test utility.

This phase has no dependency on Phase 3 or later. It is inserted here because
Phase 3 is the first point where the hardcoded test harness became a real obstacle
to observable correctness.

## Status: CORE COMPLETE

The core Phase 2.5 bridge is implemented and hardware-smoked on Node_H200. The
current code provides `SubmitToken`, a feeder queue, request-id propagation,
shared `ResultStore`, and `FetchResult`. A focused Node_H200 E2E run on
2026-05-26 verified request-id based output retrieval across a pipeline switch:

```text
timeout 30s env TAPID_PHASE3_TWO_PIPELINE=1 ./build/tapid_test 0 1 2
RC=124
[Phase3 TwoPipeline] set_pipeline MatrixSum result=1 sample=2 expected=2 match=yes
[Phase3 TwoPipeline] set_pipeline ElemMul   result=1 sample=1 expected=1 match=yes
[Phase3 TwoPipeline] transition_observed=yes PASS=yes
```

`RC=124` is expected because the daemon is persistent and the harness uses
`timeout` to stop it.

Remaining items are hardening and API polish:

- validate `expert_hint` and `n_elements` before indexing/copying;
- report dropped/error requests explicitly instead of surfacing only timeouts;
- add bounded queues/stores or consume all generated self-test requests;
- replace the empty-vector timeout sentinel with a status-bearing result before
  external bindings depend on the API;
- move env-gated probes/self-test behavior out of production `main.cu`.

---

## Motivation

### Current coupling

| Component | Current | Required |
|---|---|---|
| `DataFeeder` | Loops forever, fills pinned buffer with `TEST_INPUT_VALUE = 1.0f` | Queue draining `SubmitToken` requests; caller provides data |
| `MoveDataToHostAndCompare` | DtoH copy → `CompareResults(data, TEST_OUTPUT_VALUE)` | DtoH copy → save to `ResultStore` by `request_id` |
| Output delivery | Logged to stdout, result discarded | Held in `ResultStore` until caller calls `FetchResult` |
| Output identifier | None (or `expert_id`, internal routing detail) | `request_id` assigned by caller at `SubmitToken` time |

### Why results must be auto-saved

`TokenOutBuffer` is a fixed-size ring. `MoveOut` recycles each slot immediately after
DtoH copy. If the caller is not ready to receive at that exact moment, the result is
lost. The `ResultStore` decouples the fast GPU-driven recycle from the slower
caller-driven fetch.

### Why `expert_id` is wrong as output identifier

Expert routing is a pipeline-internal concern. In an LLM inference pipeline, the caller
submits a token and receives a result — which expert processed it is irrelevant and will
not be meaningful as the pipeline evolves toward full transformer stages.

---

## Design

### `request_id` Propagation

Add `request_id` to `TokenInBuffer` and `TokenOutBuffer`. `InitOutBuffer` in `JobIssuer`
copies `ti->request_id → to->request_id`, matching how `expert` is already propagated.
`MoveOut` reads `this_to->request_id` to key the result in `ResultStore`.

```
SubmitToken(req_id=42, data, n)
  → feeder queue: {req_id=42, data, n, expert_hint}
       │
DataFeeder thread
  → TokenInBuffer.request_id = 42
  → TokenInBuffer.expert     = expert_hint   (routing; internal)
       │
GPU pipeline (JobIssuer copies request_id to TokenOutBuffer)
       │
MoveOut
  → DtoH copy → result[]
  → cudaMemset (recycle buffer)
  → ResultStore[42] = move(result)
  → notify FetchResult waiters
```

### `ResultStore`

```cpp
// include/result_store.cuh (or device_agent.cuh)

class ResultStore {
public:
    void Put(uint64_t request_id, std::vector<float> result);
    // Blocks until result is available or timeout elapses.
    // Returns empty vector on timeout.
    std::vector<float> Fetch(uint64_t request_id,
                             std::chrono::milliseconds timeout);
private:
    std::mutex                              mu_;
    std::condition_variable                 cv_;
    std::unordered_map<uint64_t, std::vector<float>> store_;
};
```

`Put` is called from the `MoveOut` thread. `Fetch` is called from the caller's thread.
`Fetch` removes the entry on success (one-shot: each result consumed once).

### `SubmitToken`

```cpp
// include/host_scheduler.cuh
void HostScheduler::SubmitToken(uint64_t request_id,
                                const float* data,
                                size_t n_elements,
                                uint32_t expert_hint);
```

Enqueues a request into `DataFeeder`'s internal queue. Returns immediately.
`DataFeeder` thread drains the queue and copies data into the next `B_CLEANED`
`TokenInBuffer` slot, setting `request_id` and `expert` fields before marking
`B_READY`.

`DataFeeder` no longer loops on `TEST_INPUT_VALUE`. In production mode its queue
is fed entirely by `SubmitToken` calls.

### `FetchResult`

```cpp
// include/host_scheduler.cuh  (delegates to ResultStore)
std::vector<float> HostScheduler::FetchResult(uint64_t request_id,
                                               std::chrono::milliseconds timeout);
```

Caller blocks here until MoveOut saves the result or timeout fires. On timeout,
returns empty vector — caller can retry or treat as error.

### Self-test mode

`StartSelfTest()` generates synthetic requests with auto-incrementing
`request_id`, `TEST_INPUT_VALUE` data, and `expert_hint=1`, then submits them
through `SubmitToken`. This exercises the input side of the new path.

```
StartSelfTest() → SubmitToken(auto_id, 1.0f..., 1)
```

Current caveat: the production `main.cu` starts this loop automatically when no
Phase 3 probe env var is set, and the generated request IDs are not fetched.
That should move to an explicit harness/env flag before the API is treated as
stable.

`CompareResults` is retained as a public test utility on `DeviceAgent`, but the
production move-out path no longer calls it.

---

## What Does Not Change

- `FeedToken`, `DrainTokenQueue` — unchanged; DataFeeder calls them as before.
- `TokenInBuffer` / `TokenOutBuffer` ring state machine — unchanged.
- GPU pipeline, kernels, `JobIssuer`, daemons — unchanged.
- `MonitorAndMoveDataToHost` polling loop structure — unchanged.
- `cudaMemset` buffer recycle in `MoveDataToHost` — unchanged; fires before `Put`.
- `TEST_INPUT_VALUE` / `TEST_OUTPUT_VALUE` in `config.cuh` — kept for self-test.

---

## Dependency Graph

```
Phase 0  ──► Phase 1  ──► Phase 2  ──► Phase 2.5 (this)
                                              │
                                              ├──► Phase 3 (pipeline control)
                                              └──► Phase 5 (Python bindings — SubmitToken + FetchResult)
```

---

## Files Touched

```
include/buffer_types.cuh          — add request_id field to TokenInBuffer, TokenOutBuffer
include/result_store.cuh          — ResultStore class
include/device_agent.cuh          — MoveDataToHost decl; remove MoveDataToHostAndCompare
src/io_interface.cu               — ResultStore, SubmitToken/FetchResult, feeder, MoveDataToHost impls
include/host_scheduler.cuh        — SubmitToken(); FetchResult(); StartSelfTest()
src/host_scheduler.cu             — result-store wiring; StartFeederThread from LaunchAll()
src/scheduler_daemons.cu          — InitOutBuffer copies request_id (JobIssuer)
src/main.cu                       — env-gated E2E probes use SubmitToken + FetchResult
include/kernels/elem_mul.cuh      — ElemMul test kernel declaration
src/kernels/elem_mul.cu           — ElemMul test kernel implementation
```
