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
- `DataFeeder` (self-test loop) and `CompareResults` move to self-test scope.

This phase has no dependency on Phase 3 or later. It is inserted here because
Phase 3 is the first point where the hardcoded test harness became a real obstacle
to observable correctness.

## Status: NOT STARTED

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
  → DataFeederQueue: {req_id=42, data, n, expert_hint}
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

`StartSelfTest()` activates the old `DataFeeder` loop: generates synthetic requests
with auto-incrementing `request_id`, `TEST_INPUT_VALUE` data, `expert_hint=1`.
After each batch, self-test code calls `FetchResult` and runs `CompareResults`
against `TEST_OUTPUT_VALUE`. Self-test exercises the full new path.

```
TAPID_SELFTEST=1 → StartSelfTest() → SubmitToken(auto_id, 1.0f..., 1)
                                    → FetchResult(auto_id) → CompareResults(data, 2.0f)
```

`CompareResults` is retained as a public test utility on `DeviceAgent`.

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
include/device_agent.cuh          — ResultStore class; MoveDataToHost decl; remove MoveDataToHostAndCompare
src/device_agent.cu               — MoveDataToHost impl; ResultStore Put/Fetch
include/host_scheduler.cuh        — SubmitToken(); FetchResult(); StartSelfTest()
src/host_scheduler.cu             — SubmitToken enqueue; DataFeeder drains queue; StartSelfTest
src/scheduler_daemons.cu          — InitOutBuffer copies request_id (JobIssuer)
src/main.cu                       — wire SubmitToken + FetchResult; TAPID_SELFTEST gate
include/config.cuh                — annotate TEST_* constants as self-test only
```
