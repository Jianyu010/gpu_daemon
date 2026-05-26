# Phase 2.5 — Real I/O Interface

## Goal

Decouple the data path from the test harness. After this phase, `DeviceAgent` delivers
output to an external caller via a registered callback, and `HostScheduler` accepts
arbitrary input data through a public `SubmitToken` API. The internal `DataFeeder` and
`CompareResults` machinery moves to test-only scope — not called by the production path.

This phase has no dependency on Phase 3 (pipeline control) or later phases. It could
have been done after Phase 0. It is inserted here because Phase 3 is the first point
where distinguishable intermediate values matter and the lack of real output became
visible.

## Status: NOT STARTED

---

## Motivation

Currently the system is self-contained in a way that makes external use impossible:

| Component | Current behavior | Required behavior |
|---|---|---|
| `DataFeeder` | Fills all input with `TEST_INPUT_VALUE = 1.0f` forever | External caller provides arbitrary `float*` data |
| `MoveDataToHostAndCompare` | DtoH-copies, then calls `CompareResults(data, TEST_OUTPUT_VALUE)` | DtoH-copies, then delivers `vector<float>` to registered callback |
| `CompareResults` | Hardcoded constant comparison, logs PASS/FAIL | Stays in codebase as test utility; not called from production path |

This means any caller that wants to run real inference — including the Phase 5 Python
bindings — has nowhere to feed input or receive output.

---

## Design

### Output Side — `OutputCallback`

Add a callback type and setter to `DeviceAgent`:

```cpp
// include/device_agent.cuh

using OutputCallback =
    std::function<void(std::vector<float> result, int gpu_id, uint32_t expert_id)>;

class DeviceAgent {
public:
    void SetOutputCallback(OutputCallback cb);
    // ...
private:
    OutputCallback output_cb_;
};
```

`MoveDataToHostAndCompare` is renamed `MoveDataToHost` and modified:

```cpp
// src/device_agent.cu

void DeviceAgent::MoveDataToHost(float* src, size_t buf_size, uint32_t expert_id)
{
    const size_t n_elements = N_TOKEN_BUFFER * EXPERT_DIM_0;
    std::vector<float> result(n_elements);
    cudaMemcpy(result.data(), src, n_elements * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemset(src, 0, buf_size);   // recycle buffer — unchanged

    if (output_cb_) {
        output_cb_(std::move(result), gpu_, expert_id);
    }
}
```

`MonitorAndMoveDataToHost` passes `expert_id` from `this_to->expert` so the callback
can route by expert.

### Input Side — `SubmitToken`

Add a public method to `HostScheduler` that replaces `DataFeeder` for production use:

```cpp
// include/host_scheduler.cuh

class HostScheduler {
public:
    // Production path: caller provides data and target expert.
    // Routes to the eligible device with the shortest queue.
    // Blocks when all eligible device queues are full.
    void SubmitToken(const float* data, size_t n_elements, uint32_t expert_id);
    // ...
};
```

`SubmitToken` reuses the existing `FeedToken` / `DrainTokenQueue` / `TokenInBuffer`
path unchanged — it only bypasses the `DataFeeder` thread.

`StartDataFeeder` and `h_feed_data_` remain but are activated only in self-test mode
(e.g., `TAPID_SELFTEST=1` env flag or explicit `HostScheduler::StartSelfTest()` call).

### Test Mode vs Production Mode

```
Production mode (default):
  caller → SubmitToken(data, n, expert)
         → FeedToken (existing)
         → DrainTokenQueue → TokenInBuffer
         → GPU pipeline → TokenOutBuffer
         → MoveDataToHost → output_cb_(result, gpu, expert)
         → caller receives result

Self-test mode (TAPID_SELFTEST=1 or StartSelfTest()):
  DataFeeder thread → FeedToken(TEST_INPUT_VALUE, ..., expert=1)
  MoveDataToHost → output_cb_ if set, or CompareResults(data, TEST_OUTPUT_VALUE) as fallback
```

No production-path code changes for test mode. Test mode is purely additive.

### `CompareResults` Fate

`CompareResults` stays in `device_agent.cu`. It is a useful assertion primitive for tests:

```cpp
// Explicit test assertion — call directly in test harness, not from production path.
void DeviceAgent::CompareResults(const float* data, float target, size_t n);
```

Tests that currently rely on the green PASS/FAIL lines keep working by registering a
callback that calls `CompareResults` explicitly, or by calling `StartSelfTest()`.

---

## Expert ID Propagation Fix

`MoveDataToHostAndCompare` currently ignores `expert_id` — it does not read
`this_to->expert` before delivering output. `MoveDataToHost` must propagate
`this_to->expert` to the callback so the caller can route results.

`TokenOutBuffer.expert` is already set by `InitOutBuffer` in the JobIssuer
(`to->expert = ti->expert`), so the field is valid at MoveOut time.

---

## What Does Not Change

- `FeedToken`, `DrainTokenQueue`, `TokenInBuffer` ring — unchanged.
- GPU pipeline, kernels, `JobIssuer`, `ScoreBoardWatcher` — unchanged.
- `TEST_INPUT_VALUE` / `TEST_OUTPUT_VALUE` in `config.cuh` — kept for self-test.
- `MonitorAndMoveDataToHost` polling loop structure — unchanged.
- `cudaMemset` buffer recycle in `MoveDataToHost` — unchanged.
- Buffer state machine (`B_READY → B_INUSE → B_CLEANED`) — unchanged.

---

## Dependency Graph

```
Phase 0  ──► Phase 1  ──► Phase 2  ──► Phase 2.5 (this)
                                              │
                                              ▼
                                         Phase 3
                                         Phase 5 (Python bindings — needs SubmitToken + OutputCallback)
```

Phase 2.5 must land before Phase 5. It has no dependency on Phase 3 or Phase 4.

---

## Files Touched

```
include/device_agent.cuh          — OutputCallback type; SetOutputCallback(); remove MoveDataToHostAndCompare decl
src/device_agent.cu               — MoveDataToHost() replaces MoveDataToHostAndCompare(); SetOutputCallback() impl
include/host_scheduler.cuh        — SubmitToken() declaration; StartSelfTest() declaration
src/host_scheduler.cu             — SubmitToken() impl; DataFeeder gated on self-test flag
src/main.cu                       — wire OutputCallback in non-self-test path (print or no-op)
include/config.cuh                — TEST_INPUT_VALUE / TEST_OUTPUT_VALUE annotated as test-only
```
