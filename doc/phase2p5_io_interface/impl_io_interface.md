# Phase 2.5 — I/O Interface Design

## Why Now

The `CompareResults` / `DataFeeder` coupling existed from Phase 0 as a minimal
correctness check. It was never load-bearing design — it just kept the system
observable during early development. Every phase up to and including Phase 3 worked
around it. Phase 5 (Python bindings) cannot: it needs a real callback to receive
output, and a real API to submit input.

The fix is small. All the infrastructure already exists. This phase only re-plumbs
the last mile on both sides.

---

## Output Path: From DtoH Copy to Caller Callback

### Current path

```
MonitorAndMoveDataToHost
  └─► MoveDataToHostAndCompare(this_to->matrix, BUFFER_SIZE)
        ├─ cudaMemcpy → h_data[]
        ├─ cudaMemset (recycle)
        └─ CompareResults(h_data.data(), TEST_OUTPUT_VALUE, n_elements)
               └─ logs "✅ PASS" or "❌ FAIL"
                  result never leaves DeviceAgent
```

### New path

```
MonitorAndMoveDataToHost
  └─► MoveDataToHost(this_to->matrix, BUFFER_SIZE, this_to->expert)
        ├─ cudaMemcpy → result[]       (same)
        ├─ cudaMemset (recycle)        (same)
        └─ output_cb_(move(result), gpu_, expert_id)
               └─ caller receives vector<float>
```

Buffer recycle (`cudaMemset`) stays in `MoveDataToHost` before the callback fires.
This keeps buffer turnover decoupled from how long the caller takes to consume output.

### `OutputCallback` contract

```cpp
using OutputCallback =
    std::function<void(std::vector<float> result, int gpu_id, uint32_t expert_id)>;
```

- Called on the `MoveOut` thread. Caller must not block for long — buffer is already
  recycled (zeroed) before callback fires, so no re-entry hazard on `this_to`, but
  a long callback delays the next `MonitorAndMoveDataToHost` iteration.
- `result` is moved in: caller owns the vector. No shared ownership, no copy.
- `gpu_id` and `expert_id` let the caller route results without inspecting buffer
  headers directly.
- `output_cb_` is checked for null before calling. If no callback is registered,
  output is silently dropped (identical to current behavior for non-test callers).

### Self-test fallback

Test code that still wants the green PASS/FAIL lines registers an explicit callback:

```cpp
agent->SetOutputCallback([&](std::vector<float> result, int gpu, uint32_t expert) {
    agent->CompareResults(result.data(), TEST_OUTPUT_VALUE, result.size());
});
```

`CompareResults` is now a public test utility, not called from the production path.

---

## Input Path: From DataFeeder Thread to `SubmitToken`

### Current `DataFeeder`

`StartDataFeeder` in `HostScheduler`:
1. Allocates pinned `h_feed_data_` filled with `TEST_INPUT_VALUE = 1.0f`.
2. Spawns a thread that loops forever, calling `FeedToken(h_feed_data_, ...)` in bursts.
3. Expert is hardcoded to `hot_expert = 1u`.

This works for self-testing but cannot be used from external callers.

### New `SubmitToken`

```cpp
void HostScheduler::SubmitToken(const float* data, size_t n_elements, uint32_t expert_id)
{
    // Identical device-routing logic as DataFeeder's inner loop.
    int eligible[N_DEVICES];
    int n_eligible = 0;
    for (int d = 0; d < (int)N_DEVICES; d++) {
        if (h_router_map_->expert_to_devices[expert_id][d])
            eligible[n_eligible++] = d;
    }
    if (n_eligible == 0) return;   // expert not mapped to any device

    int target = eligible[0];
    size_t min_q = agents_[eligible[0]]->TokenQueueSize();
    for (int j = 1; j < n_eligible; j++) {
        size_t q = agents_[eligible[j]]->TokenQueueSize();
        if (q < min_q) { min_q = q; target = eligible[j]; }
    }
    agents_[target]->FeedToken(data, n_elements, expert_id);
}
```

`FeedToken` already handles backpressure: it blocks until a `B_CLEANED` slot is
available. `SubmitToken` inherits that behavior.

### `DataFeeder` becomes self-test only

`StartDataFeeder` is renamed `StartSelfTest` and called only when the caller opts in:

```cpp
// main.cu — self-test mode
if (getenv("TAPID_SELFTEST")) {
    scheduler->StartSelfTest();
} else {
    // Production: caller drives input via SubmitToken
    scheduler->SubmitToken(my_data, n_elements, expert_id);
}
```

`LaunchAll()` no longer calls `StartDataFeeder`. The `h_feed_data_` pinned buffer is
allocated only if `StartSelfTest()` is called.

---

## Expert ID Through MoveOut

`TokenOutBuffer.expert` is set by `InitOutBuffer` in the JobIssuer:

```cuda
// scheduler_daemons.cu — JobIssuer, InitOutBuffer
to->expert = ti->expert;
```

So at MoveOut time, `this_to->expert` already holds the correct expert id. The only
required change is to read it and pass it through:

```cpp
// MonitorAndMoveDataToHost (before)
MoveDataToHostAndCompare(this_to->matrix, BUFFER_SIZE);

// MonitorAndMoveDataToHost (after)
MoveDataToHost(this_to->matrix, BUFFER_SIZE, this_to->expert);
```

No GPU-side changes needed.

---

## Thread Safety

`SetOutputCallback` should be called before `StartMoveOut`. If called after (dynamic
reconfiguration), the caller must ensure `output_cb_` assignment is visible to the
`MoveOut` thread. A simple `std::mutex` around `output_cb_` read/write is sufficient
since callbacks are infrequent compared to GPU compute cycles.

`SubmitToken` is safe to call from multiple threads: it holds the existing
`token_queue_mutex_` inside `FeedToken`. No additional locking needed at the
`SubmitToken` level.

---

## Interface Contract Summary

```
HostScheduler::SubmitToken(data, n, expert)
  → Thread-safe. Blocks on full queue. Caller owns data buffer.

DeviceAgent::SetOutputCallback(cb)
  → Call before StartMoveOut. cb fires on MoveOut thread.
  → cb receives: vector<float> (moved), int gpu_id, uint32_t expert_id.
  → cb must not block for extended periods.
  → null cb = silent drop.

DeviceAgent::CompareResults(data, target, n)
  → Test utility. Public. Not called from production path.

HostScheduler::StartSelfTest()
  → Activates DataFeeder thread with TEST_INPUT_VALUE / hot_expert = 1.
  → Mutually exclusive with SubmitToken by convention (not enforced).
```
