# Phase 2.5 — I/O Interface Design

## Why Now

`CompareResults` / hardcoded `DataFeeder` existed from Phase 0 as minimal observability.
Phase 5 (Python bindings) cannot work around them: it needs to submit real data and
receive identified results. Phase 2.5 re-plumbs the last mile on both sides with
minimal invasiveness to the GPU pipeline.

---

## `request_id` — The Correlation Key

Every token submission gets a caller-assigned `uint64_t request_id`. This id flows:

```
SubmitToken(req_id, data, n, expert_hint)
    │
    ▼
DataFeederQueue  {req_id, data_copy, n, expert_hint}
    │
DataFeeder thread
    │   TokenInBuffer.request_id = req_id
    │   TokenInBuffer.expert     = expert_hint
    ▼
GPU JobIssuer — InitOutBuffer:
    │   to->request_id = ti->request_id      ← new copy line
    │   to->expert     = ti->expert          ← already exists
    ▼
MoveOut thread — MoveDataToHost:
    │   DtoH copy → result[]
    │   cudaMemset(src)                      ← recycle before Put
    │   ResultStore.Put(req_id, move(result))
    ▼
FetchResult(req_id, timeout) → caller receives result
```

`expert_hint` remains on `TokenInBuffer` for device routing. It is not part of
the output contract — the caller never sees it on the fetch side.

### Struct changes

```cpp
// include/buffer_types.cuh

struct TokenInBuffer {
    // ... existing fields ...
    uint64_t request_id;   // NEW: correlation key; set by DataFeeder
};

struct TokenOutBuffer {
    // ... existing fields ...
    uint64_t request_id;   // NEW: copied from TokenInBuffer by InitOutBuffer
};
```

`uint64_t` gives 1.8×10¹⁹ unique ids — no wraparound concern in practice.

---

## Input Path in Detail

### `DataFeederQueue`

`DataFeeder` gets an internal MPSC queue (or a mutex-protected `std::queue`):

```cpp
struct FeedRequest {
    uint64_t    request_id;
    std::vector<float> data;   // caller's data, copied at SubmitToken time
    uint32_t    expert_hint;
};
```

`SubmitToken` copies caller data into a `FeedRequest` and pushes to the queue.
Copy happens on the caller's thread — caller's buffer is free to reuse after
`SubmitToken` returns.

`DataFeeder` thread drains the queue, waiting for a `B_CLEANED` `TokenInBuffer`
slot as before, then copies data to pinned buffer via `cudaMemcpy` (or direct
write since pinned). Sets `request_id` and `expert` fields, marks `B_READY`.

### `SubmitToken` signature

```cpp
// include/host_scheduler.cuh

// Returns immediately. Data is copied internally.
// Blocks only if DataFeederQueue is at capacity (optional backpressure limit).
void HostScheduler::SubmitToken(uint64_t   request_id,
                                const float* data,
                                size_t       n_elements,
                                uint32_t     expert_hint);
```

### Self-test `DataFeeder` loop

In self-test mode, `DataFeeder` ignores the queue and loops as before:

```cpp
if (self_test_mode_) {
    // old behavior: fill with TEST_INPUT_VALUE, auto-increment request_id
    uint64_t auto_id = next_auto_id_++;
    SubmitToken(auto_id, h_feed_data_, n_elements, hot_expert);
} else {
    // drain queue
}
```

---

## Output Path in Detail

### `ResultStore`

```cpp
// include/device_agent.cuh (or a standalone header)

class ResultStore {
public:
    void Put(uint64_t request_id, std::vector<float> result);

    // Blocks until request_id is available or timeout fires.
    // On success: removes entry, returns result (move).
    // On timeout: returns empty vector.
    std::vector<float> Fetch(uint64_t request_id,
                              std::chrono::milliseconds timeout);
private:
    std::mutex              mu_;
    std::condition_variable cv_;
    std::unordered_map<uint64_t, std::vector<float>> store_;
};
```

`Put` is called by `MoveOut` thread only. `Fetch` is called by caller thread(s).
Multiple callers can wait on different `request_id`s concurrently — `notify_all`
on `Put` wakes all waiters, each checks its own id.

### `MoveDataToHost`

Replaces `MoveDataToHostAndCompare`:

```cpp
void DeviceAgent::MoveDataToHost(float* src, size_t buf_size, uint64_t request_id)
{
    const size_t n_elements = N_TOKEN_BUFFER * EXPERT_DIM_0;
    std::vector<float> result(n_elements);
    cudaMemcpy(result.data(), src, n_elements * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemset(src, 0, buf_size);   // recycle before Put — buffer is safe to reuse
    result_store_.Put(request_id, std::move(result));
}
```

`MonitorAndMoveDataToHost` passes `this_to->request_id`:

```cpp
// before:
MoveDataToHostAndCompare(this_to->matrix, BUFFER_SIZE);

// after:
MoveDataToHost(this_to->matrix, BUFFER_SIZE, this_to->request_id);
```

### `FetchResult`

```cpp
// host_scheduler delegates to the relevant DeviceAgent's ResultStore,
// or a unified ResultStore shared across all agents.

std::vector<float> HostScheduler::FetchResult(uint64_t request_id,
                                               std::chrono::milliseconds timeout);
```

Single `ResultStore` on `HostScheduler` is simpler: `MoveOut` on any GPU writes
into it, caller fetches from it without knowing which GPU produced the result.

---

## `CompareResults` Fate

Retained as `public` on `DeviceAgent`. Self-test registers no callback — instead,
after `FetchResult` returns, self-test code calls:

```cpp
agent->CompareResults(result.data(), TEST_OUTPUT_VALUE, result.size());
```

No production-path code ever calls `CompareResults`. The green PASS/FAIL lines
remain available in self-test mode.

---

## Thread Safety

| Boundary | Mechanism |
|---|---|
| `SubmitToken` ← multiple caller threads | `DataFeederQueue` mutex |
| `DataFeeder` → `TokenInBuffer` | existing single-writer (`DrainTokenQueue`) |
| `MoveOut` → `ResultStore::Put` | `ResultStore` internal mutex |
| caller → `ResultStore::Fetch` | `ResultStore` internal mutex + condvar |

No new locks needed on the GPU pipeline side.

---

## Sizing and Memory

`ResultStore` holds results in RAM until `Fetch` consumes them. One unconsumed
result = `N_TOKEN_BUFFER × EXPERT_DIM_0 × 4 bytes` = `15 × 8192 × 4 = 480 KB`.
For moderate request rates this is negligible. A depth limit on `ResultStore`
(evict oldest if > N entries) is a Phase 5 concern, not Phase 2.5.

`DataFeederQueue` copies caller data at `SubmitToken` time: same 480 KB per pending
request. Backpressure via queue depth cap (e.g., `2 × N_TOKEN_BUFFER`) prevents
unbounded RAM growth.

---

## Interface Contract Summary

```
HostScheduler::SubmitToken(request_id, data, n, expert_hint)
  Returns immediately. Copies data. Blocks only if queue is at capacity.
  Thread-safe.

HostScheduler::FetchResult(request_id, timeout)
  Blocks until MoveOut saves result for request_id, or timeout fires.
  Returns vector<float> (moved). Empty vector = timeout.
  One-shot: entry removed on success.
  Thread-safe. Multiple callers can wait on different ids concurrently.

DeviceAgent::CompareResults(data, target, n)
  Test utility. Public. Never called from production path.

HostScheduler::StartSelfTest()
  Activates legacy DataFeeder loop. Generates SubmitToken calls with
  TEST_INPUT_VALUE data. Self-test code calls FetchResult + CompareResults.
```
