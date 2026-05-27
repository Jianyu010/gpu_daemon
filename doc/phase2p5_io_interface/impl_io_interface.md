# Phase 2.5 — I/O Interface Design

## Why Now

`CompareResults` / hardcoded `DataFeeder` existed from Phase 0 as minimal observability.
Phase 5 (Python bindings) cannot work around them: it needs to submit real data and
receive identified results. Phase 2.5 re-plumbs the last mile on both sides with
minimal invasiveness to the GPU pipeline.

## Current Status

The core implementation is complete. `SubmitToken` copies caller data into a
host-side queue, the feeder thread routes the request to a device, `request_id`
round-trips through `TokenInBuffer` and `TokenOutBuffer`, and `MoveOut` stores
the host result into a shared `ResultStore` for `FetchResult`.

Node_H200 E2E verification on 2026-05-26 used
`TAPID_PHASE3_TWO_PIPELINE=1` and confirmed distinct request-id keyed results:
`MatrixSum` returned `2`, `ElemMul` returned `1`, and the harness reported
`PASS=yes`.

This document now describes the implemented shape plus the remaining hardening
items. It is not a promise that the public API is final.

---

## `request_id` — The Correlation Key

Every token submission gets a caller-assigned `uint64_t request_id`. This id flows:

```
SubmitToken(req_id, data, n, expert_hint)
    │
    ▼
feeder queue  {req_id, data_copy, n, expert_hint}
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

### Feeder Queue

`HostScheduler` owns a mutex-protected `std::queue<FeedRequest>`:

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

The feeder thread drains the queue and calls `DeviceAgent::FeedToken`. Each
device's `DrainTokenQueue` waits for a `B_CLEANED` `TokenInBuffer` slot, then
copies data to device memory via `cudaMemcpy`. It sets `request_id` and
`expert`, then marks the slot `B_READY`.

### `SubmitToken` signature

```cpp
// include/host_scheduler.cuh

// Returns immediately. Data is copied internally.
// Returns after copying the data into the HostScheduler feeder queue.
void HostScheduler::SubmitToken(uint64_t   request_id,
                                const float* data,
                                size_t       n_elements,
                                uint32_t     expert_hint);
```

Current implementation note: the `HostScheduler` feeder queue is not yet
bounded. Backpressure currently happens only at each `DeviceAgent` token queue,
where `FeedToken` waits if the per-device queue reaches `N_TOKEN_BUFFER`.

### Self-test producer loop

`StartSelfTest()` is implemented as a producer thread that calls `SubmitToken`
with synthetic data:

```cpp
uint64_t auto_id = next_auto_id_.fetch_add(1, std::memory_order_relaxed);
SubmitToken(auto_id, feed_data.data(), n_elements, hot_expert);
```

Current caveat: generated self-test results are not fetched, so this loop should
be gated behind an explicit harness/env flag or changed to consume its own
results before long-running default use.

---

## Output Path in Detail

### `ResultStore`

```cpp
// include/result_store.cuh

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
    result_store_->Put(request_id, std::move(result));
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

Retained as `public` on `DeviceAgent` as a test utility:

```cpp
agent->CompareResults(result.data(), TEST_OUTPUT_VALUE, result.size());
```

No production-path code ever calls `CompareResults`. The green PASS/FAIL lines
remain available to dedicated harnesses.

---

## Thread Safety

| Boundary | Mechanism |
|---|---|
| `SubmitToken` ← multiple caller threads | feeder queue mutex |
| `DataFeeder` → `TokenInBuffer` | existing single-writer (`DrainTokenQueue`) |
| `MoveOut` → `ResultStore::Put` | `ResultStore` internal mutex |
| caller → `ResultStore::Fetch` | `ResultStore` internal mutex + condvar |

No new locks needed on the GPU pipeline side.

---

## Sizing and Memory

`ResultStore` holds results in RAM until `Fetch` consumes them. One unconsumed
result = `N_TOKEN_BUFFER × EXPERT_DIM_0 × 4 bytes` = `15 × 8192 × 4 = 480 KB`.
For moderate request rates this is small, but a production-facing service still
needs an explicit retention/eviction policy before Phase 5 bindings.

The feeder queue copies caller data at `SubmitToken` time: same 480 KB per
pending request. A queue depth cap is still a hardening item; without it,
host-side submissions can outpace device queues and grow RAM.

---

## Interface Contract Summary

```
HostScheduler::SubmitToken(request_id, data, n, expert_hint)
  Copies data into HostScheduler's feeder queue and returns.
  Thread-safe.

HostScheduler::FetchResult(request_id, timeout)
  Blocks until MoveOut saves result for request_id, or timeout fires.
  Returns vector<float> (moved). Empty vector = timeout.
  One-shot: entry removed on success.
  Thread-safe. Multiple callers can wait on different ids concurrently.

DeviceAgent::CompareResults(data, target, n)
  Test utility. Public. Never called from production path.

HostScheduler::StartSelfTest()
  Generates SubmitToken calls with TEST_INPUT_VALUE data.
  Current caveat: generated results are not consumed by the self-test loop.
```

## Remaining Hardening

- Validate `expert_hint < MAX_EXPERT_ID` before indexing router/drain arrays.
- Validate `n_elements` before copying into the fixed device buffer.
- Return explicit dropped/error state when no eligible device exists or drain
  discards a request.
- Replace empty-vector timeout/error signaling with a status-bearing result type.
- Bound `ResultStore` and the feeder queue, or make all synthetic producers fetch
  their generated results.
