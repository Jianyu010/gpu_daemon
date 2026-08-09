# Phase 2.5 Progress

**Status: CORE COMPLETE**

Phase 2.5's core I/O path is implemented:

- callers submit owned data through `HostScheduler::SubmitToken(...)`;
- the feeder thread routes requests to devices and writes `request_id` into
  `TokenInBuffer`;
- `InitOutBuffer` propagates `request_id` to `TokenOutBuffer`;
- `MoveOut` copies results to host and stores them in the shared `ResultStore`;
- callers retrieve completed results with `HostScheduler::FetchResult(...)`.

Node_H200 E2E evidence from 2026-05-26:

```text
timeout 30s env TAPID_PHASE3_TWO_PIPELINE=1 ./build/tapid_test 0 1 2
RC=124
[Phase3 TwoPipeline] set_pipeline MatrixSum result=1 sample=2 expected=2 match=yes
[Phase3 TwoPipeline] set_pipeline ElemMul   result=1 sample=1 expected=1 match=yes
[Phase3 TwoPipeline] transition_observed=yes PASS=yes
```

`RC=124` is expected because the persistent daemon is stopped by `timeout`.

Remaining work is hardening/API cleanup, not the Phase 2.5 functional bridge:
input validation, explicit dropped-request/error states, bounded queues/stores,
and moving self-test/probe behavior out of the production entry point.

---

## Checklist

### Struct Changes

- [x] Add `uint64_t request_id` to `TokenInBuffer` in `buffer_types.cuh`
- [x] Add `uint64_t request_id` to `TokenOutBuffer` in `buffer_types.cuh`
- [x] `InitOutBuffer` in `scheduler_daemons.cu` copies `ti->request_id → to->request_id`

### `ResultStore`

- [x] Define `ResultStore` class in `include/result_store.cuh`
- [x] Implement `Put(uint64_t, vector<float>)` — mutex + condvar notify_all
- [x] Implement `Fetch(uint64_t, milliseconds)` — condvar wait, remove on success, empty on timeout
- [x] `HostScheduler` holds one shared `ResultStore` (all GPUs write into it)

### Output Path — `MoveDataToHost`

- [x] Rename `MoveDataToHostAndCompare` → `MoveDataToHost(float* src, size_t buf_size, uint64_t request_id)`
- [x] Remove `CompareResults(h_data.data(), TEST_OUTPUT_VALUE, n_elements)` from production path
- [x] Add `result_store_->Put(request_id, std::move(result))` after `cudaMemset`
- [x] Thread `request_id` from `this_to->request_id` through `MonitorAndMoveDataToHost`

### Input Path — `SubmitToken` and `DataFeeder`

- [x] Define `FeedRequest` struct: `{request_id, data (vector<float>), expert_hint}`
- [x] Add feeder queue (mutex-protected `std::queue<FeedRequest>`) to `HostScheduler`
- [x] Add `SubmitToken(uint64_t, const float*, size_t, uint32_t)` declaration and impl
  - Copies caller data into `FeedRequest`, pushes to queue, returns immediately
- [x] Feeder thread drains queued `SubmitToken` requests
  - Sets `TokenInBuffer.request_id` from `FeedRequest.request_id`
  - Sets `TokenInBuffer.expert` from `FeedRequest.expert_hint`
- [ ] Add feeder queue depth cap (e.g., `2 × N_TOKEN_BUFFER`) for backpressure

### `FetchResult`

- [x] Add `FetchResult(uint64_t, milliseconds)` declaration and impl on `HostScheduler`
  - Delegates to shared `ResultStore`

### Self-test / probe mode

- [x] Add `StartSelfTest()` to `HostScheduler`
  - Activates legacy loop: auto-incrementing `request_id`, `TEST_INPUT_VALUE` data, `expert_hint=1`
  - Calls `SubmitToken` internally (exercises full new path)
- [ ] Gate `StartSelfTest()` behind an explicit env flag or move it to a dedicated harness
  - 2026-08-09: still open by decision. `build/tapid_test` is now explicitly the
    self-test binary (`Initialize(..., synthetic_experts=true)` + `StartSelfTest()`);
    `build/tapid` is the production daemon and starts neither. The synthetic
    *weight* generator did move off the production path — see the OVERVIEW
    addendum on `BindExpertPool` / `SyntheticExpertPool`.
- [ ] Self-test should fetch generated request IDs or avoid storing unconsumed results

### Wiring in `main.cu`

- [x] Remove direct `StartDataFeeder()` test-data loop from `LaunchAll()`
- [x] Phase 3 probes call `SubmitToken` / `FetchResult` with sentinel request IDs
- [x] Self-test path calls `StartSelfTest()`
- [ ] Move env-gated probes out of production `main.cu` before stable runtime API work

### Verification

- [x] `make clean all ARCH=sm_89` passes on Node_H200 with CUDA 13.0
- [x] E2E path: `SubmitToken` + `FetchResult` returns correct results for injected data
- [ ] Dedicated `FetchResult` timeout test for no matching result
- [x] No calls to `CompareResults` on production move-out path
- [x] `request_id` round-trips correctly in Node_H200 E2E sentinel requests

### Known Hardening Gaps

- [ ] Validate `expert_hint < MAX_EXPERT_ID` before indexing router/drain arrays
- [ ] Validate `n_elements == N_TOKEN_BUFFER * EXPERT_DIM_0` or introduce variable-shape handling
- [ ] Return explicit dropped/error status when routing has no eligible device or drain discards a request
- [ ] Replace empty-vector timeout sentinel with a status-bearing result type before Python bindings
- [ ] Bound `ResultStore` or make self-test/probes consume every generated request

---

## Deferred

- [ ] Batched `SubmitToken` (multiple tokens in one call) — defer to Phase 5
- [ ] Non-blocking `FetchResult` (poll variant) — defer to Phase 4 / Phase 5
- [ ] Disk spill for large `ResultStore` — Phase 5+
