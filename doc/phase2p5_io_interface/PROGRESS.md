# Phase 2.5 Progress

**Status: NOT STARTED**

---

## Checklist

### Struct Changes

- [ ] Add `uint64_t request_id` to `TokenInBuffer` in `buffer_types.cuh`
- [ ] Add `uint64_t request_id` to `TokenOutBuffer` in `buffer_types.cuh`
- [ ] `InitOutBuffer` in `scheduler_daemons.cu` copies `ti->request_id → to->request_id`

### `ResultStore`

- [ ] Define `ResultStore` class (header in `include/device_agent.cuh` or standalone)
- [ ] Implement `Put(uint64_t, vector<float>)` — mutex + condvar notify_all
- [ ] Implement `Fetch(uint64_t, milliseconds)` — condvar wait, remove on success, empty on timeout
- [ ] `HostScheduler` holds one shared `ResultStore` (all GPUs write into it)

### Output Path — `MoveDataToHost`

- [ ] Rename `MoveDataToHostAndCompare` → `MoveDataToHost(float* src, size_t buf_size, uint64_t request_id)`
- [ ] Remove `CompareResults(h_data.data(), TEST_OUTPUT_VALUE, n_elements)` from production path
- [ ] Add `result_store_.Put(request_id, std::move(result))` after `cudaMemset`
- [ ] Thread `request_id` from `this_to->request_id` through `MonitorAndMoveDataToHost`

### Input Path — `SubmitToken` and `DataFeeder`

- [ ] Define `FeedRequest` struct: `{request_id, data (vector<float>), expert_hint}`
- [ ] Add `DataFeederQueue` (mutex-protected `std::queue<FeedRequest>`) to `HostScheduler`
- [ ] Add `SubmitToken(uint64_t, const float*, size_t, uint32_t)` declaration and impl
  - Copies caller data into `FeedRequest`, pushes to queue, returns immediately
- [ ] `DataFeeder` thread drains `DataFeederQueue` in production mode (not `TEST_INPUT_VALUE` loop)
  - Sets `TokenInBuffer.request_id` from `FeedRequest.request_id`
  - Sets `TokenInBuffer.expert` from `FeedRequest.expert_hint`
- [ ] Add `DataFeederQueue` depth cap (e.g., `2 × N_TOKEN_BUFFER`) for backpressure

### `FetchResult`

- [ ] Add `FetchResult(uint64_t, milliseconds)` declaration and impl on `HostScheduler`
  - Delegates to shared `ResultStore`

### Self-test mode

- [ ] Add `StartSelfTest()` to `HostScheduler`
  - Activates legacy loop: auto-incrementing `request_id`, `TEST_INPUT_VALUE` data, `expert_hint=1`
  - Calls `SubmitToken` internally (exercises full new path)
- [ ] Add `TAPID_SELFTEST` env flag handling to `main.cu`
- [ ] Self-test verification: `FetchResult` → `CompareResults(data, TEST_OUTPUT_VALUE)` → green PASS line

### Wiring in `main.cu`

- [ ] Remove direct `StartDataFeeder()` call from `LaunchAll()` or production init
- [ ] Production path: call `SubmitToken` / `FetchResult` (synthetic demo or env-driven)
- [ ] Self-test path: call `StartSelfTest()`

### Verification

- [ ] `make clean all` passes
- [ ] `TAPID_SELFTEST=1 ./build/tapid_test` → green PASS lines (regression: self-test path works)
- [ ] Production path: `SubmitToken` + `FetchResult` returns correct result for injected data
- [ ] `FetchResult` timeout fires correctly when no matching result arrives
- [ ] No calls to `CompareResults` or `TEST_OUTPUT_VALUE` on production code path
- [ ] `request_id` round-trips correctly: value set at `SubmitToken` matches key in `ResultStore`

---

## Deferred

- [ ] `ResultStore` eviction / depth cap — defer to Phase 5
- [ ] Batched `SubmitToken` (multiple tokens in one call) — defer to Phase 5
- [ ] Non-blocking `FetchResult` (poll variant) — defer to Phase 4 / Phase 5
- [ ] Disk spill for large `ResultStore` — Phase 5+
