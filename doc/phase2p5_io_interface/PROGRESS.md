# Phase 2.5 Progress

**Status: NOT STARTED**

---

## Checklist

### Output Side — `OutputCallback`

- [ ] Add `OutputCallback` type alias to `include/device_agent.cuh`
- [ ] Add `SetOutputCallback(OutputCallback)` declaration to `DeviceAgent`
- [ ] Add `output_cb_` member to `DeviceAgent`
- [ ] Implement `SetOutputCallback` in `src/device_agent.cu`
- [ ] Rename `MoveDataToHostAndCompare` → `MoveDataToHost` (signature adds `expert_id`)
- [ ] Remove `CompareResults(h_data.data(), TEST_OUTPUT_VALUE, n_elements)` call from production path
- [ ] Add `if (output_cb_) output_cb_(std::move(result), gpu_, expert_id)` in `MoveDataToHost`
- [ ] Thread `expert_id` from `this_to->expert` through `MonitorAndMoveDataToHost` → `MoveDataToHost`

### Input Side — `SubmitToken`

- [ ] Add `SubmitToken(const float*, size_t, uint32_t)` declaration to `HostScheduler`
- [ ] Implement `SubmitToken` in `src/host_scheduler.cu` (reuse device-routing logic from `DataFeeder`)
- [ ] Add `StartSelfTest()` declaration and implementation (activates `DataFeeder` thread)
- [ ] Gate `DataFeeder` thread startup on self-test flag (not called from `LaunchAll` by default)

### Wiring in `main.cu`

- [ ] Register a default `OutputCallback` that prints result summary (gpu, expert, n_elements, first value)
- [ ] Self-test path: call `StartSelfTest()` when `TAPID_SELFTEST=1`
- [ ] Non-self-test path: demonstrate `SubmitToken` with one synthetic batch

### Test Harness Preservation

- [ ] Confirm existing green PASS/FAIL lines still work via `StartSelfTest()` + `CompareResults` fallback
- [ ] Add `TAPID_SELFTEST` env flag handling to `main.cu`

### Verification

- [ ] `make clean all` passes
- [ ] `TAPID_SELFTEST=1 ./build/tapid_test` produces green PASS lines (regression: existing behavior preserved)
- [ ] Non-self-test path: `OutputCallback` fires with correct `gpu_id`, `expert_id`, `n_elements`
- [ ] `SubmitToken` routes to shortest-queue eligible device (inspect via `TokenQueueSize()`)
- [ ] No calls to `CompareResults` or `TEST_OUTPUT_VALUE` remain on the production code path

---

## Deferred

- [ ] `SubmitToken` with timeout / backpressure signal — caller currently blocks; Phase 4 events can add non-blocking variant
- [ ] Batched `SubmitToken` (multiple tokens in one call) — defer to Phase 5
- [ ] OutputCallback routing table (per-expert callback) — defer to Phase 5
