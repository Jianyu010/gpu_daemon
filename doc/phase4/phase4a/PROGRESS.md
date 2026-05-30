# Phase 4A Progress

**Status: COMPLETE**

---

## Implementation Checklist

### Data Structures (buffer_types.cuh)
- [x] `RuntimeConfig` struct (5 GPU-side `uint32_t` fields)
- [x] `ConfigField` enum (one value per `RuntimeConfig` field)
- [x] `UpdateConfigPayload` struct (`ConfigField field` + `uint32_t value`)
- [x] `HostCommandType::UpdateConfig = 3`
- [x] `static_assert(sizeof(UpdateConfigPayload) <= CMD_PAYLOAD_BYTES)`

### DeviceConfig (device_config.cuh)
- [x] Add `RuntimeConfig* rt_cfg`

### DeviceAgent (device_agent.cu)
- [x] `cudaMalloc` for `RuntimeConfig` (HBM, NOT cudaHostAllocMapped); store as `d_rt_cfg_` member
- [x] Seed all fields from `config.cuh` compile-time constants via one-time `cudaMemcpy` at init
- [x] Add `GetDeviceRtCfg() const { return d_rt_cfg_; }` getter (same pattern as `GetDevicePipeline`)
- [x] Wire `rt_cfg` into DeviceConfig via `UploadDeviceConfig`
- [x] `cudaFree(d_rt_cfg_)` in destructor

### HostCommandDecoder Extension (coordinate_daemons.cu)
- [x] `ApplyUpdateConfig(payload)` — validate field/value, write single field to HBM `RuntimeConfig`, `__threadfence_device()`, return command result
- [x] Add `case HostCommandType::UpdateConfig` to `DecodeHostCommand` dispatch

### GPU Code Migration
Replace compile-time constants with `d_config.rt_cfg->field` reads in:
- [x] `scheduler_daemons.cu`: `HOTSPOT_SB_THRESHOLD`, `NANOSLEEP_POLL_DELAY_NS`, `NANOSLEEP_SLOT_WAIT_NS`, `OMNI_RETRY_LIMIT`, `PROVIDER_IDLE_RETRACT_ITERS`
- [x] `coordinate_daemons.cu`: `NANOSLEEP_POLL_DELAY_NS`, `NANOSLEEP_SLOT_WAIT_NS`, `OMNI_RETRY_LIMIT`
- [x] `workers.cu`: `NANOSLEEP_POLL_DELAY_NS`, `NANOSLEEP_SLOT_WAIT_NS`
- [x] Runtime config reads happen inside recurring daemon/worker loop bodies, or at most once per loop iteration; never cache before an outer `while (!stop)` loop
- [x] Host wait constants stay compile-time and are split by purpose when touched; no Phase 4 runtime host monitor API

### HostScheduler (host_scheduler.cu)
- [x] `update_config(ConfigField field, uint32_t value)` → `UPDATE_CONFIG` command to all devices
- [x] Bounded retry per device
- [x] Best-effort partial-success semantics documented: attempt every device; aggregate `Ok` only if all devices ack `Ok`; otherwise return first non-`Ok`

### Tests
- [x] Default values at startup match `config.cuh` constants — `cudaMemcpy` readback via `HostScheduler::ReadAgentRtCfg()` on all devices; per-field per-device comparison
- [x] `UPDATE_CONFIG` round-trip — full HBM write/readback verification: send new value → `ReadAgentRtCfg` confirms HBM changed → restore default → `ReadAgentRtCfg` confirms restored; covers full path host→daemon→HBM→host readback
- [x] Invalid zero value returns `InvalidPayload` and does not update HBM field
- [x] `update_config(HotspotSbThreshold, 1)` — lower threshold triggers help requests sooner (E2E liveness)

---

## Test Files

| File | Purpose |
|------|---------|
| `tests/phase4_contracts.cu` | Static-assert checks: API shape, struct layout, enum values |
| `tests/phase4_e2e_runner.cu` | Live tests on Node_H200: defaults, round-trip, zero-reject, hotspot-threshold |

## Make Targets

```
make test-phase4-contracts    # compile + run static contract checks (no GPU needed)
make test-phase4-e2e-source   # verify E2E runner has required probe strings
make phase4-e2e               # build live E2E runner binary
./build/phase4_e2e_runner 0 1 2 --all  # run all live tests on GPUs 0,1,2
```
