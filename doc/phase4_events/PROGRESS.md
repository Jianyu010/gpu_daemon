# Phase 4 Progress

**Status: NOT STARTED**

---

## Implementation Checklist

### Data Structures (buffer_types.cuh)
- [ ] `RuntimeConfig` struct (5 GPU-side `uint32_t` fields)
- [ ] `ConfigField` enum (one value per `RuntimeConfig` field)
- [ ] `UpdateConfigPayload` struct (`ConfigField field` + `uint32_t value`)
- [ ] `HostCommandType::UpdateConfig = 3`
- [ ] `static_assert(sizeof(UpdateConfigPayload) <= CMD_PAYLOAD_BYTES)`

### DeviceConfig (device_config.cuh)
- [ ] Add `RuntimeConfig* rt_cfg`

### DeviceAgent (device_agent.cu)
- [ ] `cudaMalloc` for `RuntimeConfig` (HBM, NOT cudaHostAllocMapped); store as `d_rt_cfg_` member
- [ ] Seed all fields from `config.cuh` compile-time constants via one-time `cudaMemcpy` at init
- [ ] Add `GetDeviceRtCfg() const { return d_rt_cfg_; }` getter (same pattern as `GetDevicePipeline`)
- [ ] Wire `rt_cfg` into DeviceConfig via `UploadDeviceConfig`
- [ ] `cudaFree(d_rt_cfg_)` in destructor

### HostCommandDecoder Extension (coordinate_daemons.cu)
- [ ] `ApplyUpdateConfig(payload)` — validate field/value, write single field to HBM `RuntimeConfig`, `__threadfence_device()`, return command result
- [ ] Add `case HostCommandType::UpdateConfig` to `DecodeHostCommand` dispatch

### GPU Code Migration
Replace compile-time constants with `d_config.rt_cfg->field` reads in:
- [ ] `scheduler_daemons.cu`: `HOTSPOT_SB_THRESHOLD`, `NANOSLEEP_POLL_DELAY_NS`, `NANOSLEEP_SLOT_WAIT_NS`, `OMNI_RETRY_LIMIT`, `PROVIDER_IDLE_RETRACT_ITERS`
- [ ] `coordinate_daemons.cu`: `NANOSLEEP_POLL_DELAY_NS`, `NANOSLEEP_SLOT_WAIT_NS`, `OMNI_RETRY_LIMIT`
- [ ] `workers.cu`: `NANOSLEEP_POLL_DELAY_NS`, `NANOSLEEP_SLOT_WAIT_NS`
- [ ] Runtime config reads happen inside recurring daemon/worker loop bodies, or at most once per loop iteration; never cache before an outer `while (!stop)` loop
- [ ] Host wait constants stay compile-time and are split by purpose when touched; no Phase 4 runtime host monitor API

### HostScheduler (host_scheduler.cu)
- [ ] `update_config(ConfigField field, uint32_t value)` → `UPDATE_CONFIG` command to all devices
- [ ] Bounded retry per device
- [ ] Best-effort partial-success semantics documented: attempt every device; aggregate `Ok` only if all devices ack `Ok`; otherwise return first non-`Ok`

### Tests
- [ ] Default values at startup match `config.cuh` constants (test/debug `cudaMemcpy` readback from `GetDeviceRtCfg()` is allowed)
- [ ] `UPDATE_CONFIG` round-trip: command accepted (`result == Ok`) on all devices
- [ ] `update_config(NanosleepPollDelayNs, 128)` — runtime polling delay change accepted without restart
- [ ] Invalid zero value returns `InvalidPayload` and does not update HBM field
- [ ] `update_config(HotspotSbThreshold, 1)` — lower threshold triggers help requests sooner (E2E)
