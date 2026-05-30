# Phase 4A — RuntimeConfig Implementation

## Struct Definitions (buffer_types.cuh)

```cpp
// HBM-resident runtime parameters. All GPU code reads from here; host writes
// indirectly via UPDATE_CONFIG command → HostCommandDecoder → HBM write.
struct RuntimeConfig {
    uint32_t hotspot_sb_threshold;        // default: HOTSPOT_SB_THRESHOLD
    uint32_t nanosleep_poll_delay_ns;     // default: NANOSLEEP_POLL_DELAY_NS
    uint32_t nanosleep_slot_wait_ns;      // default: NANOSLEEP_SLOT_WAIT_NS
    uint32_t provider_idle_retract_iters; // default: PROVIDER_IDLE_RETRACT_ITERS
    uint32_t omni_retry_limit;            // default: OMNI_RETRY_LIMIT
};

enum class ConfigField : uint32_t {
    HotspotSbThreshold       = 0,
    NanosleepPollDelayNs     = 1,
    NanosleepSlotWaitNs      = 2,
    ProviderIdleRetractIters  = 3,
    OmniRetryLimit           = 4,
};

struct UpdateConfigPayload {
    ConfigField field;
    uint32_t    value;
};

static_assert(sizeof(UpdateConfigPayload) <= CMD_PAYLOAD_BYTES,
              "UPDATE_CONFIG payload must fit in HostCommand payload");
```

---

## DeviceConfig Addition (device_config.cuh)

```cpp
RuntimeConfig* rt_cfg;   // HBM pointer; all GPU code reads tunable params here
```

---

## DeviceAgent Allocation (device_agent.cu)

```cpp
// In DeviceMemAlloc():
RuntimeConfig* d_rt_cfg = nullptr;
CUDA_CHECK(cudaMalloc(&d_rt_cfg, sizeof(RuntimeConfig)));

// Seed from config.cuh defaults
RuntimeConfig h_rt_cfg_init{};
h_rt_cfg_init.hotspot_sb_threshold        = HOTSPOT_SB_THRESHOLD;
h_rt_cfg_init.nanosleep_poll_delay_ns     = NANOSLEEP_POLL_DELAY_NS;
h_rt_cfg_init.nanosleep_slot_wait_ns      = NANOSLEEP_SLOT_WAIT_NS;
h_rt_cfg_init.provider_idle_retract_iters = PROVIDER_IDLE_RETRACT_ITERS;
h_rt_cfg_init.omni_retry_limit            = OMNI_RETRY_LIMIT;
CUDA_CHECK(cudaMemcpy(d_rt_cfg, &h_rt_cfg_init, sizeof(RuntimeConfig),
                      cudaMemcpyHostToDevice));
// Wire into DeviceConfig before UploadDeviceConfig()
cfg.rt_cfg = d_rt_cfg;
```

This `cudaMemcpy` is one-time at startup (not on the hot path). Runtime updates
go through `ApplyUpdateConfig`, not `cudaMemcpy`.

---

## ApplyUpdateConfig (coordinate_daemons.cu)

```cpp
__device__ HostCommandResult ApplyUpdateConfig(const UpdateConfigPayload& payload)
{
    RuntimeConfig* rc = d_config.rt_cfg;
    switch (payload.field) {
        case ConfigField::HotspotSbThreshold:
            if (payload.value == 0u) return HostCommandResult::InvalidPayload;
            rc->hotspot_sb_threshold = payload.value; break;
        case ConfigField::NanosleepPollDelayNs:
            if (payload.value == 0u) return HostCommandResult::InvalidPayload;
            rc->nanosleep_poll_delay_ns = payload.value; break;
        case ConfigField::NanosleepSlotWaitNs:
            if (payload.value == 0u) return HostCommandResult::InvalidPayload;
            rc->nanosleep_slot_wait_ns = payload.value; break;
        case ConfigField::ProviderIdleRetractIters:
            if (payload.value == 0u) return HostCommandResult::InvalidPayload;
            rc->provider_idle_retract_iters = payload.value; break;
        case ConfigField::OmniRetryLimit:
            if (payload.value == 0u) return HostCommandResult::InvalidPayload;
            rc->omni_retry_limit = payload.value; break;
        default:
            return HostCommandResult::InvalidPayload;
    }
    __threadfence_device();
    return HostCommandResult::Ok;
}
```

`__threadfence_device()` ensures the write is visible to all other blocks on the same
device before the next iteration of any daemon loop. Cross-device consistency is not
required — each device applies its own UPDATE_CONFIG command independently.
`HostCommandDecoder` is the only GPU-side writer. Its `HostCommandResult` ack is the
production success signal; explicit host `cudaMemcpy` readback of `RuntimeConfig` is
reserved for tests/debugging.

---

## DecodeHostCommand Addition (coordinate_daemons.cu)

```cpp
case HostCommandType::UpdateConfig:
    return ApplyUpdateConfig(*reinterpret_cast<const UpdateConfigPayload*>(cmd.payload));
```

---

## GPU Code Migration Pattern

Every former `config.cuh` constant reference becomes a struct field read:

```cpp
// Before
__nanosleep(NANOSLEEP_POLL_DELAY_NS);

// After
__nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
```

The pointer read adds one HBM load per use. Compilers will cache the pointer in a
register across a loop; only the field dereference is repeated. Runtime config reads
must happen inside the recurring daemon/worker loop body, or at most once per loop
iteration. Do not cache these values before an outer `while (!stop)` loop, otherwise
long-lived blocks may never observe updates. This applies to loops such as JobIssuer,
ScoreBoardWatcher, HelpRequesterDaemon, HelpProviderDaemon, HostCommandDecoder, and
worker dequeue/poll loops that use `__nanosleep`, hotspot thresholds, provider idle
retract counts, or enqueue retry limits.

---

## Host API (host_scheduler.cu)

```cpp
HostCommandResult HostScheduler::update_config(
    ConfigField field,
    uint32_t value,
    std::chrono::milliseconds timeout)
{
    UpdateConfigPayload payload{};
    payload.field = field;
    payload.value = value;

    HostCommandResult final_result = HostCommandResult::Ok;
    for (int i = 0; i < N_DEVICES; i++) {
        HostCommandResult r = HostCommandResult::Timeout;
        for (int attempt = 0; attempt < MAX_UPDATE_CONFIG_RETRIES; attempt++) {
            r = agents_[i]->SendCommand(
                HostCommandType::UpdateConfig,
                &payload, sizeof(payload), timeout);
            if (r == HostCommandResult::Ok ||
                r == HostCommandResult::InvalidPayload) {
                break;
            }
        }
        if (r != HostCommandResult::Ok && final_result == HostCommandResult::Ok)
            final_result = r;
    }
    return final_result;
}
```

No `BlockInputAdmission` needed — config changes are additive and do not invalidate
in-flight pipeline snapshots on `ScoreBoard`.

`update_config` is best effort across devices. The host attempts every device with a
bounded retry count even if an earlier device fails. The aggregate return value is `Ok`
only when all devices acknowledge `Ok`; otherwise it returns the first non-`Ok` result.
This means partial success is possible: some GPUs may have applied the new value even
when the host observes `Timeout` or another non-`Ok` result. Callers that need stronger
cross-device atomicity must use a future two-phase command, not Phase 4 `UPDATE_CONFIG`.

---

## Concurrency

`RuntimeConfig` fields are plain `uint32_t` values. HostCommandDecoder (block 6) writes
one field at a time; other blocks read. The worst case: a daemon reads the old value on
one iteration and the new value on the next. For threshold, delay, retry, and idle
parameters, this is acceptable — one extra or missed iteration is not a correctness
issue. If field-level atomicity is ever required, promote the affected field to
`cuda::atomic<uint32_t, cuda::thread_scope_device>`.
