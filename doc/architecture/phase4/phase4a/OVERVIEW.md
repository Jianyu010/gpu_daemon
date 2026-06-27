# Phase 4A — RuntimeConfig

## Goal

Move runtime-tunable constants out of `config.cuh` into a HBM-resident `RuntimeConfig`
struct. Host updates values via `UPDATE_CONFIG` command through `HostCommandQueue`;
`HostCommandDecoder` (block 6) writes the new value to HBM; all GPU code reads from HBM
at full memory bandwidth. No PCIe on the hot path.

## Status: COMPLETE

Verified on Node_H200 (CUDA 13.0, sm_89, 3× GPU), 2026-05-28.

---

## GPU Runtime Limitation

Because GPUs have no `dlopen`, **all kernel logic is fixed at compile time**. tapid cannot
insert new kernel implementations or new scheduling logic at runtime. What is possible:

- Reorder existing kernel stages (PipelineDescriptor, Phase 3)
- Change per-stage tiling parameters (StageDirective, Phase 3)
- Change tunable numeric constants (RuntimeConfig, this phase)

Any behavior not encoded in the compiled binary requires recompilation. This is a
fundamental constraint of the CUDA execution model, not a tapid limitation.

Host-side observable + react (Python callbacks that fire when metrics cross thresholds)
is a Phase 5 concern — the host reads pinned-mapped metric projections and runs arbitrary
Python logic. That mechanism does not require any new GPU code and is documented in Phase 5.

---

## User-Facing API

**Config surface** — operator / system tuning, set-and-forget:
```cpp
scheduler.update_config(ConfigField::NanosleepPollDelayNs, 128);
scheduler.update_config(ConfigField::OmniRetryLimit, 500000000u);
```

**Tuning surface** — user-observable, threshold-interactive (Phase 5 Python):
```python
rt.update_config("hotspot_sb_threshold", 2)  # lower threshold, watch help request rate
```

Same `UPDATE_CONFIG` command under the hood. Different ergonomics. The Python layer
(Phase 5) also adds host-side metric observation and callback registration.

---

## RuntimeConfig Struct

```cpp
// HBM-resident (cudaMalloc, NOT pinned-mapped).
// HostCommandDecoder (block 6) writes fields on UPDATE_CONFIG command.
// All other GPU code reads at HBM bandwidth.
struct RuntimeConfig {
    uint32_t hotspot_sb_threshold;        // was HOTSPOT_SB_THRESHOLD in config.cuh
    uint32_t nanosleep_poll_delay_ns;     // was NANOSLEEP_POLL_DELAY_NS
    uint32_t nanosleep_slot_wait_ns;      // was NANOSLEEP_SLOT_WAIT_NS
    uint32_t provider_idle_retract_iters; // was PROVIDER_IDLE_RETRACT_ITERS (standalone — see note)
    uint32_t omni_retry_limit;            // was OMNI_RETRY_LIMIT
};
```

`config.cuh` constants become **default initializers only** — they seed the HBM struct
at startup. No GPU code reads the `config.cuh` constants directly after initialization.

**`provider_idle_retract_iters` note:** In `config.cuh` this was a derived constant
(`10ms / nanosleep_poll_delay_ns`). In RuntimeConfig it is an independent field. Changing
`nanosleep_poll_delay_ns` does NOT automatically recalculate `provider_idle_retract_iters`
— the user is responsible for updating both if they want to preserve the effective idle
timeout. This coupling will be revisited later.

**Host wait constants note:** Host-only waits have no GPU read path and are not part of
RuntimeConfig. Keep them compile-time for Phase 4, split by purpose when touched
(`HOST_COMMAND_POLL_SLEEP_MS`, `HOST_MEMCPY_MONITOR_SLEEP_MS`,
`HOST_DRAIN_POLL_SLEEP_MS`, etc.) instead of adding a runtime tuning API.

---

## Data Flow

```
Host
  calls update_config(field, value)
  writes UPDATE_CONFIG into HostCommandQueue (pinned-mapped)
  returns immediately

Block 6 (HostCommandDecoder) — on GPU, polls HostCommandQueue
  reads new value from pinned-mapped slot    (one PCIe read, rare, acceptable)
  validates field/value
  writes → d_config.rt_cfg->field            (HBM write, device-local)
  __threadfence_device()
  acks slot with HostCommandResult, then ready = 2

All other GPU blocks
  read d_config.rt_cfg->field                (HBM read, L1/L2 cacheable)
```

No `cudaMemcpy`. No `cudaMemcpyToSymbol`. No stream synchronization. PCIe only on
command receive (rare); hot path is HBM-only.

`update_config` is best effort across devices. The host sends the command to every
device with bounded retry. The aggregate API returns `Ok` only if all devices ack `Ok`;
otherwise it returns the first non-`Ok` result. Partial success is possible and must be
documented at the API boundary. This is acceptable for Phase 4 runtime knobs because
they do not invalidate in-flight pipeline snapshots.

---

## Why HBM, Not Pinned-Mapped

Pinned-mapped reads from the GPU cross PCIe, measured at ~2–3 µs per access. Parameters
like `nanosleep_poll_delay_ns` are read thousands of times per second in tight daemon
loops — pinned-mapped would dominate latency. HBM reads are L1/L2 cacheable and take
~1 GPU clock on a hit. The trade-off: host cannot read back current GPU values directly
(acceptable — host receives the command ack). Tests and debug tooling may explicitly
`cudaMemcpy` the HBM struct through the `DeviceAgent` getter.

RuntimeConfig reads must occur inside the recurring daemon/worker loop body, or at most
once per loop iteration. Long-lived loops must not cache these values before their outer
`while (!stop)` loop, otherwise runtime updates may never be observed.

---

## Files Affected

| File | Change |
|------|--------|
| `config.cuh` | Constants stay as compile-time defaults (seed values only); add comment marking them as defaults |
| `buffer_types.cuh` | Add `RuntimeConfig` struct; `ConfigField` enum; `UpdateConfigPayload` with `uint32_t value`; `HostCommandType::UpdateConfig = 3` |
| `device_config.cuh` | Add `RuntimeConfig* rt_cfg` |
| `device_agent.cu` | `cudaMalloc` `RuntimeConfig`; seed from `config.cuh` defaults; wire into DeviceConfig |
| `coordinate_daemons.cu` | `ApplyUpdateConfig(payload)` validation/write/ack in `HostCommandDecoder` dispatch |
| `scheduler_daemons.cu` | Replace all `HOTSPOT_SB_THRESHOLD`, `NANOSLEEP_*`, `OMNI_RETRY_LIMIT`, `PROVIDER_IDLE_RETRACT_ITERS` with `d_config.rt_cfg->field` |
| `coordinate_daemons.cu` | Same for `NANOSLEEP_*`, `OMNI_RETRY_LIMIT` references |
| `workers.cu` | Same for `NANOSLEEP_*` references |
| `host_scheduler.cu` | Add `update_config(ConfigField, uint32_t)` host API with bounded retry and documented partial-success semantics |
