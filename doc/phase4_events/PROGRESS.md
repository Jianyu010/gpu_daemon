# Phase 4 Progress

**Status: NOT STARTED**

---

## Prerequisite Decision

- [ ] **EventMonitor placement**: extend ScoreBoardWatcher (Option A) or new daemon block (Option B)?
      → Recommendation: Option A initially; promote if event check latency is a constraint

---

## Implementation Checklist

### Data Structures (buffer_types.cuh)
- [ ] `EventSpec` (FlagType enum, threshold, reset_policy)
- [ ] `ActionSpec` (FuncType func, uint32_t rank)
- [ ] `EventEntry` (name, trigger, action, active flag)
- [ ] `EventRegistry` (entries array, n_events atomic)

### DeviceConfig (device_config.cuh)
- [ ] Add `EventRegistry* event_registry`
- [ ] Add `SyntheticHotspot* synthetic_hotspot` (for Rebalance action)

### HostCommandDecoder Extensions (coordinate_daemons.cu)
- [ ] `ApplyRegisterEvent(payload)` — write new entry, increment n_events
- [ ] `ApplyUpdateEvent(payload)` — patch existing entry by name match

### EventMonitor (scheduler_daemons.cu — ScoreBoardWatcher extension)
- [ ] `CheckEvents(er)` — scan all active EventEntry conditions after each batch complete
- [ ] Threshold condition: scoreboard occupancy ratio
- [ ] Absolute condition: total JobQueue depth
- [ ] RateLimit condition: heartbeat delta (deferred)
- [ ] `DispatchAction(action)` — Rebalance path (synthetic hotspot flag)
- [ ] `DispatchAction(action)` — compute kernel path (issue job to target JobQueue)
- [ ] `ApplyResetPolicy(policy, entry_idx)` — zero / retain / once

### DeviceAgent Changes (device_agent.cu)
- [ ] Allocate pinned `EventRegistry` (cudaHostAllocMapped)
- [ ] Allocate pinned `SyntheticHotspot` struct
- [ ] Initialize EventRegistry with zero events
- [ ] Wire into DeviceConfig

### HostScheduler / DaemonClient (host_scheduler.cu)
- [ ] `register_event(name, trigger, action)` → REGISTER_EVENT command
- [ ] `update_event(name, params)` → UPDATE_EVENT command

### Tests
- [ ] Register a Threshold event; verify it fires when scoreboard occupancy exceeds threshold
- [ ] UPDATE_EVENT changes threshold without restart
- [ ] "once" reset policy fires exactly once
- [ ] Rebalance action triggers help request correctly
