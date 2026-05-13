# Phase 4 — Event System

## Goal

Named threshold-triggered events that dispatch GPU-side actions without host polling.
Users register events via `HostCommandQueue` (Phase 3); the on-device `EventMonitor`
watches for trigger conditions and dispatches actions (job issue, rebalance signal, etc.)
autonomously.

## Status: NOT STARTED

---

## What This Phase Unlocks

```python
# Register once; fires automatically on-device whenever threshold is crossed
rt.register_event(
    name    = "overload_alert",
    trigger = EventSpec(flag_type="threshold", threshold=0.9),
    action  = ActionSpec(job=FuncType.Rebalance, rank="auto"),
)

# Update threshold at runtime via HostCommandDecoder
rt.update_event("kv_cache_ready", {"threshold": 64, "reset_policy": "zero"})
```

---

## New Data Structures

```cpp
struct EventSpec {
    enum FlagType : uint8_t { Threshold, RateLimit, Absolute } flag_type;
    float    threshold;
    char     reset_policy[16];   // "zero", "retain", etc.
};

struct ActionSpec {
    FuncType func;
    uint32_t rank;   // target device; UINT32_MAX = "auto" (hotspot device)
};

struct EventEntry {
    char      name[32];
    EventSpec trigger;
    ActionSpec action;
    bool      active;
};

struct EventRegistry {
    EventEntry entries[MAX_EVENTS];
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_events;
};
```

`EventRegistry` is pinned-mapped so `HostCommandDecoder` (host-writable) and the
`EventMonitor` daemon (device-readable) can both access it.

---

## EventMonitor Design Options

**Option A — Extend ScoreBoardWatcher (Block 1)**
After completing a batch, ScoreBoardWatcher checks all active `EventEntry` conditions
against current system state (scoreboard occupancy, queue lengths, etc.).

Pros: no new block, no renumbering.
Cons: event checking frequency tied to batch completion rate.

**Option B — New EventMonitor Daemon Block**
Runs independently, polling on `__nanosleep`. Can check events at a configurable
cadence regardless of batch throughput.

Pros: independent polling rate; clean separation of concerns.
Cons: uses another block; requires another renumber.

**Recommendation**: start with Option A (extend SBWatcher). Promote to dedicated block
if event check latency becomes a constraint.

---

## Trigger Condition Evaluation

Each `EventEntry` maps to a system metric:

| FlagType | Metric | Example |
|----------|--------|---------|
| Threshold | scoreboard occupancy ratio | `active_sbs / total_sbs > 0.9` |
| RateLimit | job throughput (jobs/sec via heartbeat delta) | token rate exceeds limit |
| Absolute | raw count (e.g., queue depth) | `jq[k].count > 64` |

Initial implementation: `Threshold` on scoreboard occupancy (simplest to compute from
existing state; same scan used by HotSpotIdentifier).

---

## Action Dispatch

When a trigger fires:

- `FuncType::Rebalance` → signal `HelpRequester` directly (post synthetic hotspot
  without waiting for `HotSpotIdentifier` threshold). For `rank="auto"`, use
  `HotSpotIdentifier`'s current hot expert.
- Other `FuncType` values → issue a special job via the normal `JobQueue` path,
  targeting `rank` device's workers.

The `rank="auto"` resolution maps to `HotSpotIdentifier`'s last-known hot expert, stored
in a shared variable accessible to EventMonitor.

---

## HostCommandDecoder Extensions (Phase 3 + Phase 4)

Two new command types handled by `HostCommandDecoder`:

```cpp
case HostCommand::UPDATE_EVENT:
    // Patch existing EventEntry by name match
    ApplyUpdateEvent(payload);
    break;
case HostCommand::REGISTER_EVENT:
    // Append new EventEntry, increment n_events
    ApplyRegisterEvent(payload);
    break;
```

Payloads include full `EventEntry` for `REGISTER_EVENT` and partial
`{name, EventSpec}` for `UPDATE_EVENT`.

---

## Files Affected

| File | Change |
|------|--------|
| `buffer_types.cuh` | Add `EventSpec`, `ActionSpec`, `EventEntry`, `EventRegistry` |
| `device_config.cuh` | Add `EventRegistry* event_registry` |
| `scheduler_daemons.cu` | `ScoreBoardWatcher`: add event check after batch completion |
| `coordinate_daemons.cu` | `HostCommandDecoder`: handle `UPDATE_EVENT`, `REGISTER_EVENT` |
| `device_agent.cu` | Allocate pinned `EventRegistry`; init with zero events |
