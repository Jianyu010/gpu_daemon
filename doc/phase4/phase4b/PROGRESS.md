# Phase 4B Progress

**Status: NOT STARTED**

Prerequisite: Phase 4A complete ✓, Phase 4.5 complete ✓.
Re-run `phase4-e2e` and `ipc-e2e` after landing — all existing cases must pass.

See [OVERVIEW.md](OVERVIEW.html) for full design rationale.

---

## Struct / Enum Rename (mechanical, no behavior change)

| Item | Status | Notes |
|------|--------|-------|
| `HelpRequestStatus` → `CoordStatus` (same values) | `[ ]` | Rename in `buffer_types.cuh`; update all references |
| `HelpRequest` → `CoordRequest`; add `CoordType type` field + payload union | `[ ]` | Add `CoordType` enum to `buffer_types.cuh` |
| `HelpGrant` → `CoordGrant` | `[ ]` | Rename; no field changes |
| `HelpRequestQueue` → `CoordRequestQueue` | `[ ]` | Rename; same layout |
| `HelpGrantList` → `CoordGrantList` | `[ ]` | Rename |
| `HostMemcpyInstruction` → `HostActionInstruction`; add `CoordType type` field | `[ ]` | Add type-dispatch field |
| `HostMemcpyQueue` → `HostActionQueue` | `[ ]` | Rename |
| `SwapExpertSlot`, `SwapExpertMap` | `[ ]` | Review — MoE-specific; keep as-is or fold into ExpertShare payload |

---

## Condition Registry (GPU side)

| Item | Status | Notes |
|------|--------|-------|
| `ConditionType` enum in `buffer_types.cuh` | `[ ]` | Initial: `ExpertHotspot` |
| `ConditionDetectFn` typedef + `ConditionDispatch` device function | `[ ]` | In `func_registry.cuh` or new `coord_registry.cuh` |
| `REGISTER_CONDITION` macro | `[ ]` | Expands to case in `ConditionDispatch` |
| Extract `detect_expert_hotspot()` from `HelpRequester` block | `[ ]` | Same logic, standalone function |
| Register `REGISTER_CONDITION(ExpertHotspot, detect_expert_hotspot)` | `[ ]` | |
| `CoordRequester` daemon uses `ConditionDispatch` loop | `[ ]` | Replaces hardcoded hotspot check |

---

## Fulfillment Registry (GPU side)

| Item | Status | Notes |
|------|--------|-------|
| `FulfillInitiateFn`, `FulfillRetractFn` typedefs + `FulfillDispatch` | `[ ]` | In `coord_registry.cuh` |
| `REGISTER_FULFILLMENT` macro | `[ ]` | Expands to case in `FulfillDispatch` |
| Extract `expert_share_initiate()` from `HelpProvider` block | `[ ]` | Writes `HostActionInstruction` |
| Extract `expert_share_retract()` from `HelpGrantTracker` block | `[ ]` | |
| Register `REGISTER_FULFILLMENT(ExpertShare, ...)` | `[ ]` | |
| `CoordProvider` daemon uses `FulfillDispatch` | `[ ]` | Replaces hardcoded provider logic |

---

## ActionMonitor (host side)

| Item | Status | Notes |
|------|--------|-------|
| `HostActionFn` typedef + `HostActionDispatch` | `[ ]` | In `host_scheduler.cu` or new `action_monitor.cu` |
| `REGISTER_HOST_ACTION` macro | `[ ]` | |
| Extract `execute_expert_memcpy()` from `MemcpyMonitor` | `[ ]` | `cudaMemcpyPeerAsync` + swap slot advance |
| Register `REGISTER_HOST_ACTION(ExpertShare, execute_expert_memcpy)` | `[ ]` | |
| `ActionMonitor` replaces `MemcpyMonitor`; dispatches by `CoordType`; ExpertShare preserves old memcpy path as one case | `[ ]` | |

---

## Tracker / Watcher Daemons

| Item | Status | Notes |
|------|--------|-------|
| `CoordRequestTracker` (was `HelpRequestTracker`) — rename only | `[ ]` | Logic unchanged |
| `CoordGrantTracker` (was `HelpGrantTracker`) — rename only | `[ ]` | Logic unchanged; retract path calls `FulfillRetractDispatch` |

---

## Verification

| Item | Status |
|------|--------|
| Build clean (`make tapid ARCH=sm_89`) | `[ ]` |
| `phase4-e2e` all cases pass | `[ ]` |
| `ipc-e2e` all 9 cases pass | `[ ]` |
| ExpertShare behavior identical to pre-4B (hotspot triggers weight migration, tiles stolen) | `[ ]` |
