# Phase 1 Progress

**Status: COMPLETE**

---

## Checklist

### On-Device Coordination Daemons

**HelpRequester (Block 2)**
- [x] `HotSpotIdentifier` — scoreboard-based pending count per expert, `__syncthreads` broadcast
- [x] `HelpRequesterPoster` — CAS tail, write HR_PENDING, post to own HRQ
- [x] Guard A: skip if hot expert is already a swap expert (this device is a provider for it)
- [x] Guard B: skip if HR_PENDING/HR_CLAIMED/HR_GRANTED in-flight for this expert
- [x] Guard C: FULFILLED cooldown — `BATCHES_BEFORE_NEW_HELPER` scoreboard completions
- [x] Batch-completion counter via `in_use 1→0` transition detection
- [x] `s_fulfilled_at[]` / `s_was_fulfilled[]` per-expert cooldown tracking

**HelpRequestTracker (Block 3)**
- [x] `TrackHelpRequest` — full HRQ state machine scan (thread-0 only)
- [x] `HelpGrantPermitter` — CAS HG_PENDING → HG_GRANTED on provider grant slot
- [x] Revocation logic: pending count < scaled threshold → CAS HG_ACTIVE → HG_REVOKED
- [x] Multi-provider scaling: `n_active_providers[]` pre-pass, threshold = `SB_THRESHOLD / (np+1) - 1`
- [x] `HelpRequestCleaner` — decrement count, advance head on HR_CANCELED

**HelpProvider (Block 4)**
- [x] `SelfIdleChecker` — scoreboard scan for idle, `__syncthreads` broadcast
- [x] `HelpRequestSeeker` — per-thread per-device scan, `atomicCAS` on shared winner vars
- [x] `HelpGrantPoster` — CAS HR_PENDING → HR_CLAIMED, allocate swap + grant slots, publish HG_PENDING
- [x] Duplicate-expert guard: reject if already providing this expert (SE_MIGRATING or SE_ACTIVE)

**HelpGrantTracker (Block 5)**
- [x] `HG_PENDING` path: abort if `IsProviderBusy()`
- [x] `HG_GRANTED` path: abort if busy, else `TriggerHostMemcpy` (blocking)
- [x] `HG_ABORTED` path: `HelpAbortHandler` — revert swap slot, P2P write HR_CANCELED
- [x] `HG_ACTIVE` path: provider-initiated idle retraction (`PROVIDER_IDLE_RETRACT_ITERS`)
- [x] `HG_REVOKED` path: full drain sequence (router map clear → drain signal → JobDrainer → HR_CANCELED → slot free)
- [x] `SwapStateActivator` — SE_ACTIVE, router map write, HR_FULFILLED, HG_ACTIVE (correct ordering)
- [x] `TriggerHostMemcpy` — HostMemcpyQueue enqueue + blocking done-flag poll
- [x] `JobDrainer` — spin until `swap_slot.n_act_job == 0`
- [x] `IsProviderBusy()` — thread-0-only scoreboard scan (no `__syncthreads`)

### Data Structures

- [x] `HelpRequest` + `HelpRequestQueue` (system-scope atomics, P2P readable)
- [x] `HelpGrant` + `HelpGrantList`
- [x] `SwapExpertSlot` + `SwapExpertMap` (SE_EMPTY/MIGRATING/ACTIVE/DRAINING/STALE)
- [x] `HostMemcpyInstruction` + `HostMemcpyQueue`
- [x] `HostDrainSignal` — per-expert drain handshake (0=idle, 1=drain requested, 2=ACK)
- [x] `ExpertRouterMap` — `expert×device` pinned-mapped routing table

### Host Infrastructure

- [x] `HostScheduler::EnablePeerAccess` — all-pairs `cudaDeviceEnablePeerAccess`
- [x] `HostScheduler::WireUpCrossDevicePointers` — `cfg.peer_hrq[j]` / `cfg.peer_hgl[j]` for all devices
- [x] `HostScheduler::StartMemcpyMonitors` — one `MemcpyMonitor` thread per device
- [x] `DeviceAgent::StartMemcpyMonitor` — polling loop + `cudaMemcpyPeerAsync` execution
- [x] DrainTokenQueue: host-side flush of queued tokens for drained expert, drain_sig ACK

### Known Limitations (resolved in later phases)
- [ ] Pipeline shape is single-stage — Phase 3
- [ ] No cross-node transport — Phase 6
