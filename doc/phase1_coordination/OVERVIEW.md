# Phase 1 — Multi-Card Coordination

## Goal

Enable N GPUs to share expert weight tensors at runtime when load imbalance is detected.
An overloaded device (hotspot) borrows compute capacity from idle peers without host
involvement on the control plane. Weight data transfer uses host-relay (`cudaMemcpyPeerAsync`)
because it is too large for SM pipes; all control signals go direct P2P.

## Status: COMPLETE

---

## Delivered Components

### On-Device Coordination Daemons

| Block | Name | Role |
|-------|------|------|
| 2 | `HelpRequester` | Detects hotspot experts via scoreboard scan; posts `HR_PENDING` to own `HelpRequestQueue` |
| 3 | `HelpRequestTracker` | Advances request state machine; calls `HelpGrantPermitter` on `HR_CLAIMED` slots; revokes grants when hotspot clears |
| 4 | `HelpProvider` | Detects idle state; scans peer `HelpRequestQueues` via P2P; CAS-claims `HR_PENDING` requests; posts `HG_PENDING` grants |
| 5 | `HelpGrantTracker` | Manages full grant lifecycle: confirm → trigger weight copy → activate → drain → clean |

### New Data Structures

- `HelpRequest` / `HelpRequestQueue` — requester-side per-device queue, P2P-readable by all providers
- `HelpGrant` / `HelpGrantList` — provider-side grant list
- `SwapExpertSlot` / `SwapExpertMap` — provider-side swap weight region with lifecycle state
- `ExpertRouterMap` — pinned-mapped 2D `expert×device` routing table (already in Phase 0, now written by providers)
- `HostMemcpyInstruction` / `HostMemcpyQueue` — GPU→host weight copy requests
- `HostDrainSignal` — drain handshake: GPU signals host to stop feeding tokens, host ACKs

### New Host Threads (per DeviceAgent)

| Thread | Role |
|--------|------|
| `MemcpyMonitor` | Polls `HostMemcpyQueue`; executes `cudaMemcpyPeerAsync`; writes `done=1` after stream sync |
| `DrainTokenQueue` | On `drain_sig[expert]=1`: flushes pending tokens for that expert from host queue; writes `drain_sig[expert]=2` to ACK |

### HostScheduler Changes

- `EnablePeerAccess()` — `cudaDeviceEnablePeerAccess` for all device pairs
- `WireUpCrossDevicePointers()` — populates `cfg.peer_hrq[j]` and `cfg.peer_hgl[j]` with all devices' queue device pointers
- `StartMemcpyMonitors()` — launches one MemcpyMonitor thread per device

---

## Key Design Decisions

**Why separate HelpRequester (Block 2) from HelpRequestTracker (Block 3)?**
`HelpRequester` calls `HotSpotIdentifier` which uses `__syncthreads()` (all threads
participate in the scan). `HelpRequestTracker`'s `TrackHelpRequest` is thread-0-only
and must not call `__syncthreads()`. Combining them would force synchronization barriers
at incompatible points.

**Why CAS on HR_PENDING rather than a lock?**
Multiple providers may simultaneously see the same `HR_PENDING` request. CAS ensures
exactly one wins. Losers retry next iteration — no blocking. The request remains
`HR_PENDING` if no provider is available, allowing the requester to add a second helper
on the next hotspot detection cycle.

**Why abort if provider becomes busy after claiming (HG_PENDING/HG_GRANTED)?**
Provider claiming a request while idle doesn't guarantee it stays idle through the
blocking weight copy. If new tokens arrive mid-negotiation, the provider must abort
to avoid starving its own workers. `HelpGrantTracker` detects this and CAS-transitions
to `HG_ABORTED`, allowing `HelpAbortHandler` to cleanly revert all state.

**Why DrainTokenQueue before JobDrainer?**
Without host drain ACK, tokens already in the host-side queue (not yet in `TokenInBuffer`)
could land after GPU `JobDrainer` returns and the swap weights are freed. The drain
handshake (device sets `drain_sig=1`, host ACKs `drain_sig=2`) guarantees no further
tokens for that expert will enter `TokenInBuffer` before the swap region is released.

**Provider-initiated idle retraction**
If the requester never revokes (e.g., it stays loaded but the provider's swap slot sees
zero active jobs for `PROVIDER_IDLE_RETRACT_ITERS` scan iterations), the provider
self-revokes via `HG_ACTIVE → HG_REVOKED` CAS. Prevents dead grant slots accumulating
when workload shifts to a different expert without triggering the hotspot-gone threshold.
