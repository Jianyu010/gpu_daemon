# Phase 1 — Help Request/Provider System

## Overview

The help system is a demand-driven, lock-free coordination protocol between two roles:

- **Requester** — overloaded device that needs compute help for a hot expert
- **Provider** — idle device that has spare capacity and claims the request

Each device runs both roles simultaneously (it can be a requester for its own experts
and a provider for others). The roles are non-exclusive.

---

## HelpRequest State Machine

```
HR_EMPTY
   │
   │ [Requester] HotSpotIdentifier detects pending batches ≥ HOTSPOT_SB_THRESHOLD
   │ HelpRequesterPoster: CAS tail → post request for hot expert
   ▼
HR_PENDING
   │
   │ [Provider] HelpRequestSeeker scans peer HRQs
   │ HelpGrantPoster: CAS HR_PENDING → HR_CLAIMED
   │ fills provider_device_id, grant_slot_idx, swap_slot_idx
   ▼
HR_CLAIMED
   │
   │ [Requester] HelpRequestTracker calls HelpGrantPermitter
   │ CAS provider's grant: HG_PENDING → HG_GRANTED
   ▼
HR_GRANTED
   │
   │ (weight transfer in progress via HostMemcpyQueue)
   │ [Provider] HelpGrantTracker.TriggerHostMemcpy → SwapStateActivator
   │ SwapStateActivator: swap→SE_ACTIVE, router map updated, then:
   ▼
HR_FULFILLED ─────────────────────────────────────────────────────────┐
   │                                                                  │
   │ [Requester] HelpRequestTracker scans pending batches             │
   │ if pending < revoke_threshold (scaled by n_active_providers):    │
   │   CAS provider grant: HG_ACTIVE → HG_REVOKED                    │
   │   req.status → HR_STALED                                         │
   ▼                                                                  │
HR_STALED                                                             │
   │                                                                  │
   │ [Provider] HelpGrantTracker sees HG_REVOKED:                    │
   │   clear router map                                               │
   │   drain_sig → 1, wait host ACK (2)                              │
   │   JobDrainer: wait n_act_job == 0                               │
   │   P2P write HR_CANCELED on requester's slot                     │
   │   free swap slot                                                  │
   ▼                                                                  │
HR_CANCELED ◄─────────────── HG_ABORTED path (provider aborted) ──────┘
   │
   │ [Requester] HelpRequestTracker: HelpRequestCleaner
   │ decrement count, advance head
   ▼
HR_EMPTY
```

---

## HelpGrant State Machine

```
HG_EMPTY
   │
   │ [Provider] HelpGrantPoster allocates swap + grant slots
   │ fills all grant fields, __threadfence_system(), publishes
   ▼
HG_PENDING
   │                            │
   │ [Requester] permits        │ [Provider] HelpGrantTracker.IsProviderBusy()
   │ CAS HG_PENDING→HG_GRANTED  │ CAS HG_PENDING→HG_ABORTED
   ▼                            ▼
HG_GRANTED               HG_ABORTED
   │                            │
   │ [Provider] TriggerHostMemcpy     HelpAbortHandler:
   │ (or CAS HG_GRANTED→HG_ABORTED   swap → SE_EMPTY
   │  if busy after grant)           req → HR_CANCELED
   │                                 grant → HG_EMPTY
   ▼
HG_ACTIVE ──── [Requester revoke or Provider idle timeout] ──► HG_REVOKED
   │                                                                │
   │ (slot stays alive, provider keeps serving tokens)             │ drain + clean path
   │                                                               │ → HG_EMPTY
   └─────────── (self-retract: PROVIDER_IDLE_RETRACT_ITERS) ──────┘
```

---

## Hotspot Detection (`HotSpotIdentifier`)

Thread-0 scans all `TokenInBuffer` slots, counts pending batches per expert:

```cpp
uint32_t pending[MAX_EXPERT_ID] = {};
for each ti in d_config.ti[]:
    if ti.status is B_READY or B_INUSE:
        pending[ti.expert]++

hot_expert = argmax(pending)
hotspot = (pending[hot_expert] >= HOTSPOT_SB_THRESHOLD)
```

Uses `__shared__` variables + `__syncthreads()` to broadcast result to all block threads.

---

## Cooldown & Guard Logic in HelpRequester

To prevent posting help requests too aggressively (which would cause oscillation):

**Guard A — swap-expert filter**: if the hot expert is already being provided via a swap
slot on this device (i.e., we are the provider for someone else for this expert), don't
request help for it. The pending count for that expert on the local scoreboard isn't
indicative of local overload.

**Guard B — setup-in-progress**: if any request for the hot expert is in
`HR_PENDING | HR_CLAIMED | HR_GRANTED`, don't post another — negotiation is ongoing.

**Guard C (FULFILLED cooldown)**: after a helper becomes `HR_FULFILLED`, wait
`BATCHES_BEFORE_NEW_HELPER` scoreboard completions before posting a new request for the
same expert. Prevents immediately recruiting a second helper when the first just arrived.
The cooldown clock starts from when FULFILLED is first seen, not from when the request
was posted.

---

## Multi-Provider Revocation Scaling

When N providers are simultaneously active for the same expert:

```cpp
uint32_t np = n_active_providers[expert_id];   // count of HR_FULFILLED slots for expert
if (np == 0) np = 1;
uint32_t revoke_threshold = HOTSPOT_SB_THRESHOLD / (np + 1) - 1;
revoke_threshold = max(revoke_threshold, 1u);  // never revoke on pending==0 prematurely
```

Each provider is revoked independently when pending drops below the per-provider share.
This prevents all providers being revoked simultaneously, which would cause a spike
followed by immediate re-recruitment (oscillation).

---

## Provider Idle Detection (`SelfIdleChecker`)

All threads participate. Thread-0 checks all `TokenInBuffer` slots:

```cpp
s_idle = true;
for each ti in d_config.ti[]:
    if ti.status == B_READY or B_INUSE:
        s_idle = false; break
```

If idle, proceed to `HelpRequestSeeker`. If not idle, skip this iteration — provider
should not claim new requests when its own workers are busy.

---

## HelpRequestSeeker (Multi-Thread Parallel Scan)

Each thread handles one device (`linear_id % N_DEVICES`), skipping self:

```
Thread 0 → scans GPU 0's HRQ (if not self)
Thread 1 → scans GPU 1's HRQ (if not self)
...
Thread k → scans GPU (k % N_DEVICES)'s HRQ
```

Multiple threads may find `HR_PENDING` simultaneously. `atomicCAS` on a shared variable
`s_found_dev` ensures only one winner. After `__syncthreads()`, thread-0 reads the result
and calls `HelpGrantPoster`.

---

## SwapExpertSlot Lifecycle

```
SE_EMPTY
   │ [Provider] HelpGrantPoster claims slot (CAS SE_EMPTY → SE_MIGRATING)
   ▼
SE_MIGRATING
   │ [Provider] HelpGrantTracker.TriggerHostMemcpy completes
   │ SwapStateActivator: router map written
   ▼
SE_ACTIVE ── workers receive jobs for this expert, n_act_job tracks active jobs
   │
   │ [HelpGrantTracker] HG_REVOKED path:
   │   JobDrainer waits n_act_job == 0
   ▼
SE_STALE → SE_EMPTY (two-step transition to prevent slot reuse before fully clean)
```

The `n_act_job` counter is incremented by workers when they start a job for a swap
expert and decremented on completion. This lets `JobDrainer` know when it is safe to
release the swap weights.
