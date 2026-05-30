# Phase 4 — Reactive Infrastructure: Governance Plan

**Goal:** Make TAPID bidirectionally reactive. Operators and devices can both observe
conditions and trigger responses without disrupting ongoing compute flows.

---

## The Two Directions

```
Phase 4A  (host → device):   host writes tuning parameter → GPU observes on next loop tick
Phase 4B  (device → host/peer): GPU detects condition → initiates coordinated response,
                               host executes heavy actions (DMA etc.) only when needed
```

Both directions are non-blocking to ongoing compute. Phase 4A is complete. Phase 4B
generalizes the existing HelpSystem into a registry-driven framework.

**Why device-initiated matters:**

Traditional inference engines: host polls device state → host decides → host acts.
Round-trip: PCIe read + decision + PCIe write ≈ 5–20µs per event.

TAPID Phase 4B: GPU detects condition in daemon loop → writes CoordRequest to own queue
(device-local, ~nanoseconds) → peer GPUs observe and claim via P2P atomic → host executes
DMA or other heavy action only when triggered by the device instruction.
Detection + initiation latency ≈ 0. Host involvement is off the critical path.

---

## Sub-Phase Map

```
4A   RuntimeConfig             — host→device reactive; tunable GPU parameters
                                 Status: COMPLETE (2026-05-28, Node_H200 verified)

4.5  IPC Socket Service        — Python DaemonClient; Unix socket; tapid start/stop/ping
                                 Status: COMPLETE (2026-05-29, 9/9 E2E PASS)

4B   CoordSystem               — device-initiated reactive; registry-driven coordination
                                 Status: NOT STARTED
```

---

## Phase 4A — RuntimeConfig (Complete)

See [phase4a/OVERVIEW.md](phase4a/OVERVIEW.html) and [phase4a/PROGRESS.md](phase4a/PROGRESS.html).

**Summary:** `RuntimeConfig` struct lives in HBM. Host sends `UPDATE_CONFIG` command through
`HostCommandQueue` → `HostCommandDecoder` (block 6) writes single field → `__threadfence_device()`
→ all GPU code reads from HBM on next loop iteration. No PCIe on hot path.

**Tunable fields:** `hotspot_sb_threshold`, `nanosleep_poll_delay_ns`, `nanosleep_slot_wait_ns`,
`provider_idle_retract_iters`, `omni_retry_limit`.

**Invariants established:**
- All tunable GPU parameters flow through `RuntimeConfig`, not `config.cuh` reads.
- `config.cuh` constants are default initializers only.
- Host-side wait constants remain compile-time (no GPU read path).

---

## Phase 4.5 — IPC Socket Service (Complete)

See [../phase4p5_ipc_socket/OVERVIEW.md](../phase4p5_ipc_socket/OVERVIEW.html).

**Summary:** TAPID is a persistent service process. `IpcServer` accepts Unix Domain Socket
connections; per-client handler threads dispatch to `HostScheduler` methods. Python
`DaemonClient` (pure stdlib, no CUDA dependency) submits jobs and commands over the socket.

**Verification:** 9/9 E2E cases PASS on Node_H200 (L20X sm_89, CUDA 13.0, 3× GPU).

---

## Phase 4B — CoordSystem

See [phase4b/OVERVIEW.md](phase4b/OVERVIEW.html) and [phase4b/PROGRESS.md](phase4b/PROGRESS.html).

**Summary:** Extract the generic protocol machinery from `HelpRequester`/`HelpProvider`/
`HelpGrantTracker` daemons into two registries:

- **ConditionRegistry**: `ConditionType → (detect_fn, format_request_fn)` — runs in
  CoordRequester daemon; determines what constitutes a triggerable condition.
- **FulfillmentRegistry**: `CoordType → (initiate_fn, retract_fn)` — runs in CoordProvider
  daemon; determines how to respond when a request is claimed.
- **ActionMonitor** (host thread): `CoordType → execute_fn` — executes heavy actions
  (cudaMemcpyPeerAsync, page table updates, etc.) delegated by GPU.

The existing MoE expert-sharing behavior re-registers as `CoordType::ExpertShare` with
identical logic. Zero behavioral change to existing paths; all E2E tests must pass.

**Adding a new coordination behavior after 4B:**
```
1. Add ConditionType::NewCondition to enum
2. Write detect_fn (__device__)
3. REGISTER_CONDITION(NewCondition, detect_fn)
4. Add CoordType::NewResponse to enum
5. Write initiate_fn (__device__), execute_fn (host)
6. REGISTER_FULFILLMENT(NewResponse, initiate_fn, retract_fn)
7. REGISTER_HOST_ACTION(NewResponse, execute_fn)
```

**Known future registrations (Phase 5.5+):**

| CoordType | Condition | Action |
|-----------|-----------|--------|
| `KvPageTransfer` | KV pool pressure | Migrate KV pages to peer device via P2P DMA |
| `TokenReroute` | Expert queue depth imbalance | Redirect token stream to underloaded device |

---

## Invariants

All Phase 4A invariants carry forward:
- `RuntimeConfig` is sole source of tunable GPU parameters.
- `config.cuh` constants are defaults/caps, not hot-path reads.

Phase 4B adds:
- All device-initiated coordination flows through `CoordRequestQueue`; no ad-hoc P2P
  writes outside the CoordSystem state machine.
- State machine (`CoordStatus`) transitions are atomic (`thread_scope_system`); no shortcuts.
- Host ActionMonitor is the only path that executes `cudaMemcpyPeerAsync` or equivalent.
  GPU code writes `HostActionInstruction`; it does not call CUDA APIs directly.
- Adding a new coordination type requires REGISTER_* macros only; no changes to daemon
  loop structure, state machine, or queue layouts.
