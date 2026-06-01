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
has also landed for the in-tree scope: the existing HelpSystem has been generalized into
a compiled CoordSystem dispatch surface, with `ExpertShare` preserving the old behavior.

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
                                 Status: COMPLETE (in-tree scope, 2026-05-31)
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

**Status:** Complete for the in-tree scope. Merged to `main` via Phase 4B CoordSystem
updates (`cc73492`). Live-GPU validation recorded in Phase 4B progress: `phase4-e2e`
4/4 PASS, `ipc-e2e` 9/9 PASS, and `coord-e2e` TestEcho lifecycle PASS on Node_H200
(L20X `sm_89`, CUDA 13.0).

**Summary:** Extract the generic protocol machinery from `HelpRequester`/`HelpProvider`/
`HelpGrantTracker` daemons into two registries:

- **ConditionRegistry**: `ConditionType → (detect_fn, format_request_fn)` — runs in
  CoordRequester daemon; determines what constitutes a triggerable condition.
- **FulfillmentRegistry**: `CoordType → (initiate_fn, retract_fn)` — runs in CoordProvider
  daemon; determines how to respond when a request is claimed.
- **ActionMonitor** (host thread): `CoordType → execute_fn` — executes heavy actions
  (cudaMemcpyPeerAsync, page table updates, etc.) delegated by GPU.

The existing MoE expert-sharing behavior is ported onto the compiled registry as
`CoordType::ExpertShare` with identical logic. Existing ExpertShare behavior is preserved
and covered by the Phase 4B validation suite.

Phase 4B follows the same model as `WorkerDispatch` and `ControlDispatch`: the registry is
compiled into TAPID, and runtime state selects an already-compiled case. It does not add
host-side or post-compilation registration. A polished developer extension API for adding
new registry entries via stable headers/macros is deferred to the Post-Phase 6 continuation
track in the grand roadmap.

**Known future in-tree use cases (Phase 5.5+):**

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
- New coordination behavior must use the compiled registry surface; Phase 4B does not
  require or permit daemon loop, state machine, or queue layout changes for `ExpertShare`.
