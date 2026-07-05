# Phase 5a · Step 5 — RequestOP + GrantOP implementation notes

**Design:** [DESIGN_step5_coordop.md](DESIGN_step5_coordop.md).
**Progress:** [PROGRESS_step5_coordop.md](PROGRESS_step5_coordop.md).

This file is the mutable implementation guide for Step 5. Keep architectural decisions in the design doc;
keep codebase cross-checks, file-level edits, implementation-only failure behavior, and test commands here.
Short architectural correspondence is included so an implementer can verify each code change against the
design.

**OVERVIEW.md is the architectural source of truth.** Naming/structure changes forced by implementation
reality update *these step docs*; reconciling OVERVIEW itself is a separate later doc-sync pass.

> **Status (2026-06-27): DESIGN captured, implementation not started.** Behavior-preserving abstraction of
> `src/coordinate_daemons.cu`: pull five `switch` bodies + the requester poster/retraction into
> `RequestOP`/`GrantOP` tables, leaving the existing **four** coordination daemon entry points in place but
> registry-driven — Trigger (`CoordRequester`), Request (`CoordRequestTracker`), Provider (`CoordProvider`),
> Grant (`CoordGrantTracker`). The topology is inherited, not changed. The two existing types `ExpertShare`
> (real expert migration) and `TestEcho` (test-only) re-express through the tables with no transition change.
>
> **Amended 2026-07-06 (DESIGN D5.13–D5.15 + amendments to D5.6/D5.8/D5.11/D5.12).** Scope additions:
> (a) the **host-signal substrate** (DESIGN §5A) — generalize `HostActionInstruction`/`ActionMonitor` into
> registered host handlers, dissolving a **sixth** dispatch site (host-side `switch (instr.type)` in
> `src/device_agent.cu`) the original plan missed; (b) **payload discipline** (DESIGN §5B) — spine +
> `CoordXferBlock` + wildcard user words on all coordination-plane carriers; (c) `CoordSegmentPolicy`
> loses its `urgency` field and `CoordMilestone` becomes `CoordSegmentStop` target states; (d) host-side
> introspection dump (D5.15; API surface Step 6, name-string plumbing starts here).

## Architectural Correspondence

Step 5 turns per-`CoordType` coordination logic into two registered ops + a trigger table, behind the
**four** coordination daemon entry points the phase-2 realization already runs (each becomes registry-driven;
the topology is inherited 1:1, not restructured):
- `RequestOP` carries the requester-side leaves (`build_request`, `should_retract`, optional
  `req_finalize`); `build_request` consumes a generic trigger event, not an expert-specific scalar. The
  runtime keeps the `CR_*` state machine.
- `GrantOP` carries the provider-side leaves (`can_take`, `claim`, `finalize`, `retract_drain`,
  `propose_transport`); `can_take` receives the whole `CoordRequest`, not an `expert_id` shortcut. The
  runtime keeps the `CG_*` state machine and owns transport.
- `CoordTrigger` carries the requester trigger (`ConditionType → CoordType`).
- `CoordProtocol{lifecycle}` carries runtime-owned per-`CoordType` lifecycle metadata:
  `Persistent` parks in `ACTIVE`; `OneShot` publishes and reclaims.
- The four daemons are a symmetric 2×2 — `{requester, provider} × {originate, track}` (DESIGN §3):
  - **Trigger daemon** (← `CoordRequester`) scans runtime-enabled coordinations, evaluates conditions, and
    posts ordinary `CoordRequest` records when conditions fire.
  - **Request daemon** (← `CoordRequestTracker`) advances `CR_*` by its segment policy (DESIGN §2/§legal-action:
    one ready step for `Low`, a bounded burst for `High`).
  - **Provider daemon** (← `CoordProvider`) seeks/claims legal peer requests and posts `CoordGrant`.
  - **Grant daemon** (← `CoordGrantTracker`) advances `CG_*` by its segment policy (same `Low`/`High` rule) and
    owns transport completion / drain / reclaim.
  None of the four daemons performs indefinite waits — bursts are step/time-bounded.

Failure boundary:
- A `CoordRequest`/`CoordGrant` whose `CoordType` has no registered `RequestOP`/`GrantOP` entry is an
  implementation error. The daemon must report it through the existing coordination error/log surface and
  must not silently advance the lifecycle; it leaves recovery to the existing abort path (`stop_flag`/
  `drain_sig`).

## Substrate ↔ SDK boundary (what a developer authors)

The substrate exposes coordination as a registry: a developer ships a **protocol** by registering leaves +
one descriptor, and never touches the daemons, the state machines, or the scheduler.

| Owned by the **substrate** (this step; never edited per protocol) | Authored by the **developer** (per `CoordType`) |
|---|---|
| the four daemon loops; `CR_*`/`CG_*` state machines | `CoordTrigger.condition` — *when* to ask (detection) |
| CAS claim, permission handshake, slot pools | `RequestOP.build_request` — *what* to ask |
| readiness, urgency/segment scheduling, fairness | `RequestOP.should_retract` (Persistent) |
| transport execution (`FencedPeerStore` / `CoordTransportService`) | `GrantOP.{can_take,claim,propose_transport,finalize,retract_drain}` |
| ACTIVE-exit per `lifecycle`; publish-before-reclaim | the `CoordProtocol` literal: `lifecycle` + 2 segment policies |
| runtime trigger control (enable / retune / debug inject / inspect) | — (the host *uses* it; nothing to author) |
| host-signal plumbing (§5A): cell pool, flag assignment, 0→1→2→0 discipline, monitor dispatch, stream-sync + done flip | the host handler body + completion mode (`REGISTER_HOST_SIGNAL`); the device emit site in a leaf |
| payload spine + `CoordXferBlock` validation (§5B) | typed views over `user[COORD_USER_WORDS]` wildcard words |

Registration — **four macros per `CoordType`**, plus one optional per host signal (the Step 6 SDK
surface; no single bundled macro — see DESIGN_step6 §2.4 / D6.2). Segment policy carries no urgency field
(dropped 2026-07-06, D5.8 amendment); milestones are target states:

```cpp
REGISTER_COORD_TRIGGER(ConditionType::<Cond>, CoordType::<Name>, <condition_fn>);
REGISTER_REQUEST_OP(CoordType::<Name>, <build_request_fn>, <should_retract_fn-or-null>, <req_finalize-or-null>);
REGISTER_GRANT_OP(CoordType::<Name>, <can_take_fn>, <claim_fn>, <propose_transport_fn>,
                  <finalize_fn>, <retract_drain_fn-or-null>);
REGISTER_COORD_PROTOCOL(CoordType::<Name>, {
  .lifecycle         = CoordLifecycle::<Persistent|OneShot>,
  .establish         = { <run_mode>, {<cr_target>, <cg_target>}, <max_steps>, <timeout_ns> },
  .steady_or_retract = { <run_mode>, {<cr_target>, <cg_target>}, <max_steps>, <timeout_ns> },
});
// Optional, if the protocol needs the host (DESIGN §5A / D5.13):
REGISTER_HOST_SIGNAL(SignalId::<Name>, <host_handler_fn>, HostSignalCompletion::<Immediate|StreamOrdered>);
```

The developer fills leaves (pure functions) + the descriptor. `Persistent`/`OneShot` and the two segment
policies are the **only** lifecycle/urgency knobs; the substrate enforces them. The fully worked, concrete
realizations (ExpertShare persistent migration; KVMigrate one-shot, urgent-vs-bulk as two `CoordType`s over
one leaf set) live in
[../phase5b/DESIGN_coord_realizations.md](../phase5b/DESIGN_coord_realizations.md) — this step ships only
the substrate + `ExpertShare`/`TestEcho`.

## Existing Code Facts To Preserve

Enums (verify before coding — do not rename):
- `CoordStatus` (`CR_*`): `CR_EMPTY, CR_PENDING, CR_CLAIMED, CR_GRANTED, CR_FULFILLED, CR_STALED,
  CR_CANCELED` ([buffer_types.cuh:460](../../../../include/buffer_types.cuh)).
- `CoordGrantStatus` (`CG_*`): `CG_EMPTY, CG_PENDING, CG_GRANTED, CG_ACTIVE, CG_ABORTED, CG_REVOKED`
  ([buffer_types.cuh:510](../../../../include/buffer_types.cuh)).
- `enum class CoordType : uint8_t { ExpertShare = 0, TestEcho = 1 }`
  ([buffer_types.cuh:473](../../../../include/buffer_types.cuh)).
- `enum class ConditionType : uint8_t { ExpertHotspot = 0 }`
  ([buffer_types.cuh:482](../../../../include/buffer_types.cuh)) — `ExpertHotspot → ExpertShare`.
- `CoordRequest` (`status` is `cuda::atomic<CoordStatus, thread_scope_system>`), `CoordGrant`
  (`cr_slot_idx` back-pointer, `type` copied from request), `CoordRequestQueue.slots[CR_QUEUE_CAPACITY]`.

The five device-side `switch` sites to dissolve (`src/coordinate_daemons.cu`), plus the host-side sixth
(added 2026-07-06, D5.13):
| Switch site | line | → target |
|---|---|---|
| `ConditionDispatch(ConditionType, ...)` | [:742](../../../../src/coordinate_daemons.cu) | `CoordTrigger.condition` + `raises` |
| `FulfillPreClaimCheck(CoordType, expert_id)` | [:524](../../../../src/coordinate_daemons.cu) | `GrantOP.can_take(const CoordRequest&)` |
| `FulfillResourceAlloc(CoordType, CoordRequest&, ...)` | [:551](../../../../src/coordinate_daemons.cu) | `GrantOP.claim` |
| `FulfillFinalizeDispatch(grant.type, ...)` | [:893](../../../../src/coordinate_daemons.cu) | `GrantOP.finalize` |
| `RetractDrainDispatch(grant.type)` | [:986](../../../../src/coordinate_daemons.cu) | `GrantOP.retract_drain` |
| **host** `ActionMonitor` `switch (instr.type)` (`ExpertShare` → `cudaMemcpyPeerAsync`; `TestEcho` → no-op) | [device_agent.cu:~845](../../../../src/device_agent.cu) | registered host-signal handler table (§5A); the generic tail (batched `cudaStreamQuery` sync + `done.store(1, release)`) stays substrate code |

Host-signal substrate facts to generalize (not invent — DESIGN §5A):
- `HostActionInstruction` ([buffer_types.cuh:837](../../../../include/buffer_types.cuh)) is
  ExpertShare-shaped (`float* src/dst`, `swap_slot_idx`, `CoordType type`, `done` atomic) → becomes the
  generic `HostSignalCell` (signal id + generation + `CoordXferBlock`-compatible payload words + state).
- `HostActionQueue` ([buffer_types.cuh:848](../../../../include/buffer_types.cuh)),
  `HOST_ACTION_QUEUE_CAPACITY = N_MAX_SWAP_EXPERT * N_DEVICES = 16`
  ([config.cuh:113](../../../../include/config.cuh)) → `HostSignalPool` (same ring shape; capacity
  constant renamed/kept).
- `DeviceAgent::StartActionMonitor` ([device_agent.cu:839](../../../../src/device_agent.cu)) already
  implements the generic tail correctly (host performs only its sub-action; batched stream sync + `done`
  handshake is generic; provider daemon owns the state advance after `done`) — the Phase-4B Design
  Decision 2 comment says exactly this. Only the `switch` body becomes a table lookup.
- `HostDrainSignal` ([buffer_types.cuh:858](../../../../include/buffer_types.cuh)) stays as-is (it is an
  ExpertShare-drain handshake, not a general signal; migrating it is optional cleanup, not Step-5 scope).

Requester-side per-type leaves (not `switch` today, still type-specific):
- `CoordRequesterPoster(hot_expert)` ([:202](../../../../src/coordinate_daemons.cu)) → `RequestOP.build_request`
  using a generic `CoordTriggerEvent` whose `ExpertShare` arm carries the hot expert. Future one-shot
  protocols use different arms (for example KV page ids / fence scope), not extra scalar parameters.
- Retraction trigger (`CR_STALED` when hotspot gone) → `RequestOP.should_retract`.
- `ExpertShareCondition(const RequesterCooldownState&)` ([:661](../../../../src/coordinate_daemons.cu)) →
  the `ExpertShare` `CoordTrigger.condition` body (moved verbatim — already isolated, "no logic change").

Current phase-2 daemon entry points — each stays a daemon, becomes registry-driven (1:1, no merge;
`src/coordinate_daemons.cu`):
| Current entry point | line | Step-5 registry-driven role |
|---|---|---|
| `CoordRequester()` | [:757](../../../../src/coordinate_daemons.cu) | **Trigger daemon** (enabled-condition scan + request post) |
| `CoordRequestTracker()` | [:794](../../../../src/coordinate_daemons.cu) | **Request daemon** (`CR_*` lifecycle) |
| `CoordProvider()` | [:812](../../../../src/coordinate_daemons.cu) | **Provider daemon** (seek/claim peer requests, post grant) |
| `CoordGrantTracker()` | [:1016](../../../../src/coordinate_daemons.cu) | **Grant daemon** (`CG_*` lifecycle, transport/drain/reclaim) |

- `CoordRequestTracker` comment "*runs independently so tracking is never gated behind hotspot*"
  ([:792](../../../../src/coordinate_daemons.cu)) — preserve this invariant by keeping trigger evaluation in
  the Trigger daemon and `CR_*` lifecycle progress in the Request daemon.
- `CoordProvider` comment "*CoordGrantTracker lives in its own block so blocking waits don't stall
  seeking*" ([:811](../../../../src/coordinate_daemons.cu)) — **keep that separation**: seek stays the
  Provider daemon, `CG_*` lifecycle stays the Grant daemon. Blocking drains/waits still become
  one-step-per-scan polls (D5.5) so neither loop stalls, but the seek/track boundary is inherited, not fused.
- `FulfillFinalizeDispatch` runs after the P2P memcpy handshake; `ExpertRouterMap` is updated by the
  grant-tracker after the memcpy confirms ([:647](../../../../src/coordinate_daemons.cu)) — keep that
  ordering inside the Grant daemon's `CG_*` lifecycle.
- `HostCommandDecoder` switch ([:117](../../../../src/coordinate_daemons.cu)) — the **HostCommandOp table**
  refactor stays deferred (D5.4), but Step 5 **adds new switch arms** for runtime trigger control (below).

Runtime-trigger-control precedent (reuse, don't reinvent — DESIGN §5 / D5.10):
- `RuntimeConfig` ([buffer_types.cuh:90](../../../../include/buffer_types.cuh)) — live-tunable params incl.
  `hotspot_sb_threshold` (the trigger's parameter surface) and `provider_idle_retract_iters`; already
  mutated at runtime via `UpdateConfig` + `ConfigField` ([:109](../../../../include/buffer_types.cuh)).
- `test_coord_inject` ([buffer_types.cuh:97](../../../../include/buffer_types.cuh), `TAPID_TEST_COORD`) —
  the host-injection prototype: host writes 1 → requester posts one `TestEcho` request, resets to 0.
  Keep this shape only for debug/operator one-shot injection; normal runtime control is enablement.
- `HostCommand`/`HostCommandQueue` ([buffer_types.cuh:155](../../../../include/buffer_types.cuh),
  [:165](../../../../include/buffer_types.cuh)) with the D7 `ready` release/acquire discipline (0 empty,
  1 host-published, 2 device-completed), and `HostCommandType{SetPipeline, UpdateDirective, UpdateConfig}`
  ([:125](../../../../include/buffer_types.cuh)). `SetPipeline` is the exact precedent: host swaps a runtime
  program over compiled registries. Coordination adds enable/disable/update-param commands in the same
  channel.
- Naming convention to preserve:
  - host methods are snake_case (`set_pipeline`, `update_config`, `update_directive`);
  - device command enum / payloads are PascalCase (`SetPipeline`, `UpdateConfigPayload`);
  - debug-only helpers may stay explicit (`InjectTestCoord`) rather than looking like normal API.

D5.10b / D5.12 concrete shape (mock ABI; names may move to SDK headers in Step 6):

```cpp
// Compile-time caps, like MAX_PIPELINE_STAGES / MAX_BLOCK_CLASS.
static constexpr uint32_t MAX_ENABLED_COORDS = 16;
static constexpr uint32_t COORD_URGENCY_LEVELS = 3;

enum class CoordUrgencyLayer : uint8_t {
    FaultControl       = 0,  // abort/fail-stop/future recovery control
    EfficiencyCritical = 1,  // hot-expert migration: performance-sensitive, not correctness-critical
    Background         = 2,  // heartbeat, KV pressure/size monitor, slow maintenance
};
static_assert(COORD_URGENCY_LEVELS >= 3,
              "Step 5 default architecture expects fault, efficiency, and background layers");

struct EnabledCoordEntry {
    cuda::atomic<uint32_t, cuda::thread_scope_system> enabled{0};
    ConditionType condition;       // e.g. ExpertHotspot
    CoordType     raises;          // e.g. ExpertShare
    uint8_t       urgency_layer;   // < COORD_URGENCY_LEVELS
    uint16_t      param_slot;      // optional index into a typed/runtime param table
    uint32_t      generation;      // bumps on enable/disable/update to drop stale scans
};

struct CoordLayerIndex {
    uint16_t entries[MAX_ENABLED_COORDS];
    uint16_t count;
};

struct CoordTriggerControl {
    // Durable enablement table in HBM/device-visible memory. Registration says what exists;
    // this table says what this running TAPID instance actually evaluates.
    EnabledCoordEntry entries[MAX_ENABLED_COORDS];
    CoordLayerIndex   enabled_by_layer[COORD_URGENCY_LEVELS];
};
```

Host-facing control follows current `HostScheduler` style (`set_pipeline`, `update_config`):

```cpp
struct EnableCoordPayload {
    uint16_t      slot;            // < MAX_ENABLED_COORDS
    ConditionType condition;
    CoordType     raises;
    uint8_t       urgency_layer;   // < COORD_URGENCY_LEVELS
    uint16_t      param_slot;
};

struct DisableCoordPayload {
    uint16_t slot;
};

struct UpdateCoordParamsPayload {
    uint16_t slot;
    uint16_t param_slot;           // or inline param bytes if the payload remains small enough
};

enum class HostCommandType : uint32_t {
    // existing:
    None = 0,
    SetPipeline = 1,
    UpdateDirective = 2,
    UpdateConfig = 3,

    // Step 5:
    EnableCoord = 4,
    DisableCoord = 5,
    UpdateCoordParams = 6,
#ifdef TAPID_TEST_COORD
    DebugInjectCoord = 7,          // one-shot escape hatch, not normal runtime API
#endif
};

class HostScheduler {
public:
    HostCommandResult enable_coord(const EnableCoordPayload& payload,
                                   std::chrono::milliseconds timeout);
    HostCommandResult disable_coord(uint16_t slot,
                                    std::chrono::milliseconds timeout);
    HostCommandResult update_coord_params(const UpdateCoordParamsPayload& payload,
                                          std::chrono::milliseconds timeout);
};
```

The trigger/posting path scans enabled coordinations by urgency layer and posts into the ordinary
`CoordRequestQueue` only when a condition fires. It does not create one durable request list per urgency
layer:

```cpp
__device__ void CoordTriggerDaemon()
{
    while (ShouldRun()) {
        for (uint32_t layer = 0; layer < COORD_URGENCY_LEVELS; ++layer) {
            CoordLayerIndex& idx = g_coord_trigger_control.enabled_by_layer[layer];
            for (uint32_t i = 0; i < idx.count; ++i) {
                EnabledCoordEntry& e = g_coord_trigger_control.entries[idx.entries[i]];
                if (e.enabled.load(cuda::memory_order_acquire) == 0u) continue;

                CoordTriggerEvent ev{};
                const CoordTrigger& trigger = g_coord_triggers[(uint32_t)e.condition];
                if (!trigger.condition(/* state + params */, ev)) continue;

                CoordRequest req{};
                g_request_ops[(uint32_t)e.raises].build_request(req, ev);
                req.type = e.raises;
                PostCoordRequest(req);       // writes the shared durable CR pool
                ArmReadyRequest(req, layer); // ready/index queues carry urgency
            }
        }
        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
}
```

D5.12 ready queues are indexes/refs into the shared durable record pools:

```cpp
struct CoordReadyRef {
    uint16_t slot;
    uint32_t generation;
};

struct CoordReadyLayer {
    CoordReadyRef request_ready[CR_QUEUE_CAPACITY];
    CoordReadyRef grant_ready[GRANT_LIST_CAPACITY];
    uint16_t request_head, request_tail;
    uint16_t grant_head, grant_tail;
};

struct CoordReadyQueues {
    CoordReadyLayer layer[COORD_URGENCY_LEVELS];
};

__device__ bool PopNextReadyRequest(CoordReadyRef& out)
{
    for (uint32_t layer = 0; layer < COORD_URGENCY_LEVELS; ++layer) {
        if (TryPopRequestReady(g_coord_ready.layer[layer], out)) return true;
    }
    return false;
}
```

D5.13 host-signal ABI mock (generalizes `HostActionInstruction`/`HostActionQueue`; names may move to SDK
headers in Step 6):

```cpp
static constexpr uint32_t MAX_HOST_SIGNAL = 16;             // registered signal ids
static constexpr uint32_t HOST_SIGNAL_PAYLOAD_WORDS = 24;   // > COORD_USER_WORDS: DMA wants page lists
                                                            // (24*4 = 96 B/cell payload)

enum class HostSignalCompletion : uint8_t { Immediate, StreamOrdered };

struct HostSignalCell {
    uint32_t signal_id;                          // registered SignalId
    uint32_t generation;                         // bumps on reclaim; guards stale refs
    uint32_t payload[HOST_SIGNAL_PAYLOAD_WORDS]; // §5B wildcard discipline; CoordXferBlock view fits here
    cuda::atomic<uint32_t, cuda::thread_scope_system> state{0}; // 0 empty, 1 device-published, 2 host-done
};

struct HostSignalPool {   // same ring shape as today's HostActionQueue
    HostSignalCell cells[HOST_SIGNAL_QUEUE_CAPACITY];
    cuda::atomic<uint32_t, cuda::thread_scope_system> head{0}, tail{0};
};

struct HostSignalRef { uint16_t cell; uint32_t generation; };

// Device ABI (substrate; callable from any daemon leaf):
__device__ HostSignalRef EmitHostSignal(uint32_t signal_id, const void* payload, uint32_t words);
__device__ bool          HostSignalDone(HostSignalRef ref);   // acquire; generation-checked

// Host side (plain C++; no device symbol — like REGISTER_LAYER_SHAPE):
using HostSignalHandler = void(*)(const HostSignalCell&, cudaStream_t coord_stream);
struct HostSignalEntry { HostSignalHandler fn; HostSignalCompletion completion; const char* name; };
// g_host_signal_handlers[MAX_HOST_SIGNAL] filled by REGISTER_HOST_SIGNAL registrars.
// ActionMonitor loop: drain published cells → handler(cell, stream) → Immediate: flip done now;
// StreamOrdered: after batched cudaStreamQuery sync (existing tail), flip done for the batch.
```

D5.14 payload discipline mock (spine unchanged fields elided):

```cpp
static constexpr uint32_t COORD_USER_WORDS = 8;   // config.cuh

struct CoordXferBlock {          // p2p convention: requester fills src, provider fills dst
    void*    src;
    void*    dst;
    uint64_t bytes;
    uint32_t src_dev, dst_dev;
};

// CoordRequest / CoordGrant each gain:  CoordXferBlock xfer;  uint32_t user[COORD_USER_WORDS];
// CoordTriggerEvent = { ConditionType condition; CoordType raises; uint32_t user[COORD_USER_WORDS]; }
// SDK typed view (Step 6 header; the static_assert IS the contract):
template <typename T> __device__ T& CoordUserView(uint32_t (&user)[COORD_USER_WORDS]) {
    static_assert(sizeof(T) <= COORD_USER_WORDS * sizeof(uint32_t));
    return *reinterpret_cast<T*>(user);
}
```

In short: compiled registry = available mechanism; `CoordTriggerControl` = runtime-enabled coordinations;
`CoordRequestQueue` / `CoordGrantList` = canonical durable lifecycle storage; per-layer ready queues =
urgency/fairness scheduling; `HostSignalPool` + registered handlers = the device→host command substrate;
spine + xfer + wildcard words = the payload ABI.

## File-Level Edit Plan

| File | Change |
|------|--------|
| `include/config.cuh` | add `MAX_COORD_TYPE`, `MAX_CONDITION_TYPE`, `MAX_ENABLED_COORDS`, `COORD_URGENCY_LEVELS`, `COORD_USER_WORDS`, `MAX_HOST_SIGNAL`, `HOST_SIGNAL_PAYLOAD_WORDS` (mirror `MAX_BLOCK_CLASS` style); keep/rename `HOST_ACTION_QUEUE_CAPACITY` → `HOST_SIGNAL_QUEUE_CAPACITY`. |
| `include/buffer_types.cuh` | add `CoordLifecycle` enum, `CoordTriggerEvent` (condition/raises + `user[]` words, §5B), `RequestOP`, `GrantOP`, `CoordProtocol` (segment policy = `{run_mode, CoordSegmentStop, max_steps, timeout_ns}` — **no urgency field, no milestone enum**), `CoordTrigger`, `TransportIntent` structs; `CoordXferBlock` + `user[COORD_USER_WORDS]` on `CoordRequest`/`CoordGrant` (§5B); `CoordReadyBits` (forward bits + **separate** `cr_retract`/`cg_revoke` channel) + a per-slot **generation/epoch** on `CoordRequest`/`CoordGrant`; `CoordTriggerControl` (enabled-coordination table + per-layer enabled indexes), `CoordReadyQueues` (per-layer ready refs into shared request/grant pools); generalize `HostActionInstruction`/`HostActionQueue` → `HostSignalCell`/`HostSignalPool` (§5A); new `HostCommandType` arms (`EnableCoord`/`DisableCoord`/`UpdateCoordParams`, plus debug-only inject if kept) + payloads (`static_assert` ≤ `CMD_PAYLOAD_BYTES`). |
| `include/coordinate_daemons.cuh` | declare `g_request_ops[]`, `g_grant_ops[]`, `g_coord_proto[]`, `g_coord_triggers[]`; add the init/registration entry point; device emit/poll ABI (`EmitHostSignal`/`HostSignalDone`). |
| `src/coordinate_daemons.cu` | delete the 5 `switch` bodies (→ registered fns); make the existing `CoordRequester` / `CoordRequestTracker` / `CoordProvider` / `CoordGrantTracker` entry points registry-driven as the Trigger / Request / Provider / Grant daemons (1:1, no merge); convert blocking drains/waits → one-step-per-scan; register `ExpertShare` + `TestEcho` entries; add `HostCommandDecoder` arms for enable/disable/update params; Trigger daemon scans enabled coordinations by urgency layer and posts into the shared `CoordRequestQueue`. |
| `src/device_agent.cu` | `StartActionMonitor`: replace the `switch (instr.type)` body with a lookup into the host-signal handler table (registered `HostSignalEntry`); keep the generic tail (batched `cudaStreamQuery` sync + `done` release-store) for `StreamOrdered`; flip `done` at handler return for `Immediate`; register the ExpertShare DMA arm as the first handler (dogfood) and the `TAPID_TEST_COORD` no-op as an `Immediate` handler. |
| `include/device_config.cuh` | tables live in `__device__` globals (D5.3); add accessors if needed; host-signal pool pointer rides `d_config` like `hcq`. |
| host registrar path (`src/registries.cu` slice) | host-side `g_host_signal_handlers[MAX_HOST_SIGNAL]` table + name strings on coordination-plane registrar entries (D5.15 plumbing; the public `dump_config` API itself is Step 6). |
| host launch path | launch the **4** coordination blocks/warps (Trigger, Request, Provider, Grant) — same count as the phase-2 entry points, now registry-driven. |
| `tests/coord_registry_test.cu` (new) | TestEcho-through-tables, four-daemon equivalence against the current lifecycle sequence, synthetic OneShot stub, ExpertShare regression, host-signal roundtrip. |
| `Makefile` | add `coord-registry-test` target (single-call nvcc style, like existing phase tests). |

## Implementation Tasks

### A. Registry types
- [ ] `include/config.cuh`: `MAX_COORD_TYPE`, `MAX_CONDITION_TYPE`, `COORD_USER_WORDS`, `MAX_HOST_SIGNAL`,
  `HOST_SIGNAL_PAYLOAD_WORDS`.
- [ ] `include/buffer_types.cuh`: `CoordLifecycle{Persistent,OneShot}`, `CoordTriggerEvent`
  (condition/raises + wildcard words, §5B), `RequestOP` (3 fns), `GrantOP` (5 fns),
  `CoordProtocol{lifecycle, establish, steady_or_retract}` with
  `CoordSegmentPolicy{run_mode, CoordSegmentStop, max_steps, timeout_ns}` (D5.8 amendment: no urgency
  field; `CoordSegmentStop{cr_target, cg_target}` replaces the milestone enum), `CoordTrigger`,
  `TransportIntent` union (`DirectWriteIntent | TransportAction`).
- [ ] Payload discipline (D5.14): `CoordXferBlock` + `uint32_t user[COORD_USER_WORDS]` on
  `CoordRequest`/`CoordGrant`; keep the existing spine fields (`status`, back-pointers, `swap_slot_idx` →
  `resource_slot` naming pass optional); migrate today's `expert_id`-style fields of the two existing types
  into typed views over `user[]`.
- [ ] `include/coordinate_daemons.cuh`: declare the four tables (`g_request_ops`/`g_grant_ops`/
  `g_coord_proto`/`g_coord_triggers`) + registration entry; use device-global table storage per D5.3 before
  the daemon edits spread.
- [ ] Register `ExpertShare`/`TestEcho` as `CoordLifecycle::Persistent`. Add a synthetic no-op
  `OneShotEcho`/third type in the test build only to exercise reclaim semantics; real `KVMigrate` remains
  deferred to 5b.

### B. Move switch bodies + requester leaves → registered fns
- [ ] `ConditionDispatch` → `CoordTrigger.condition`+`raises`; move `ExpertShareCondition` verbatim.
- [ ] `CoordRequesterPoster` → `RequestOP.build_request(CoordTriggerEvent)`; retraction → `should_retract`.
- [ ] `FulfillPreClaimCheck`→`can_take`, `FulfillResourceAlloc`→`claim`,
  `FulfillFinalizeDispatch`→`finalize`, `RetractDrainDispatch`→`retract_drain`.
- [ ] Add `GrantOP.propose_transport` emitting `DirectWriteIntent | TransportAction`; `ExpertShare`
  proposes the existing host-init memcpy path (D5.6), which the runtime executes via the registered
  host signal (§E). Per the D5.6 amendment: `DirectWriteIntent` execution goes through the substrate
  `FencedPeerStore`; transport admission = the claim-reserved destination (never the data-plane
  recv-ring/DataBlock ledger).
- [ ] Register `ExpertShare` + `TestEcho` `RequestOP`/`GrantOP` entries at init.
- [ ] Missing-entry lookup is explicit (reports the error; does not silently advance lifecycle).

### C. Make the 4 entry points registry-driven (topology + lifecycle unchanged)
- [ ] **Trigger daemon** (← `CoordRequester`) = runtime-enabled coordination scanner: walk `CoordTriggerControl`
  by urgency layer, evaluate enabled conditions, call `RequestOP.build_request` on fire, post into the shared
  `CoordRequestQueue`, and arm the proper request-ready ref.
- [ ] **Request daemon** (← `CoordRequestTracker`) = request lifecycle executor: scan/consume ready active
  `CoordRequest`s; advance `CR_*` per the record's segment policy (one ready step, or a bounded `High` burst);
  permit grants, observe fulfillment/cancel, initiate retraction, and clean requester-owned request slots. It
  does not evaluate hotspot/trigger conditions.
- [ ] **Provider daemon** (← `CoordProvider`) = grant originator: seek/claim open peer requests across devices,
  build the grant via `GrantOP.can_take`/`claim`, post the `CoordGrant`, and arm grant readiness. It does not
  march `CG_*` past creation.
- [ ] **Grant daemon** (← `CoordGrantTracker`) = grant lifecycle executor: scan/consume ready local
  `CoordGrant`s; advance `CG_*` per the record's segment policy (one ready step, or a bounded `High` burst);
  conduct transport, finalize, drain/reclaim; preserve memcpy→router-map order.
- [ ] Convert every blocking wait (drain, memcpy completion) to a polled one-step-per-scan advance so neither
  seeking (Provider) nor `CG_*` marching (Grant) stalls the other (D5.5 precondition). The seek/track boundary
  is inherited from phase-2, not introduced.
- [ ] **ACTIVE-exit branch (D5.7).** At `CG_ACTIVE`/`CR_FULFILLED`, the loop reads
  `g_coord_proto[type].lifecycle`: `Persistent` → park, wait for `should_retract`/revoke (today's path);
  `OneShot` → after `finalize` publishes (block-ready/location flip), self-reclaim → EMPTY. **Hold
  publish-before-reclaim**: reclaim only after the published bit is visible to the consumer (mirror the
  SBW ready-flip-before-reuse discipline). 5a production types exercise only `Persistent`; the test-only
  synthetic type exercises `OneShot`.
- [ ] **OneShot cleanup ownership.** The Grant daemon (provider side) cleans only its local `CG_*` slot after
  publication; the Request daemon (requester side) cleans only its local `CR_*` slot after observing
  `CR_FULFILLED`. Provider-side cleanup must use fields cached in `CoordGrant`, not requester fields that may
  be reclaimed.
- [ ] **Lifecycle hook validation.** Persistent entries must provide `should_retract`/`retract_drain` unless
  explicitly non-retractable; OneShot entries must leave those hooks null/ignored and runtime must not call
  them on the happy path.
- [ ] **Targeted readiness / baton (D5.11).** Ready-bits are a baton: the transition owner arms exactly one
  successor bit (**release**, after the state write); the consumer disarms itself on acting. Keep
  `cr_retract`/`cg_revoke` a **separate** channel from the forward bits. **Generation-qualify** each slot
  (per-`CoordRequest`/`CoordGrant` epoch); the consumer validates state **and** generation (**acquire**)
  and drops mismatches, so slot reuse cannot resurrect a stale baton.
- [ ] **Audit-scan backstop.** A bounded full-list slice each pass re-derives ready targets for any wedged
  record (dropped baton) and flags stuck records — the correctness net, not the hot path.
- [ ] Host launch: 4 resident coordination blocks/warps (Trigger, Request, Provider, Grant) — the same count
  as the phase-2 entry points, now registry-driven.
- [ ] **Urgency-layer scheduling (D5.12).** Add `COORD_URGENCY_LEVELS` (default 3) and keep durable
  `CoordRequest` / `CoordGrant` storage shared. Partition enabled/ready indexes by urgency layer so
  fault/control, efficiency-critical coordination, and background monitoring can be scheduled by a generic
  fairness loop without duplicating lifecycle storage. Do not bake in MoE-frequency assumptions that a
  larger pool or later per-layer capacity split could not relax.

### D. Runtime-controlled triggering (host-live) — DESIGN §5 / D5.10
- [ ] `CoordTriggerControl` (device-resident `__device__` global, D5.3): an `armed` bitmask over
  `ConditionType`, the `RuntimeConfig` param surface (reuse), and an enabled-coordination table
  (`MAX_ENABLED_COORDS`, D5.10b) partitioned by urgency layer (D5.12).
- [ ] New `HostCommandType` arms: enable/disable a registered coordination entry, update its runtime
  parameters, and optionally inject a typed request for debug/operator use only; reuse the `HostCommand`
  `ready` release/acquire discipline; `static_assert` payload ≤ `CMD_PAYLOAD_BYTES`.
- [ ] `HostCommandDecoder` ([:117](../../../../src/coordinate_daemons.cu)) handles the arms:
  `EnableCoord` validates the registered `ConditionType`/`CoordType` pair and fills one enabled slot;
  `DisableCoord` clears the slot and bumps its generation; `UpdateCoordParams` retargets its param slot or
  param payload. Retune may reuse `UpdateConfig` for global fields and `UpdateCoordParams` for per-enabled
  coordination state.
- [ ] Trigger/posting path each pass: walk enabled entries by urgency layer, evaluate only enabled
  conditions against current params, call `RequestOP.build_request` when a condition fires, post into the
  shared `CoordRequestQueue`, then arm the proper per-layer ready ref. Do **not** treat host control as
  "host posts a request once" in the normal path.
- [ ] Boundary guard: reject enable of an unregistered `ConditionType`/`CoordType` pair, out-of-range
  `MAX_ENABLED_COORDS` slot, invalid urgency layer, bad param slot, or one-off debug injection of an
  unregistered type (`InvalidPayload`). The host can never inject an illegal transition or unregistered
  protocol.
- [ ] Arm granularity is per-`ConditionType` (D5.10a); primary control surface is the enabled-coordination
  table (D5.10b), with one-off injection kept outside the normal coordination API.
- [ ] Introspection plumbing (D5.15): coordination-plane registrar entries carry a host-side name string;
  keep a host-side accepted snapshot of the enabled table so Step 6's `dump_config` reads mirrors, not
  device state. The public API surface itself is Step 6.

### E. Host-signal substrate (D5.13, DESIGN §5A)
- [ ] `HostSignalCell`/`HostSignalPool` replace `HostActionInstruction`/`HostActionQueue`
  ([buffer_types.cuh:837/848](../../../../include/buffer_types.cuh)): signal id + generation + payload
  words + `state` (0 empty → 1 device-published → 2 host-done → 0 reclaimed, release/acquire — the
  `HostCommand` `ready` discipline mirrored device→host).
- [ ] Device ABI: `EmitHostSignal(signal_id, payload)` → `HostSignalRef{cell, generation}` (substrate
  picks + stamps the cell; the dev never declares a flag byte); `HostSignalDone(ref)` acquire-poll with
  generation check.
- [ ] Host side: `g_host_signal_handlers[MAX_HOST_SIGNAL]` (`{fn, completion, name}`), filled by
  registrars (plain host C++, no device symbol — the `REGISTER_LAYER_SHAPE` pattern). Registration is
  static/registration-time; no dynamic device-side flag creation.
- [ ] `StartActionMonitor` ([device_agent.cu:839](../../../../src/device_agent.cu)): `switch (instr.type)`
  → handler-table lookup. Keep the existing generic tail verbatim (drain published cells → handler
  enqueues sub-action → batched `cudaStreamQuery` sync → `done` release-store); add the `Immediate` mode
  (flip done at handler return, no stream sync).
- [ ] Dogfood: the `ExpertShare` `cudaMemcpyPeerAsync` arm becomes the first registered `StreamOrdered`
  handler; `TAPID_TEST_COORD` `TestEcho` becomes an `Immediate` no-op handler. Grant-daemon call sites
  switch from hand-rolled queue pushes to `EmitHostSignal`.
- [ ] Completion is input readiness, not a baton (D5.11 amendment): the emitting daemon polls `done` under
  its segment policy — bounded poll inside a `BurstToMilestone` window, once per selected step otherwise.
  On yield-while-pending, the owner re-arms its **own** ready bit before yielding (self-arm = the "exactly
  one successor" arm), so pending records never drop to the audit scan.
- [ ] Boundary guard: handlers receive only the cell + stream; no coordination-record access. Emitting an
  unregistered signal id is an explicit error (same surface as missing-entry lookup). Coordination-plane
  instance only; the data-plane sibling (`JobHandlerMode::HOST`) stays reserved for 5b with its own
  pool/thread.

### F. Tests
- [ ] `tests/coord_registry_test.cu` — `TestEcho` flow (`TAPID_TEST_COORD`) through the tables; assert every
  `CR_*`/`CG_*` transition matches the pre-refactor `switch` path.
- [ ] Four-daemon equivalence: Trigger + Request + Provider + Grant produce the same `CR_*`/`CG_*` transition
  sequence as the current phase-2 realization; assert request tracking is not gated by trigger scans and
  seeking (Provider) is not starved while a grant drains (Grant).
- [ ] Synthetic `OneShotEcho`/third `CoordType` registered via `RequestOP`+`GrantOP` entries only (no daemon
  edit) → post→grant→finalize→publish-before-reclaim→clean. Proves both "register, don't edit" and the
  lifecycle branch, without implementing real KV migration.
- [ ] Regression: `ExpertShare` migration grants, activates the router map, drains, retracts on idle
  (`ProviderIdleRetractIters`).
- [ ] Baton/ABA test: a reclaimed-then-refilled slot carrying a stale ready-bit is **not** falsely
  actionable (generation check); a dropped-baton record is recovered by the audit scan; retraction asserted
  mid-transport is not lost (separate `cr_retract`/`cg_revoke` channel).
- [ ] Runtime-trigger test: `enable_coord`/`disable_coord` silences/re-enables `ExpertShare` live;
  `update_config` or `update_coord_params` retunes `hotspot_sb_threshold`/coord params mid-run; debug-only
  injection posts a `TestEcho` with no autonomous condition; injection of an unregistered type is rejected.
- [ ] Host-signal test: device emit → registered handler → done flip roundtrip for both completion modes;
  ExpertShare migration DMA runs through the registered handler with unchanged `CR_*`/`CG_*` sequence;
  emit of an unregistered signal id errors; a stale `HostSignalRef` (reclaimed + refilled cell) reads
  not-done, never falsely done (generation check).
- [ ] Segment-stop test: a `BurstToMilestone` segment stops at its `CoordSegmentStop` target state, at
  budget, and at unready input (pending host signal) — and re-arms itself on the unready-input exit.
- [ ] `Makefile` target `coord-registry-test`.

### G. Verify on node
- [ ] `make coord-registry-test ARCH=sm_89 && ./build/coord_registry_test` → PASS.
- [ ] Record GPU model/topology, node name, commit, and command output in
  [PROGRESS_step5_coordop.md](PROGRESS_step5_coordop.md).
