# Phase 4B — Device-Initiated Reactive System (CoordSystem)

## Goal

Generalize the existing CoordRequester/CoordProvider daemons (formerly HelpRequester/HelpProvider)
from a hardcoded MoE expert-sharing protocol into a dispatch-driven coordination framework.
Any condition a device detects
autonomously can trigger a typed coordinated response — without blocking other compute flows
and without waiting for the host to observe, decide, and act.

## Status: COMPLETE (in-tree scope)

Landed: full `Help*`→`Coord*` rename, `CoordType`/`ConditionType` dispatch at all five
per-leaf seams (condition, provider-initiate, host-action, device-finalize, retract-drain),
the genericized requester/provider loops (`ConditionDispatch`/`ExpertShareCondition`,
`FulfillPreClaimCheck`/`FulfillResourceAlloc`), the typed `CoordRequest` payload union, and a
test-only `TestEcho` dummy validating the whole multi-party state machine. Deferred (post-phase-6
developer-extension track): the `REGISTER_*` macros / dynamic function-pointer registry — dispatch
is explicit `switch`, equivalent in capability for the fixed in-tree enum (see
[PROGRESS.md](PROGRESS.html)).

---

## Motivation and Context

Phase 4A (RuntimeConfig) built the **host→device** reactive direction: host writes a tuning
parameter, GPU observes it on the next loop iteration. Phase 4B builds the **device→host/peer**
reactive direction: GPU detects a condition, initiates a coordination response, host executes
only the parts it must (DMA, etc.).

The original HelpSystem — now CoordRequester/CoordProvider/CoordGrantTracker — already implements
this pattern — but hardcoded for one specific use case: MoE expert weight migration triggered
by scoreboard hotspot detection. The protocol machinery (CAS-based claim, state machine, host
DMA relay) is entirely generic. Only the condition detector and the fulfillment action are
MoE-specific.

Phase 4B extracts that generic protocol behind compiled `switch` dispatch, then ports the existing
MoE behavior onto the first entry (`CoordType::ExpertShare`). No behavioral change to the
existing path — all current E2E tests must continue to pass.

**Why device-initiated matters:**

Traditional inference engines observe condition on host → host decides → host acts. Round-trip
latency: PCIe read + decision + PCIe write ≈ 5–20µs per event. For conditions that require
fast response (expert hotspot, KV memory pressure, token queue overflow), this latency is
unacceptable.

TAPID's approach: GPU detects condition in the daemon loop → writes a CoordRequest to its own
queue (device-local write, ~nanoseconds) → other GPU daemons observe and claim via P2P atomic
→ heavy actions (DMA) are delegated to host ActionMonitor. Detection and initiation latency ≈ 0.
Host involvement latency is bounded by `HOST_MONITOR_SLEEP_MS` but is off the critical path.

---

## Architecture

### What changes

```
Before (Phase 4B):                      After (Phase 4B):

HelpRequester daemon                    CoordRequester daemon
  hardcoded: detect hotspot               dispatch: ConditionRegistry[ConditionType]
  hardcoded: format HelpRequest           dispatch: condition-specific format_fn

HelpProvider daemon                     CoordProvider daemon
  hardcoded: scan HRQs                    dispatch: FulfillmentRegistry[CoordType]
  hardcoded: claim + initiate memcpy      dispatch: fulfillment-specific initiate_fn

MemcpyMonitor (host thread)             ActionMonitor (host thread, replaces MemcpyMonitor)
  hardcoded: cudaMemcpyPeerAsync          dispatch: HostActionRegistry[CoordType]
  hardcoded: advance swap slot state      dispatch: action-specific execute_fn
```

State machine (`CoordStatus`: EMPTY → PENDING → CLAIMED → GRANTED → FULFILLED → STALED →
CANCELED) is unchanged and fully reused. It was already generic.

### New enums and structs

```cpp
// Replaces HelpRequestStatus enum (same values, generic names):
enum class CoordStatus : uint8_t {
    Empty,
    Pending,    // request posted, awaiting provider CAS
    Claimed,    // provider won CAS
    Granted,    // host DMA (or other action) initiated
    Fulfilled,  // provider actively serving
    Staled,     // requester signaling retraction
    Canceled,   // provider confirmed retraction
};

// Typed coordination request (replaces HelpRequest):
enum class CoordType : uint8_t {
    ExpertShare,        // existing: copy expert weight + share tile queue
    KvPageTransfer,     // future: migrate KV cache pages to another device
    TokenReroute,       // future: redirect token stream to underloaded device
    // more: add in source + rebuild
};

struct CoordRequest {
    CoordType   type;
    uint32_t    requesting_device;
    uint32_t    provider_device;       // filled by provider after CAS
    uint32_t    grant_slot_idx;        // protocol-level: which grant slot on provider (see Design Decision 1)
    union {
        // CoordType::ExpertShare — swap_slot_idx lives here, not in base (Design Decision 1)
        struct { float* matrix; uint32_t expert_id; uint32_t swap_slot_idx; } expert_share;
        struct { uint32_t page_ids[8]; uint32_t n_pages; }  kv_xfer; // CoordType::KvPageTransfer
        uint8_t  raw[32];
    } payload;
    cuda::atomic<CoordStatus, cuda::thread_scope_system> status{CoordStatus::Empty};
};

// Condition type — what the requester daemon detects:
enum class ConditionType : uint8_t {
    ExpertHotspot,   // existing: too many tokens routed to one expert
    KvPressure,      // future: KV pool near-full
    QueueDepth,      // future: job queue depth threshold
    // more: add in source + rebuild
};
```

### GPU-side registries

```cpp
// Condition registry: detect + format CoordRequest
// Runs in CoordRequester daemon block.
typedef bool (*ConditionDetectFn)(const DeviceConfig*, CoordRequest* out);
#define REGISTER_CONDITION(ct, detect_fn) // expands to case in ConditionDispatch

__device__ bool ConditionDispatch(ConditionType ct, const DeviceConfig* cfg, CoordRequest* out) {
    switch (ct) {
        case ConditionType::ExpertHotspot: return detect_expert_hotspot(cfg, out);
        // ...
    }
}

// Fulfillment registry: claim + initiate (may write HostActionInstruction)
// Runs in CoordProvider daemon block.
typedef void (*FulfillInitiateFn)(DeviceConfig*, CoordGrant*, CoordRequest*);
#define REGISTER_FULFILLMENT(ct, initiate_fn, retract_fn) // expands to case in FulfillDispatch

__device__ void FulfillDispatch(CoordType ct, DeviceConfig* cfg,
                                CoordGrant* grant, CoordRequest* req) {
    switch (ct) {
        case CoordType::ExpertShare: expert_share_initiate(cfg, grant, req); break;
        // ...
    }
}
```

### Host-side ActionMonitor

Replaces `MemcpyMonitor`. Polls `HostActionQueue` (pinned-mapped, GPU writes).
Dispatches by `CoordType`. The ExpertShare action preserves the old `cudaMemcpyPeerAsync` path
as one dispatch case — no behavioral change.

```cpp
struct HostActionInstruction {
    CoordType   type;
    uint32_t    src_device;
    uint32_t    dst_device;
    uint32_t    coord_slot_idx;   // back-pointer into CoordRequestQueue slot; the owning daemon
                                  // (not the host) advances CoordRequest[...].status (Design Decision 2)
    union {
        struct { float* src; float* dst; size_t bytes; } memcpy;  // ExpertShare / KvPageTransfer
        uint8_t raw[40];
    } payload;
    // Retained: host→GPU completion handoff. Host writes 1 after cudaStreamSynchronize; the owning
    // daemon waits on it, then publishes device side-effects and advances status (Design Decision 2).
    cuda::atomic<uint32_t, cuda::thread_scope_system> done{0};
};

// Host dispatch:
void ActionMonitor::Execute(HostActionInstruction* instr) {
    switch (instr->type) {
        case CoordType::ExpertShare:    execute_expert_memcpy(instr);    break;
        case CoordType::KvPageTransfer: execute_kv_page_transfer(instr); break;
    }
}
```

### Daemon block layout (unchanged count)

Block 2 (HelpRequester) → **CoordRequester**: polls ConditionRegistry; posts CoordRequests.
Block 3 (HelpRequestTracker) → **CoordRequestTracker**: unchanged logic, generic struct names.
Block 4 (HelpProvider) → **CoordProvider**: scans peer CoordRequestQueues; dispatches FulfillRegistry.
Block 5 (HelpGrantTracker) → **CoordGrantTracker**: unchanged logic, generic struct names.

No new blocks. Same P2P atomic protocol. Same retraction path.

---

## Existing Use Case: ExpertShare

After refactor, MoE expert sharing is compiled in as:

```cpp
REGISTER_CONDITION(ConditionType::ExpertHotspot, detect_expert_hotspot)
REGISTER_FULFILLMENT(CoordType::ExpertShare, expert_share_initiate, expert_share_retract)
// host side:
REGISTER_HOST_ACTION(CoordType::ExpertShare, execute_expert_memcpy)
```

The detection logic (`detect_expert_hotspot`) = current `ExpertShareCondition` hotspot check
(`HotSpotIdentifier` + guards, reached via `ConditionDispatch`).
The initiation logic (`expert_share_initiate`) = current `FulfillResourceAlloc` swap-slot claim
+ the `HostActionInstruction` write in `TriggerHostAction`.
The host execution (`execute_expert_memcpy`) = current `ActionMonitor` `cudaMemcpyPeerAsync` path.

Zero behavioral change. All existing E2E tests pass unmodified.

---

## Future Use Cases (internal, post-demo)

```
CoordType::KvPageTransfer   — KV cache eviction: GPU detects pool pressure,
                               requests peer to accept pages, MemcpyPeerAsync transfers blocks,
                               both devices update page tables.

CoordType::TokenReroute     — Router detects expert queue depth imbalance,
                               redirects tokens to underloaded device without host involvement.
```

Each new in-tree use case = one `CoordType` enum value + 2–3 handler functions +
REGISTER_* macros + rebuild. No changes to daemon loop structure or state machine — the
extension point is the compiled registry, not the loop.

A polished developer-facing extension API for out-of-tree modules is not part of Phase 4B.
That belongs to the Post-Phase 6 continuation track in the grand roadmap, alongside similar
extension surfaces for `REGISTER_WORKER` and `REGISTER_CONTROL`.

---

## Resolved Design Decisions

### Decision 1 — `grant_slot_idx` stays in base, `swap_slot_idx` moves to payload

`grant_slot_idx` is **protocol-level**: every CoordType that goes through the CAS claim cycle
allocates a grant slot on the provider. It tracks "what help this device actually provided."
Universal → stays in the base `CoordRequest` struct.

`swap_slot_idx` is **action-specific**: it indexes the expert swap buffer, meaningful only for
ExpertShare. Other CoordTypes (e.g. TokenReroute) have no associated memory region. → moved into
`payload.expert_share`.

**Phase 5 forward-compat:** Phase 5 replaces per-expert buffers with a single large weight buffer
addressed by `{offset, size, dtype}`. When that lands, `swap_slot_idx` inside the payload union
evolves into a descriptor like `{ uint64_t buffer_offset; uint32_t size; uint16_t dtype_flags; }`.
Because it lives inside the per-type payload union, this redesign touches **only the ExpertShare /
KvPageTransfer payload members** — the base struct and all other CoordTypes are unaffected. This is
exactly why the field does not belong in the base struct.

### Decision 2 — Completion is two-staged: performer signals its sub-action, owning daemon advances the state machine

Verified against current code ([`src/coordinate_daemons.cu`](../../../src/coordinate_daemons.cu)
`TriggerHostMemcpy` / `SwapStateActivator`, [`src/device_agent.cu`](../../../src/device_agent.cu)
`StartMemcpyMonitor`). The naive "host writes `Fulfilled` directly and we drop the `done` flag"
is **wrong** and would break the protocol. Reason:

`CoordStatus::Fulfilled` means *"serveable."* For ExpertShare, serveable requires two
**device-resident** publishes the host cannot perform:
- the swap-slot semaphore → `SE_ACTIVE`
- `router_map->expert_to_devices[expert_id][self_device_id] = 1`

Only the provider GPU daemon can write those, and they must become visible (`__threadfence_system`)
**before** the `Fulfilled` transition, or the router would advertise an expert that isn't actually
serving yet.

So completion runs in two stages:

1. **Performer signals its sub-action.** The host `ActionMonitor` does `cudaMemcpyPeerAsync` +
   `cudaStreamSynchronize`, then writes `instr.done = 1`. This signals only *"the bytes landed"* —
   the host cannot know or assert protocol-level serveability. (Only the performer can observe
   completion of its own op; for a future GPU-performed P2P action, that GPU daemon is the performer.)
2. **The CoordType-owning daemon advances the state machine.** The provider's `CoordGrantTracker`
   block spin-waits on `instr.done`, then publishes the device-resident side effects (swap slot +
   router map) under `__threadfence_system`, and only then writes `CoordStatus::Fulfilled` into the
   requester's slot via P2P, and `grant → Active`.

**Consequence:** the `done` flag is **retained** in `HostActionInstruction` — it is the host→GPU
completion handoff that gates the owning daemon's publish step, not a redundant signal.
`CoordGrantTracker` logic is the existing `HelpGrantTracker` logic, renamed; the post-action publish
(`SwapStateActivator`) becomes the per-CoordType fulfillment-finalize step, dispatched by `CoordType`.

Edge case for a **pure GPU-performed action** (no host leg): performer and owner are the same daemon,
so it performs the op and advances the state machine in one place — no `done` round-trip needed for
that type. The `done` flag exists specifically for host-delegated actions.

### Decision 2b — Retraction drain is a fifth per-type seam (`RetractDrainDispatch`)

Discovered during implementation: the `CG_REVOKED` retraction path blocks on a host
`DrainTokenQueue` ACK (`expert_drain[expert]==2`) before releasing swap weights. But the host
only writes that ACK while it is processing a **token batch** for that expert — a token-stream
concern unique to ExpertShare. A coordination type with no token stream would block forever on
an ACK that never comes.

So the pre-release drain is dispatched by `CoordType`: ExpertShare performs the token-drain
handshake; a stream-less type (e.g. `TestEcho`) returns immediately. This is not a workaround —
it is the same principle as the other seams: the generic protocol (clear router map → drain →
`JobDrainer` → P2P `CR_CANCELED` → free swap → clean grant) is preserved; only the type-specific
leaf (what "drain" means) is dispatched.

### Decision 3 — `HostActionQueue` is restructured, not merely renamed

`HostMemcpyInstruction` → `HostActionInstruction` carries a typed `payload` union larger than the
old memcpy-only payload, so the queue slot size and pinned allocation size both change. The struct
must live in a header includable by both `.cu` and host `.cpp` translation units; it uses only
plain types (`uint8_t` enum, `uint32_t`, raw pointers, `uint8_t[]`) — no CUDA-only types leak across
the boundary.

---

## Migration Plan

1. ✓ Rename `HelpRequest` → `CoordRequest`; `HelpRequestStatus` → `CoordStatus`; etc. (mechanical)
2. ✓ Add `CoordType type` field to request/grant/host-instruction, and land the typed
   `payload.expert_share` union (Decision 1): `matrix` + `swap_slot_idx` moved into the
   `expert_share` arm, plus a `kv_xfer` demonstrator arm.
3. ✓ Extract requester condition detection → `ExpertShareCondition` reached via `ConditionDispatch`
   (`switch(ConditionType)`); the `__shared__` cooldown state stays in `CoordRequester` and is
   passed by pointer.
4. ✓ Extract provider claim+initiate → `FulfillPreClaimCheck` (pre-CAS guard) + `FulfillResourceAlloc`
   (post-CAS swap-slot alloc); the CAS claim stays generic in `CoordGrantPoster`.
5. ✓ Host action dispatched by `CoordType` in `ActionMonitor` (host DMA + `done` only); `SwapStateActivator`
   is the GPU-side finalize via `FulfillFinalizeDispatch` (Decision 2). Retraction drain via
   `RetractDrainDispatch` (Decision 2b).
6. ✓ Requester/provider loops fully dispatched — all five seams route by `CoordType`/`ConditionType`.
7. ⏳ `REGISTER_*` macros — deferred to the Post-Phase-6 extension track; dispatch is explicit `switch`.
8. ✓ Re-run all E2E tests (phase4-e2e 4/4, ipc-e2e 9/9) — pass unchanged on Node_H200 (`sm_89`).

---

## Validation: the TestEcho dummy

The state machine is validated by a **test-only** coordination type, `CoordType::TestEcho`,
compiled in only under `#ifdef TAPID_TEST_COORD` (`make coord-e2e`). It rides the identical
generic CAS protocol as ExpertShare but with no real expert, no DMA, and no token stream — its
dispatched leaves are deliberately trivial and predictable:

- **condition:** `CoordTestInject` posts one request when the host sets `rt_cfg.test_coord_inject`
  (bypasses the ExpertShare hotspot detector, so production requester logic is untouched).
- **host action:** no-op (the `done` handshake alone).
- **finalize:** `TestEchoFinalize` — `SE_ACTIVE` + `CR_FULFILLED`/`CG_ACTIVE`, no router-map publish.
- **retraction drain:** immediate (no token stream).

`tests/coord_registry_runner.cu` injects one TestEcho request on dev0 and observes its request
slot transition through the full lifecycle, asserting each milestone is reached **and** that the
transitions are correctly ordered across parties:

```
EMPTY --requester--> PENDING --provider(peer)--> CLAIMED --requester--> GRANTED
      --provider+host--> FULFILLED --requester--> STALED --provider(P2P)--> CANCELED
      --requester--> EMPTY
```

Observed on Node_H200 exactly in this order, claimed by a peer device — proving the protocol is
type-agnostic and every transition stays owned by its party. The daemons are slowed via
`update_config(NanosleepPollDelayNs)` purely so host polling can sample each transient state.
