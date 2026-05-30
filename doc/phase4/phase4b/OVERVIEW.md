# Phase 4B — Device-Initiated Reactive System (CoordSystem)

## Goal

Generalize the existing HelpRequester/HelpProvider daemons from a hardcoded MoE expert-sharing
protocol into a registry-driven coordination framework. Any condition a device detects
autonomously can trigger a typed coordinated response — without blocking other compute flows
and without waiting for the host to observe, decide, and act.

## Status: NOT STARTED

---

## Motivation and Context

Phase 4A (RuntimeConfig) built the **host→device** reactive direction: host writes a tuning
parameter, GPU observes it on the next loop iteration. Phase 4B builds the **device→host/peer**
reactive direction: GPU detects a condition, initiates a coordination response, host executes
only the parts it must (DMA, etc.).

The existing HelpSystem (HelpRequester/HelpProvider/HelpGrantTracker) already implements
this pattern — but hardcoded for one specific use case: MoE expert weight migration triggered
by scoreboard hotspot detection. The protocol machinery (CAS-based claim, state machine, host
DMA relay) is entirely generic. Only the condition detector and the fulfillment action are
MoE-specific.

Phase 4B extracts that generic protocol into a registry, then re-registers the existing MoE
behavior as the first entry (`CoordType::ExpertShare`). No behavioral change to the existing
path — all current E2E tests must continue to pass.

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
    // more: add via REGISTER_FULFILLMENT
};

struct CoordRequest {
    CoordType   type;
    uint32_t    requesting_device;
    uint32_t    provider_device;       // filled by provider after CAS
    uint32_t    grant_slot_idx;
    uint32_t    swap_slot_idx;
    union {
        struct { float* matrix; uint32_t expert_id; } expert_share;  // CoordType::ExpertShare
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
    // more: add via REGISTER_CONDITION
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

Extends (or replaces) `MemcpyMonitor`. Polls `HostActionQueue` (pinned-mapped, GPU writes).
Dispatches by `CoordType`:

```cpp
struct HostActionInstruction {
    CoordType   type;
    uint32_t    src_device;
    uint32_t    dst_device;
    uint32_t    coord_slot_idx;   // back-pointer into CoordRequestQueue slot
    union {
        struct { float* src; float* dst; size_t bytes; } memcpy;  // ExpertShare / KvPageTransfer
        uint8_t raw[40];
    } payload;
    cuda::atomic<uint32_t, cuda::thread_scope_system> done{0};  // host writes 1 after completion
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

After refactor, MoE expert sharing re-registers as:

```cpp
REGISTER_CONDITION(ConditionType::ExpertHotspot, detect_expert_hotspot)
REGISTER_FULFILLMENT(CoordType::ExpertShare, expert_share_initiate, expert_share_retract)
// host side:
REGISTER_HOST_ACTION(CoordType::ExpertShare, execute_expert_memcpy)
```

The detection logic (`detect_expert_hotspot`) = current HelpRequester hotspot check.
The initiation logic (`expert_share_initiate`) = current HelpProvider claim + HostMemcpyInstruction write.
The host execution (`execute_expert_memcpy`) = current MemcpyMonitor cudaMemcpyPeerAsync path.

Zero behavioral change. All existing E2E tests pass unmodified.

---

## Future Use Cases (registered in Phase 5.5+)

```
CoordType::KvPageTransfer   — KV cache eviction: GPU detects pool pressure,
                               requests peer to accept pages, MemcpyPeerAsync transfers blocks,
                               both devices update page tables.

CoordType::TokenReroute     — Router detects expert queue depth imbalance,
                               redirects tokens to underloaded device without host involvement.
```

Each new use case = one `CoordType` enum value + 2–3 handler functions + REGISTER_* macros + rebuild.
No changes to daemon loop structure or state machine — the extension point is the registry, not the loop.

---

## Migration Plan

1. Rename `HelpRequest` → `CoordRequest`; `HelpRequestStatus` → `CoordStatus`; etc. (mechanical)
2. Add `CoordType` field to `CoordRequest` payload.
3. Extract HelpRequester hotspot detection → `detect_expert_hotspot()` function.
4. Extract HelpProvider claim+initiate → `expert_share_initiate()` function.
5. Extract MemcpyMonitor expert path → `execute_expert_memcpy()` function.
6. Replace hardcoded daemon logic with dispatch through ConditionRegistry / FulfillRegistry.
7. Register existing functions via REGISTER_* macros.
8. Re-run all E2E tests (phase4-e2e, ipc-e2e) — must pass unchanged.
