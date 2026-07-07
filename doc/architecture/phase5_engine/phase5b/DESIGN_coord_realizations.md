# Phase 5b — Coordination realizations (dev-authored protocols over the Step-5 substrate)

**Substrate:** [../phase5a/DESIGN_step5_coordop.md](../phase5a/DESIGN_step5_coordop.md) (RequestOP/GrantOP,
`CoordProtocol`, lifecycle + segment policy). **Abstracted boundary + registration shape:**
[../phase5a/IMPLEMENT_step5_coordop.md](../phase5a/IMPLEMENT_step5_coordop.md) (§ Substrate ↔ SDK boundary).

This note is the **concrete** developer-facing side: full leaf mocks for the protocols 5b actually runs,
and the rule for *which* KV movements are even coordination vs data-plane. Step 5 ships only the substrate
+ `ExpertShare`/`TestEcho`; the realizations here are 5b.

> **Reconciled 2026-07-06.** The mocks below use the post-freeze Step-5/6 contract: four coordination
> registration macros (`REGISTER_COORD_TRIGGER`, `REGISTER_REQUEST_OP`, `REGISTER_GRANT_OP`,
> `REGISTER_COORD_PROTOCOL`) plus optional `REGISTER_HOST_SIGNAL`; segment policy is
> `{run_mode, CoordSegmentStop{cr,cg}, max_steps, timeout_ns}`; scheduling priority is the runtime-enabled
> entry's **layer**; protocol-private fields ride typed views over wildcard `user[]` words; host-mediated
> transports execute through registered host signals.

## 0. First: is this movement coordination at all?

KV data moves constantly in PD-disaggregated / multi-turn serving (prefill→decode handoff, decode
increments, turn-boundary offload→DRAM, reload). **Most of it is data-plane, not coordination.** The
discriminator is **negotiated vs scheduled**:

| | Driver | Plane | Mechanism |
|---|---|---|---|
| **Scheduled / route-known** (decode card *assigned*; offload route fixed) | the program / scheduler assigns src→dst | **JobHandling** (data plane) | Pipeline stage + WaitList data dependency |
| **Negotiated / contended** (a peer must *agree* to grant; victim must be *chosen*) | runtime condition, demand-driven | **Coordination** (this note) | RequestOP/GrantOP + `CR_*`/`CG_*` |

- prefill→decode handoff (assigned card), decode increments, turn-boundary offload/reload with a known
  route → **data plane**. The "decode can't start without KV" property is a *WaitList data dependency*
  (throttle #2), not coordination urgency. It needs the **shared transport substrate**
  (`PeerWrite` / `CoordTransportService`) and a **host-staged DataBlock tier** (HBM↔DRAM) — both are
  JobHandling/Pipeline extensions, tracked separately, not Step-5 coordination.
- pressure-driven **eviction / mid-flight rebalance** (which victim? quiesce active compute via
  `FENCE_COMPUTE`/`RESUME`) → **coordination**, realized below as a `OneShot` protocol.

> Rule of thumb: *assigned* decode card = data plane; *steal-at-ready* (whoever is free takes the KV) =
> coordination. Same bytes, plane decided by contention.

### Realization (5b) — the data-plane KV move is a `JobHandlerMode::HOST` SOP

The scheduled KV moves run as a **migration SOP** on the JobHandling wheel — **capability reserved in 5a**
(Step 3 SOP **D3.7**: `JobHandlerMode { WORKER, HOST }`). The 5b realization:
- The migration node sets **`JobHandlerMode::HOST`**, so JobIssuer **issues no compute job and dispatches no
  WorkerOP** — workers never respond to host commands. JobIssuer reads the JobDecoder-stamped `WriteRemote`
  dest, builds a host-transport descriptor `{src, dst, size, gpus, dst_status, src_status}`, and enqueues it
  in the **dedicated JobHandling host-action queue** — a second, **isolated** instance of the coordination
  host-action mechanism (same pinned-ring + per-device host thread; separate FIFO so scheduled moves never
  queue behind negotiated coordination; governed by throttle #5).
- **Completion is decoupled (Model B — no handshake).** The host thread does the DMA, then flips
  **dst → `B_READY`** (the decode device's WaitList fires like any producer→consumer dependency) and
  **src → `B_CLEANED`** (the prefill block reclaims). JobIssuer never waits; there is no coupled
  prefill↔decode handshake — the host is "just another producer." This is the data-plane sibling of
  `CoordTransportService`'s host-staged path (OVERVIEW §4): one host-action substrate, two isolated
  instances, keyed plane-neutral, **not** `CoordType`.
- **5b wiring (data-plane, not a substrate invention):** (1) the second isolated host-action queue instance
  + its per-device thread; (2) JobIssuer's `HOST` branch (post descriptor, no worker dispatch); (3) the
  `HOST`-node scoreboard completing on the host status-flip. The pinned-ring + host-monitor + status-flip
  primitive is existing, proven substrate; this only instances it for and exposes it to JobHandling.
- **Compute-then-ship decomposes** into a `WORKER` compute node (prefill KV → local `B_READY`) → a `HOST`
  migrate node. Host-staged tiers (HBM↔DRAM offload/reload, multi-turn) are the same `HOST` node with a
  host-memory DataBlock destination and a `cudaMemcpyAsync` action.

## 1. ExpertShare — persistent, the current MoE migration as a dev would write it

```cpp
struct ExpertShareEvent {
    uint32_t expert_id;
};

struct ExpertSharePayload {
    uint32_t expert_id;
};

struct ExpertShareDmaPayload {
    CoordXferBlock xfer;
    uint32_t swap_slot_idx;
};

// DETECTION — when does a hotspot warrant help? [dev heuristic; reads live RuntimeConfig threshold]
__device__ bool ExpertHotspot_cond(const RequesterCooldownState& st, CoordTriggerEvent& ev) {
    uint32_t hot = FindHottestExpert(st.scoreboard_pressure, st.cfg.hotspot_sb_threshold);
    if (hot == NO_EXPERT || st.cooldown_active) return false;
    CoordUserView<ExpertShareEvent>(ev).expert_id = hot;
    return true;
}

// REQUESTER leaves
__device__ void ExpertShare_build(CoordRequest& out, const CoordTriggerEvent& ev) {
    CoordUserView<ExpertSharePayload>(out).expert_id =
        CoordUserView<ExpertShareEvent>(ev).expert_id;
}
__device__ bool ExpertShare_should_retract(const CoordRequest& r) {
    return !StillHot(CoordUserView<ExpertSharePayload>(r).expert_id);
}

// PROVIDER leaves
__device__ bool ExpertShare_can_take(const CoordRequest& r) {
    uint32_t expert = CoordUserView<ExpertSharePayload>(r).expert_id;
    return HaveFreeSwapSlot() && !Serving(expert);
}
__device__ uint32_t ExpertShare_claim(CoordRequest& r) {
    return AllocSwapSlot();       // cached in CoordGrant by substrate
}
__device__ void ExpertShare_xport(const CoordGrant& g, TransportIntent& o) {
    auto req = CoordUserView<ExpertSharePayload>(g);
    auto dma = HostSignalView<ExpertShareDmaPayload>(o.host_signal);
    dma.xfer.src = ExpertWeightPtr(req.expert_id);
    dma.xfer.dst = SwapSlotPtr(g.swap_slot);
    dma.xfer.bytes = EXPERT_BYTES;
    dma.swap_slot_idx = g.swap_slot;
    o.kind = TransportKind::HostSignal;
    o.signal_id = SignalId::ExpertShareDma;
}
__device__ void ExpertShare_finalize(CoordGrant& g, CoordRequest& r, uint32_t slot) {
    uint32_t expert = CoordUserView<ExpertSharePayload>(r).expert_id;
    PublishRouterMap(expert, ThisDevice(), slot);          // requests now route here
}
__device__ bool ExpertShare_drain(CoordGrant& g) {
    uint32_t expert = CoordUserView<ExpertSharePayload>(g).expert_id;
    RevokeRouterMap(expert, ThisDevice());
    return DrainInFlight(expert);   // true -> runtime cleans slot
}

REGISTER_HOST_SIGNAL(SignalId::ExpertShareDma,
                     ExpertShareDmaHandler,
                     HostSignalCompletion::StreamOrdered);

REGISTER_COORD_TRIGGER(ConditionType::ExpertHotspot,
                       CoordType::ExpertShare,
                       ExpertHotspot_cond);
REGISTER_REQUEST_OP(CoordType::ExpertShare,
                    ExpertShare_build,
                    ExpertShare_should_retract,
                    nullptr);
REGISTER_GRANT_OP(CoordType::ExpertShare,
                  ExpertShare_can_take,
                  ExpertShare_claim,
                  ExpertShare_xport,
                  ExpertShare_finalize,
                  ExpertShare_drain);
REGISTER_COORD_PROTOCOL(CoordType::ExpertShare, CoordProtocol{
    .lifecycle = CoordLifecycle::Persistent,
    .establish = {
        CoordRunMode::BurstToMilestone,
        CoordSegmentStop{.cr_target = CR_FULFILLED, .cg_target = CG_ACTIVE},
        /*max_steps*/8,
        /*timeout_ns*/200000,
    },
    .steady_or_retract = {
        CoordRunMode::OneReadyStep,
        CoordSegmentStop{.cr_target = COORD_STOP_NONE, .cg_target = COORD_STOP_NONE},
        /*max_steps*/1,
        /*timeout_ns*/0,
    },
});
```

The host/runtime arms it separately, for example:

```cpp
rt.enable_coord(EnabledCoordEntry{
    .condition = ConditionType::ExpertHotspot,
    .raises = CoordType::ExpertShare,
    .urgency_layer = CoordUrgencyLayer::EfficiencyCritical,
    .param_slot = hot_expert_params,
});
```

Eight leaves + protocol metadata + optional host-signal handler — the whole MoE migration protocol as a
developer sees it. No daemon, no `CR_*`/`CG_*`, no scheduler.

## 2. KVMigrate (eviction/rebalance) — one-shot, fast/slow = two `CoordType`s over one leaf set

Same `KV_*` leaves; "urgent vs bulk" is still two `CoordType`s over one leaf set, but priority is not stored
inside the protocol. The host/runtime enables each type in the appropriate layer and the protocols differ
only in segment budgets:

```cpp
struct KVMigrateEvent {
    uint64_t page_ids[8];
    uint32_t n_pages;
    uint32_t fence_scope;
};

struct KVMigratePayload {
    uint64_t page_ids[8];
    uint32_t n_pages;
    uint32_t fence_scope;
};

// shared KV leaves (one realization)
__device__ void KV_build(CoordRequest& out, const CoordTriggerEvent& ev) {
    CoordUserView<KVMigratePayload>(out) = CoordUserView<KVMigrateEvent>(ev); // pages + fence scope
}
__device__ bool KV_can_take(const CoordRequest& r) {
    return HaveKVDest(CoordUserView<KVMigratePayload>(r));
}
__device__ uint32_t KV_claim(CoordRequest& r) {
    return AllocKVDest(CoordUserView<KVMigratePayload>(r));
}
__device__ void KV_xport(const CoordGrant& g, TransportIntent& o) {
    BuildKVTransport(CoordUserView<KVMigratePayload>(g), g, o); // P2P, RDMA, or host signal
}
__device__ void KV_finalize(CoordGrant& g, CoordRequest& r, uint32_t dst) {
    PublishKVLocation(CoordUserView<KVMigratePayload>(r), dst); // location/ready flip
}
// OneShot: no should_retract / retract_drain

// (a) on the critical path — a fenced decode step waits on this exact move → FAST LANE
REGISTER_COORD_TRIGGER(ConditionType::KVFenceStall,
                       CoordType::KVMigrateOnCriticalPath,
                       KVFenceStall_cond);
REGISTER_REQUEST_OP(CoordType::KVMigrateOnCriticalPath, KV_build, nullptr, nullptr);
REGISTER_GRANT_OP(CoordType::KVMigrateOnCriticalPath,
                  KV_can_take, KV_claim, KV_xport, KV_finalize, nullptr);
REGISTER_COORD_PROTOCOL(CoordType::KVMigrateOnCriticalPath, CoordProtocol{
    .lifecycle = CoordLifecycle::OneShot,
    .establish = {
        CoordRunMode::BurstToMilestone,
        CoordSegmentStop{.cr_target = CR_FULFILLED, .cg_target = CG_ACTIVE},
        /*max_steps*/8,
        /*timeout_ns*/200000,
    },
    .steady_or_retract = {
        CoordRunMode::OneReadyStep,
        CoordSegmentStop{.cr_target = CR_EMPTY, .cg_target = CG_EMPTY},
        1,
        0,
    },
});

// (b) background defrag/rebalance — nothing fenced. SAME leaves, softer establish policy:
REGISTER_COORD_TRIGGER(ConditionType::KVRebalance,
                       CoordType::KVMigrateBulk,
                       KVRebalance_cond);
REGISTER_REQUEST_OP(CoordType::KVMigrateBulk, KV_build, nullptr, nullptr);
REGISTER_GRANT_OP(CoordType::KVMigrateBulk,
                  KV_can_take, KV_claim, KV_xport, KV_finalize, nullptr);
REGISTER_COORD_PROTOCOL(CoordType::KVMigrateBulk, CoordProtocol{
    .lifecycle = CoordLifecycle::OneShot,
    .establish = {
        CoordRunMode::OneReadyStep,
        CoordSegmentStop{.cr_target = CR_FULFILLED, .cg_target = CG_ACTIVE},
        1,
        0,
    },
    .steady_or_retract = {
        CoordRunMode::OneReadyStep,
        CoordSegmentStop{.cr_target = CR_EMPTY, .cg_target = CG_EMPTY},
        1,
        0,
    },
});
```

The host/runtime gives them different lanes when it enables the registered entries:

```cpp
rt.enable_coord({ConditionType::KVFenceStall, CoordType::KVMigrateOnCriticalPath,
                 CoordUrgencyLayer::FaultControl, critical_kv_params});
rt.enable_coord({ConditionType::KVRebalance, CoordType::KVMigrateBulk,
                 CoordUrgencyLayer::Background, bulk_kv_params});
```

The requester decides *which* type to post (critical-path vs bulk) in its trigger/build logic — that
classification is SDK, not substrate. Runtime enablement chooses priority layer. `publish-before-reclaim`
(DESIGN §1) holds for both: `KV_finalize` flips the location/ready bit before the grant self-reclaims.

## 3. What the developer never writes

The four daemon loops (Trigger / Request / Provider / Grant), the `CR_*`/`CG_*` state machines,
layer/segment scheduling, transport execution, slot pools, publish-before-reclaim ordering, host-signal
cell discipline, and the runtime trigger-control plumbing (enable/disable/retune/inject/inspect) are all
substrate. The developer ships leaves + protocol metadata + optional host-signal handlers; at runtime, the
host enables, retunes, injects debug requests, and dumps config through the Step-6 API surface — no core
daemon edit.
