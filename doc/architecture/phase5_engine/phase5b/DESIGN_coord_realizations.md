# Phase 5b — Coordination realizations (dev-authored protocols over the Step-5 substrate)

**Substrate:** [../phase5a/DESIGN_step5_coordop.md](../phase5a/DESIGN_step5_coordop.md) (RequestOP/GrantOP,
`CoordProtocol`, lifecycle + urgency). **Abstracted boundary + registration shape:**
[../phase5a/IMPLEMENT_step5_coordop.md](../phase5a/IMPLEMENT_step5_coordop.md) (§ Substrate ↔ SDK boundary).

This note is the **concrete** developer-facing side: full leaf mocks for the protocols 5b actually runs,
and the rule for *which* KV movements are even coordination vs data-plane. Step 5 ships only the substrate
+ `ExpertShare`/`TestEcho`; the realizations here are 5b.

> **Mock-drift warning (2026-07-06).** The registration mocks below predate two rounds of Step-5/6
> freezes and are illustrative only — reconcile against the substrate docs before 5b coding:
> (a) there is **no bundled `REGISTER_COORD_TYPE` macro** — registration is the four separate macros
> (+ optional `REGISTER_HOST_SIGNAL`) per DESIGN_step6 §2.4/D6.2 and DESIGN_step5 §7;
> (b) segment policy is `{run_mode, CoordSegmentStop{cr,cg}, max_steps, timeout_ns}` — the per-segment
> `Low`/`High` urgency literal and the `CoordMilestone` names (`HelpInPlace`, `EffectPublished`, ...) are
> gone (DESIGN_step5 §2/D5.8 amendment): scheduling priority is the enabled entry's **layer**; burst stop
> points are **target `CR_*`/`CG_*` states**. The "urgent vs bulk = two `CoordType`s" pattern (§2) stands —
> the fast/slow split now lands in the enabled entries' layers + the two protocols' segment budgets;
> (c) protocol payload fields (`req.kv`, `g.expert_id`, ...) ride typed views over wildcard `user[]` words
> (DESIGN_step5 §5B/D5.14), not named union arms on `CoordRequest`/`CoordGrant`;
> (d) host-mediated transports (host-staged KV, ExpertShare DMA) execute through registered host signals
> (DESIGN_step5 §5A/D5.13).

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
// DETECTION — when does a hotspot warrant help?  [dev heuristic; reads live RuntimeConfig threshold]
__device__ bool ExpertHotspot_cond(const RequesterCooldownState& st, CoordTriggerEvent& ev) {
    uint32_t hot = FindHottestExpert(st.scoreboard_pressure, st.cfg.hotspot_sb_threshold);
    if (hot == NO_EXPERT || st.cooldown_active) return false;
    ev.expert_share.expert_id = hot;          // typed arm, not a bare scalar
    return true;
}

// REQUESTER leaves
__device__ void ExpertShare_build(CoordRequest& out, const CoordTriggerEvent& ev) {
    out.expert_id = ev.expert_share.expert_id;
}
__device__ bool ExpertShare_should_retract(const CoordRequest& r) { return !StillHot(r.expert_id); }

// PROVIDER leaves
__device__ bool     ExpertShare_can_take(const CoordRequest& r){ return HaveFreeSwapSlot() && !Serving(r.expert_id); }
__device__ uint32_t ExpertShare_claim   (CoordRequest& r)      { return AllocSwapSlot(); }       // → cached in CoordGrant
__device__ void     ExpertShare_xport(const CoordGrant& g, TransportIntent& o){
    o.kind=DirectWrite; o.src=ExpertWeightPtr(g.expert_id); o.dst=SwapSlotPtr(g.swap_slot); o.bytes=EXPERT_BYTES;
}
__device__ void     ExpertShare_finalize(CoordGrant& g, CoordRequest& r, uint32_t slot){
    PublishRouterMap(g.expert_id, ThisDevice(), slot);          // requests now route here
}
__device__ bool     ExpertShare_drain(CoordGrant& g){
    RevokeRouterMap(g.expert_id, ThisDevice()); return DrainInFlight(g.expert_id);   // true → runtime cleans slot
}

REGISTER_COORD_TYPE(ExpertShare, {
  .trigger  = { ExpertHotspot_cond, CoordType::ExpertShare },
  .request  = { ExpertShare_build, ExpertShare_should_retract, /*req_finalize*/ nullptr },
  .grant    = { ExpertShare_can_take, ExpertShare_claim, ExpertShare_finalize, ExpertShare_drain, ExpertShare_xport },
  .protocol = {
     .lifecycle         = CoordLifecycle::Persistent,
     .establish         = { Low, OneReadyStep, HelpInPlace, /*max_steps*/0, /*timeout*/0 },   // background help
     .steady_or_retract = { Low, OneReadyStep, None,        0, 0 },
  },
});
```

Eight leaves + one descriptor — the whole MoE migration protocol as a developer sees it. No daemon, no
`CR_*`/`CG_*`, no scheduler.

## 2. KVMigrate (eviction/rebalance) — one-shot, urgency = two `CoordType`s over one leaf set

Same `KV_*` leaves; **urgency is a marker on the type**, so "urgent vs bulk" is two registrations, not a
per-request field (keeps the substrate static-per-type — DESIGN §2):

```cpp
// shared KV leaves (one realization)
__device__ void     KV_build(CoordRequest& out, const CoordTriggerEvent& ev){ out.kv = ev.kv_migrate; }   // pages + fence scope
__device__ bool     KV_can_take(const CoordRequest& r){ return HaveKVDest(r.kv); }
__device__ uint32_t KV_claim   (CoordRequest& r)      { return AllocKVDest(r.kv); }
__device__ void     KV_xport(const CoordGrant& g, TransportIntent& o){ BuildKVTransport(g, o); }           // P2P or host-staged
__device__ void     KV_finalize(CoordGrant& g, CoordRequest& r, uint32_t dst){ PublishKVLocation(g.kv, dst); } // location/ready flip
// OneShot: no should_retract / retract_drain

// (a) on the critical path — a fenced decode step waits on this exact move → FAST LANE
REGISTER_COORD_TYPE(KVMigrateOnCriticalPath, {
  .trigger  = { KVFenceStall_cond, CoordType::KVMigrateOnCriticalPath },
  .request  = { KV_build, /*should_retract*/ nullptr, nullptr },
  .grant    = { KV_can_take, KV_claim, KV_finalize, /*retract_drain*/ nullptr, KV_xport },
  .protocol = {
     .lifecycle = CoordLifecycle::OneShot,
     .establish = { High, BurstToMilestone, EffectPublished, /*max_steps*/8, /*timeout_ns*/200000 },  // ~200µs
     .steady_or_retract = { Low, OneReadyStep, ReclaimDone, 0, 0 },
  },
});

// (b) background defrag/rebalance — nothing fenced → REGULAR LANE.  SAME leaves, only establish differs:
REGISTER_COORD_TYPE(KVMigrateBulk, {
  .trigger  = { KVRebalance_cond, CoordType::KVMigrateBulk },
  .request  = { KV_build, nullptr, nullptr },
  .grant    = { KV_can_take, KV_claim, KV_finalize, nullptr, KV_xport },
  .protocol = {
     .lifecycle = CoordLifecycle::OneShot,
     .establish = { Low, OneReadyStep, EffectPublished, 0, 0 },
     .steady_or_retract = { Low, OneReadyStep, ReclaimDone, 0, 0 },
  },
});
```

The requester decides *which* type to post (critical-path vs bulk) in its trigger/build logic — that
classification is SDK, not substrate. `publish-before-reclaim` (DESIGN §1) holds for both: `KV_finalize`
flips the location/ready bit before the grant self-reclaims.

## 3. What the developer never writes

The four daemon loops (Trigger / Request / Provider / Grant), the `CR_*`/`CG_*` state machines, lane/segment scheduling, transport execution,
slot pools, publish-before-reclaim ordering, and the runtime trigger-control plumbing (arm/retune/inject)
are all substrate. The developer ships leaves + descriptors and, at runtime, the host arms/retunes/injects
through the host-command channel (DESIGN §5) — no recompile.
