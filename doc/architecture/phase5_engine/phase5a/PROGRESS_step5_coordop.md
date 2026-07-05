# Phase 5a · Step 5 — RequestOP + GrantOP (progress)

**Status: NOT STARTED.** Design: [DESIGN_step5_coordop.md](DESIGN_step5_coordop.md).
Implementation notes: [IMPLEMENT_step5_coordop.md](IMPLEMENT_step5_coordop.md).
**Blocked on:** Step 4 (paired-registry pattern). **Change is abstraction, not restructuring:** two ops
(`RequestOP` + `GrantOP`) behind the **four** coordination daemons phase-2 already runs, now registry-driven —
Trigger (`CoordRequester`), Request (`CoordRequestTracker`), Provider (`CoordProvider`), Grant
(`CoordGrantTracker`); topology + lifecycle `CR_*`/`CG_*` unchanged. Existing types `ExpertShare` + `TestEcho`
re-express through the tables.
**Scope amended 2026-07-06** (DESIGN D5.13–D5.15 + D5.6/D5.8/D5.11/D5.12 amendments): adds the host-signal
substrate (registry-izes the host `ActionMonitor` `switch` — the sixth dispatch site), payload discipline
(spine + `CoordXferBlock` + wildcard `user[]` words), milestone→target-state segment stops (no per-segment
urgency field), and introspection name-string plumbing.

## Task checklist

### A. Registry types
- [ ] `config.cuh`: `MAX_COORD_TYPE`, `MAX_CONDITION_TYPE`, `COORD_USER_WORDS`, `MAX_HOST_SIGNAL`,
  `HOST_SIGNAL_PAYLOAD_WORDS` (mirror `MAX_BLOCK_CLASS`).
- [ ] `buffer_types.cuh`: `CoordLifecycle`, `CoordTriggerEvent` (condition/raises + `user[]`), `RequestOP` (3 fns), `GrantOP` (5 fns), `CoordProtocol` (`CoordSegmentPolicy{run_mode, CoordSegmentStop, max_steps, timeout_ns}` — no urgency field, no milestone enum), `CoordTrigger`, `TransportIntent`.
- [ ] Payload discipline (D5.14): `CoordXferBlock` + `user[COORD_USER_WORDS]` on `CoordRequest`/`CoordGrant`; existing per-type fields migrate to typed views.
- [ ] `coordinate_daemons.cuh`: declare `g_request_ops[]`/`g_grant_ops[]`/`g_coord_proto[]`/`g_coord_triggers[]` + init entry; `EmitHostSignal`/`HostSignalDone` device ABI.

### B. Switch bodies + requester leaves → registered fns
- [ ] `ConditionDispatch`→`CoordTrigger`; `CoordRequesterPoster`→`RequestOP.build_request(CoordTriggerEvent)`; retraction→`should_retract`.
- [ ] `FulfillPreClaimCheck`→`can_take(const CoordRequest&)`, `FulfillResourceAlloc`→`claim`, `FulfillFinalizeDispatch`→`finalize`, `RetractDrainDispatch`→`retract_drain`.
- [ ] `GrantOP.propose_transport` (`DirectWriteIntent | TransportAction`); ExpertShare = existing host-init memcpy via registered host signal; `DirectWriteIntent` executes via substrate `FencedPeerStore`; admission = claim-reserved destination, never the data-plane recv-ring ledger (D5.6 amendment).
- [ ] Register `ExpertShare` + `TestEcho` as `Persistent`; test-only synthetic `OneShotEcho`/third type as `OneShot`; explicit missing-entry error.

### C. Make the 4 entry points registry-driven (topology + lifecycle unchanged)
- [ ] **Trigger daemon** (← `CoordRequester`) = enabled-coordination scan + condition evaluation + request post; no `CR_*` lifecycle ownership.
- [ ] **Request daemon** (← `CoordRequestTracker`) = `CR_*` lifecycle: permit grants, observe fulfillment/cancel, initiate retraction, clean requester-owned slots.
- [ ] **Provider daemon** (← `CoordProvider`) = seek/claim peer requests + post `CoordGrant`; no `CG_*` march past creation.
- [ ] **Grant daemon** (← `CoordGrantTracker`) = `CG_*` lifecycle: transport, finalize, drain/reclaim; memcpy→router-map order kept.
- [ ] Convert blocking waits (drain, memcpy) → polled one-step-per-scan (D5.5 precondition); launch the 4 coordination blocks, same count as phase-2.
- [ ] ACTIVE-exit branch reads `g_coord_proto[type].lifecycle`: `Persistent` parks; `OneShot` publish-before-reclaim cleans local `CR_*`/`CG_*` slots by owner.
- [ ] Lifecycle hook validation: `Persistent` supplies retract/drain hooks; `OneShot` leaves them null/ignored on the happy path.
- [ ] Baton readiness (D5.11): owner arms one successor bit (release after state write), consumer disarms self (acquire); `cr_retract`/`cg_revoke` a **separate** channel; per-slot generation guards slot reuse; bounded audit scan recovers dropped batons.

### D. Runtime-controlled triggering (host-live, DESIGN §5 / D5.10)
- [ ] `CoordTriggerControl`: enabled-coordination table (`MAX_ENABLED_COORDS`) + `RuntimeConfig`/per-entry
  params + per-layer enabled indexes (`COORD_URGENCY_LEVELS`).
- [ ] New `HostCommandType` arms `EnableCoord`/`DisableCoord`/`UpdateCoordParams`; optional debug-only inject
  keeps the `test_coord_inject` use case out of the normal API.
- [ ] `HostCommandDecoder` handles enable/disable/update; trigger/posting path scans enabled entries by
  urgency layer and posts ordinary `CoordRequest` records only when conditions fire.
- [ ] Boundary guard: reject unregistered condition/type pairs, bad enabled slots, invalid urgency layer,
  bad param slot, and debug inject of an unregistered type.
- [ ] Introspection plumbing (D5.15): name strings on coordination-plane registrars + host-side accepted
  snapshot of the enabled table (public `dump_config` API = Step 6).

### E. Host-signal substrate (D5.13, DESIGN §5A)
- [ ] `HostSignalCell`/`HostSignalPool` generalize `HostActionInstruction`/`HostActionQueue`
  (0→1→2→0 release/acquire state discipline; generation per cell).
- [ ] Device ABI `EmitHostSignal`→`HostSignalRef` + `HostSignalDone(ref)` (generation-checked); substrate
  assigns cells — dev never declares a flag byte.
- [ ] Host handler table `g_host_signal_handlers[]` ({fn, completion, name}); static registration only.
- [ ] `StartActionMonitor` switch → handler-table lookup; keep batched stream-sync tail (`StreamOrdered`);
  add `Immediate` (done at handler return).
- [ ] Dogfood: ExpertShare DMA = first `StreamOrdered` handler; `TestEcho` = `Immediate` no-op handler.
- [ ] Done-flag = input readiness (D5.11 amendment): emitting daemon polls per segment policy; self re-arm
  on yield-while-pending.
- [ ] Boundary: handlers get cell + stream only (no coordination-record access); unregistered signal id =
  explicit error; coordination-plane instance only (data-plane sibling stays 5b).

### F. Tests
- [ ] `tests/coord_registry_test.cu` — TestEcho through tables; all `CR_*`/`CG_*` preserved.
- [ ] Four-daemon equivalence against the current lifecycle sequence; request tracking not gated by trigger
  scans; seeking (Provider) not starved while a grant drains (Grant).
- [ ] Synthetic `OneShotEcho`/third `CoordType` via entries only (no daemon edit) → post→grant→finalize→publish-before-reclaim→clean.
- [ ] Regression: `ExpertShare` migration grants/activates/drains/retracts (`ProviderIdleRetractIters`).
- [ ] Runtime-trigger: enable/disable live; `update_config`/`update_coord_params` retune mid-run; debug inject
  `TestEcho`; reject unregistered inject.
- [ ] Host-signal: emit→handler→done roundtrip both modes; ExpertShare DMA via registered handler with
  unchanged `CR_*`/`CG_*` sequence; unregistered id errors; stale ref (reclaimed cell) never falsely done.
- [ ] Segment-stop: burst stops at `CoordSegmentStop` target / budget / unready input, and self re-arms on
  the unready-input exit.
- [ ] `Makefile` target `coord-registry-test`.

### G. Verify on node
- [ ] `make coord-registry-test ARCH=sm_89 && ./build/coord_registry_test` → PASS.
- [ ] Record commit + node result.

## Decisions log
- D5.2 **closed by freeze** (separate `CoordTrigger` table — OVERVIEW §1.4).
- D5.5 **decided: keep phase-2's 4 daemons, registry-driven** (Trigger + Request + Provider + Grant; symmetric
  2×2 of {requester,provider}×{originate,track}; non-blocking one-step-per-scan is the precondition). Abstraction inherits the topology; no merge.
- D5.7 **decided: lifecycle classes** (`CoordLifecycle{Persistent, OneShot}`, DESIGN §0) — runtime-read
  per-`CoordType` metadata selecting the ACTIVE-exit contract. 5a production types are `Persistent`;
  a test-only synthetic `OneShot` type exercises the reclaim branch, while real KV migration remains 5b.
  Pool-churn sizing → IMPLEMENT.
- D5.8 **decided: urgency/segment scheduling** (segment is the scheduling unit; `High`=`BurstToMilestone`, `Low`=budgeted `OneReadyStep`). **Amended 2026-07-06:** milestone = target record state (`CoordSegmentStop{cr_target, cg_target}`, no protocol-named enum); per-segment `CoordUrgency` field dropped (layer covers priority, `run_mode` covers burst behavior).
- D5.9 **decided: targeted readiness** (ready targets drive normal progress; full scans = bounded audit/repair).
- D5.10 **decided: runtime-controlled triggering** (runtime enable/disable/retune over compiled registries
  via the `HostCommand` channel — control-plane analog of `SetPipeline`; triggering only, not leaves/SM/contracts).
- D5.10a **decided: arm by `ConditionType`** (`CoordTrigger` evaluation unit; keeps trigger policy separate
  from protocol identity).
- D5.10b **decided: enabled-coordination control table** (`MAX_ENABLED_COORDS`; primary API enables
  registered coordinations, one-off inject remains debug/operator only).
- D5.11 **decided: baton readiness ownership** (owner arms one successor bit, consumer disarms self;
  separate retract channel; generation-qualified vs slot reuse; arm-exactly-one + audit-scan backstop).
  **Amended 2026-07-06:** host-signal `done` = external input readiness, never a baton; emitting daemon
  polls per segment policy; self re-arm on yield-while-pending.
- D5.12 **decided: urgency layers + partitioned scheduling indexes** (`COORD_URGENCY_LEVELS`, default 3;
  durable request/grant pools stay shared, ready/enabled indexes are per layer). **Amended 2026-07-06:**
  layer = queue selection only (per enabled entry); burst behavior = protocol segment policy.
- D5.13 **decided 2026-07-06: host-signal substrate** (DESIGN §5A; substrate owns cells/flags/discipline/
  monitor/dispatch/done-writeback; dev owns emit site + handler body + completion mode
  `Immediate|StreamOrdered`; `REGISTER_HOST_SIGNAL` static ids; ActionMonitor switch dissolves; D5.4
  host→device decoder deferral stands).
- D5.14 **decided 2026-07-06: payload discipline** (DESIGN §5B; spine + `CoordXferBlock` p2p block +
  `user[COORD_USER_WORDS]` wildcard the substrate never interprets; raw-word ABI + SDK typed views;
  shipped views for KV/MoE/fault families).
- D5.15 **decided 2026-07-06: introspection surface** ("Inspect" axis; `dump_config` in Step 6; registrar
  name strings + host snapshots land with Step 5 plumbing).
- D5.1 **decided: nullable optional `req_finalize`**; D5.3 **decided: device-global tables**;
  D5.4 **decided: defer `HostCommandOp` table**; D5.6 **decided: separate `propose_transport` hook**
  (**amended 2026-07-06:** `DirectWriteIntent` executes via `FencedPeerStore`; coordination transport
  admission = claim-reserved destination, per-realization budget — MoE swap slots, KV HBM availability —
  never the data-plane recv-ring/DataBlock ledger; bandwidth contention = throttle #5, not a ledger).

## Notes
- Behavior-preserving abstraction: the `switch` leaves move to `RequestOP`/`GrantOP`; the 4 phase-2 daemon
  entry points stay in place and become registry-driven (Trigger, Request, Provider, Grant) — 1:1, no merge.
- The daemon topology is structural (separation of access patterns: originate vs track on each side), **not**
  an ownership change — trigger/post, request lifecycle, provider/seek, and grant lifecycle stay runtime-owned.
- Drop-in macro/SDK mechanism = **Step 6**; full `CoordTransportService` is its own scope — Step 5 ships
  the GrantOP proposal hook shape **plus the host-signal substrate (D5.13)**, which is the mechanism under
  the service's host-mediated arms. File edits + test commands: see IMPLEMENT.
