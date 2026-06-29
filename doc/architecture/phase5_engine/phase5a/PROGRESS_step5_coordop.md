# Phase 5a · Step 5 — RequestOP + GrantOP (progress)

**Status: NOT STARTED.** Design: [DESIGN_step5_coordop.md](DESIGN_step5_coordop.md).
Implementation notes: [IMPLEMENT_step5_coordop.md](IMPLEMENT_step5_coordop.md).
**Blocked on:** Step 4 (paired-registry pattern). **Change is abstraction, not restructuring:** two ops
(`RequestOP` + `GrantOP`) behind the **four** coordination daemons phase-2 already runs, now registry-driven —
Trigger (`CoordRequester`), Request (`CoordRequestTracker`), Provider (`CoordProvider`), Grant
(`CoordGrantTracker`); topology + lifecycle `CR_*`/`CG_*` unchanged. Existing types `ExpertShare` + `TestEcho`
re-express through the tables.

## Task checklist

### A. Registry types
- [ ] `config.cuh`: `MAX_COORD_TYPE`, `MAX_CONDITION_TYPE` (mirror `MAX_BLOCK_CLASS`).
- [ ] `buffer_types.cuh`: `CoordLifecycle`, `CoordTriggerEvent`, `RequestOP` (3 fns), `GrantOP` (5 fns), `CoordProtocol`, `CoordTrigger`, `TransportIntent`.
- [ ] `coordinate_daemons.cuh`: declare `g_request_ops[]`/`g_grant_ops[]`/`g_coord_proto[]`/`g_coord_triggers[]` + init entry.

### B. Switch bodies + requester leaves → registered fns
- [ ] `ConditionDispatch`→`CoordTrigger`; `CoordRequesterPoster`→`RequestOP.build_request(CoordTriggerEvent)`; retraction→`should_retract`.
- [ ] `FulfillPreClaimCheck`→`can_take(const CoordRequest&)`, `FulfillResourceAlloc`→`claim`, `FulfillFinalizeDispatch`→`finalize`, `RetractDrainDispatch`→`retract_drain`.
- [ ] `GrantOP.propose_transport` (`DirectWriteIntent | TransportAction`); ExpertShare = existing host-init memcpy.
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

### E. Tests
- [ ] `tests/coord_registry_test.cu` — TestEcho through tables; all `CR_*`/`CG_*` preserved.
- [ ] Four-daemon equivalence against the current lifecycle sequence; request tracking not gated by trigger
  scans; seeking (Provider) not starved while a grant drains (Grant).
- [ ] Synthetic `OneShotEcho`/third `CoordType` via entries only (no daemon edit) → post→grant→finalize→publish-before-reclaim→clean.
- [ ] Regression: `ExpertShare` migration grants/activates/drains/retracts (`ProviderIdleRetractIters`).
- [ ] Runtime-trigger: enable/disable live; `update_config`/`update_coord_params` retune mid-run; debug inject
  `TestEcho`; reject unregistered inject.
- [ ] `Makefile` target `coord-registry-test`.

### F. Verify on node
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
- D5.8 **decided: urgency/segment scheduling** (segment is the scheduling unit; `High`=`BurstToMilestone`, `Low`=budgeted `OneReadyStep`).
- D5.9 **decided: targeted readiness** (ready targets drive normal progress; full scans = bounded audit/repair).
- D5.10 **decided: runtime-controlled triggering** (runtime enable/disable/retune over compiled registries
  via the `HostCommand` channel — control-plane analog of `SetPipeline`; triggering only, not leaves/SM/contracts).
- D5.10a **decided: arm by `ConditionType`** (`CoordTrigger` evaluation unit; keeps trigger policy separate
  from protocol identity).
- D5.10b **decided: enabled-coordination control table** (`MAX_ENABLED_COORDS`; primary API enables
  registered coordinations, one-off inject remains debug/operator only).
- D5.11 **decided: baton readiness ownership** (owner arms one successor bit, consumer disarms self;
  separate retract channel; generation-qualified vs slot reuse; arm-exactly-one + audit-scan backstop).
- D5.12 **decided: urgency layers + partitioned scheduling indexes** (`COORD_URGENCY_LEVELS`, default 3;
  durable request/grant pools stay shared, ready/enabled indexes are per layer).
- D5.1 **decided: nullable optional `req_finalize`**; D5.3 **decided: device-global tables**;
  D5.4 **decided: defer `HostCommandOp` table**; D5.6 **decided: separate `propose_transport` hook**.

## Notes
- Behavior-preserving abstraction: the `switch` leaves move to `RequestOP`/`GrantOP`; the 4 phase-2 daemon
  entry points stay in place and become registry-driven (Trigger, Request, Provider, Grant) — 1:1, no merge.
- The daemon topology is structural (separation of access patterns: originate vs track on each side), **not**
  an ownership change — trigger/post, request lifecycle, provider/seek, and grant lifecycle stay runtime-owned.
- Drop-in macro/SDK mechanism = **Step 6**; full `CoordTransportService` is its own scope — Step 5 ships
  only the GrantOP proposal hook shape. File edits + test commands: see IMPLEMENT.
