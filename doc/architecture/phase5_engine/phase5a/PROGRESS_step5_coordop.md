# Phase 5a · Step 5 — RequestOP + GrantOP (progress)

**Status (2026-07-07): 15/15 CASE GATES L20X-4 VERIFIED (`--all` ALL PASS); STEP 5 SUBSTRATE COMPLETE.**
Gate cases: `testecho-persistent-lifecycle`, `oneshot-echo-reclaim`, `same-type-contention`,
`host-signal-and-aba`, `host-signal-order-reclaim`, `lifecycle-hook-validation`, `layer-arbitration`,
`segment-stop-and-unready-rearm`, `expertshare-full-house`, `direct-write-transport`,
`granter-urgency-serving`, `mixed-runtime-control`, `baton-authoritative`,
`request-baton-authoritative`, `direct-write-large-copy`.
Adjacent regression green: `workerop_test` 4/0, `wheel_e2e_test 0 1 2` 22/0/0.
Correctness fixes: **P1 host-signal publish race** (ActionMonitor gates dispatch on
`HostSignalCell.state == 1`); **issue #48 ExpertShare retract drain-ack starvation** (`DrainTokenQueue` acks
pending `expert_drain[]` on a timed wait even when idle).
**Beyond the eight-case gate — now landed too:** (a) **full macro dogfood** — ExpertShare + test protocols
register can_take/claim/propose_transport/finalize/retract_drain + descriptor through the `REGISTER_*`
macros; the `grant.type ==` fallbacks are gone (the macros were fixed to fetch a whole `__device__`
descriptor struct, not just the primary fn); (b) **`GrantOP.propose_transport` + `DirectWriteIntent`** wired
into the Grant daemon (device `FencedPeerStore` peer store + system fence vs host-signal DMA); (c)
**per-layer serving** — the provider seeker claims the lowest-`urgency_layer` pending request first.
**Landed 2026-07-07 (nonblocking-daemon hardening):** the real Grant-daemon blocking waits
(`TriggerHostAction` host-signal poll, `ExpertShareRetractDrainLeaf` drain poll, `JobDrainer`) are now
segment-policy one-step-per-scan (`CoordGrantTracker` per-slot `TXN_*` sub-phase driven by
`g_coord_proto[type].establish/steady_or_retract`). 10/10 gates + adjacent regression re-verified L20X-4.
**Registration-time lifecycle-hook validation also landed 2026-07-07** (`InitRegistries` rejects a
`Persistent` type with no `GrantOP.retract_drain`; gated by `lifecycle-hook-validation`).
**D5.11 baton readiness is now authoritative on both Grant and Request sides (2026-07-07):**
`CoordReadyQueues` is allocated + P2P-wired; request/grant refs are generation-qualified; forward/revoke
grant channels stay separate; `CoordGrantTracker` and `CoordRequestTracker` run baton fast lanes plus
bounded round-robin audit slices (`coord_grant_audit_budget`, `coord_request_audit_budget`; 0 = full audit,
`UINT32_MAX` = audit OFF). Verified with `baton-authoritative` and `request-baton-authoritative`, both with
audit OFF.
**256 MiB device-direct copy also landed 2026-07-07:** ExpertShare can test-force DirectWriteIntent and the
Grant daemon copies `MATRIX_BYTES` by block-parallel device P2P copy, validates all copied words, and
publishes via the normal finalize path (`direct-write-large-copy`).
**Deferred to Step 6:** `dump_config` introspection API.
Design: [DESIGN_step5_coordop.md](DESIGN_step5_coordop.md).
Implementation notes: [IMPLEMENT_step5_coordop.md](IMPLEMENT_step5_coordop.md).
**No longer blocked on Step 4.** **Change is abstraction, not restructuring:** two ops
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
- [x] `config.cuh`: `MAX_COORD_TYPE`, `MAX_CONDITION_TYPE`, `COORD_USER_WORDS`, `MAX_HOST_SIGNAL`,
  `HOST_SIGNAL_PAYLOAD_WORDS` (mirror `MAX_BLOCK_CLASS`).
- [x] `buffer_types.cuh`: `CoordLifecycle`, `CoordTriggerEvent` (condition/raises + `user[]`), `RequestOP` (3 fns), `GrantOP` (5 fns), `CoordProtocol` (`CoordSegmentPolicy{run_mode, CoordSegmentStop, max_steps, timeout_ns}` — no urgency field, no milestone enum), `CoordTrigger`.
- [x] Payload discipline (D5.14): `CoordXferBlock` + `user[COORD_USER_WORDS]` on `CoordRequest`/`CoordGrant`; legacy per-type fields still coexist for the current ExpertShare/TestEcho path.
- [x] `coordinate_daemons.cuh`: declare `g_request_ops[]`/`g_grant_ops[]`/`g_coord_proto[]`/`g_coord_triggers[]`; `EmitHostSignal`/`HostSignalDone` device ABI.

### B. Switch bodies + requester leaves → registered fns
- [x] `ConditionDispatch` no longer uses a per-condition `switch`; `ExpertHotspot` remains the all-thread leaf and non-hotspot conditions route through `g_coord_triggers` when present.
- [x] `FulfillPreClaimCheck`, `FulfillResourceAlloc`, `FulfillFinalizeDispatch`, and `RetractDrainDispatch` no longer use `CoordType` switches; registered hooks are consulted first, with ExpertShare/TestEcho fallback preserved.
- [x] `GrantOP.propose_transport` (`DirectWriteIntent | TransportAction`) — **done 2026-07-06 (`d8ce10e`);
  256 MiB device-direct ExpertShare copy landed 2026-07-07.**
  The Grant daemon consults `propose_transport` at CG_GRANTED; ExpertShare proposes host-init memcpy via the
  registered host signal; `DirectWriteIntent` executes via substrate `FencedPeerStore` (device peer store +
  system fence); admission = claim-reserved destination, never the data-plane recv-ring ledger (D5.6
  amendment). Gated by `direct-write-transport`; full-size ExpertShare direct copy is gated by
  `direct-write-large-copy` (`MATRIX_BYTES` = 268,435,456 bytes copied, zero mismatches).
- [x] **Full macro dogfood done 2026-07-06 (`73d063d`/`9cbb882`).** ExpertShare + `TestEcho`/`OneShotEcho`/
  `LayerEcho`/`LayerOneShotEcho` register can_take/claim/propose_transport/finalize/retract_drain + the
  `CoordProtocol` descriptor through `REGISTER_REQUEST_OP`/`GRANT_OP`/`COORD_PROTOCOL`; `upload_builtin_coord`
  and the `grant.type ==` fallbacks are gone. (Fixed the macro to fetch a whole `__device__` descriptor
  struct — the old macro only fetched the primary fn.)

### C. Make the 4 entry points registry-driven (topology + lifecycle unchanged)
- [x] **Trigger daemon** (← `CoordRequester`) = enabled-coordination scan (`CoordEnabledTableScan`) + condition evaluation + request post; no `CR_*` lifecycle ownership.
- [x] **Request daemon** (← `CoordRequestTracker`) = `CR_*` lifecycle: permit grants, observe fulfillment/cancel, initiate retraction, clean requester-owned slots.
- [x] **Provider daemon** (← `CoordProvider`) = seek/claim peer requests (per-layer, lowest `urgency_layer` first) + post `CoordGrant`; no `CG_*` march past creation.
- [x] **Grant daemon** (← `CoordGrantTracker`) = `CG_*` lifecycle: transport (registered `propose_transport`), finalize, drain/reclaim; memcpy→router-map order kept. Launches the 4 coordination blocks, same count as phase-2.
- [x] ACTIVE-exit branch reads `g_coord_proto[type].lifecycle`: `Persistent` parks; `OneShot` publish-before-reclaim cleans local `CR_*`/`CG_*` slots by owner (generic substrate reclaim after the registered finalize; verified by `oneshot-echo-reclaim`).

**Nonblocking-daemon hardening (5b):**
- [x] *(5b, landed 2026-07-07)* Convert the Grant-daemon blocking waits → polled one-step-per-scan
  (D5.5/D5.8/D5.11). The three blocking `while` loops in `CoordGrantTracker` are gone: transport
  (`EmitTransportSignal` + a per-slot `TXN_HOSTWAIT` phase polling `HostSignalDone` one `establish`
  burst per scan), retract drain (`ExpertShareRetractDrainLeaf` is now a resumable arm-then-ack
  one-step under `steady_or_retract`), and job drain (`JobDrainStep`, one poll per scan). Each grant
  slot carries a resumable sub-phase (`TXN_IDLE/HOSTWAIT/DRAINWAIT/JOBWAIT`, shared array beside
  `s_idle_iters`); an in-flight DMA on one slot no longer stalls the tracker's service of the others.
  Because grant slots now complete out of HMQ ring order, cell reclaim goes through `ReclaimHostSignal`
  (mark cell device-consumed `state=3`, then advance `head` only over the contiguous consumed run) — a
  bare per-completion `head++` would jump `head` past an older still-pending cell, under-count the emit
  capacity guard, and let a later emit wrap/reuse the pending slot (generation bump → owner hang). The
  `head+count==tail` invariant the host ActionMonitor reads as `committed` is preserved; the test probe
  uses the same discipline. Regression-gated by the new `host-signal-order-reclaim` case (below): it emits
  two cells, reclaims the younger first, and asserts head does NOT advance until the older cell is also
  consumed (the pre-fix bare `head++` would have advanced it and failed the assertion).
  Segment budget comes from `g_coord_proto[type].establish/steady_or_retract` via `SegmentEstablish`/
  `SegmentSteadyOrRetract`/`SegmentPollBudget` (fallback: burst establish / one-step retract for
  types with no registered protocol). **L20X-4 verified 2026-07-07:** `coord_registry_test 0 1 2 --all`
  10/10 ALL PASS (incl. `expertshare-full-house` real StreamOrdered DMA + retract/drain teardown);
  adjacent `workerop_test` 4/0, `wheel_e2e_test 0 1 2` 22/0/0; source + ABI gates green. Issue #48
  drain-ack (DrainTokenQueue acks pending `expert_drain[]` when idle) still holds — the resumable leaf
  arms once (`0->1`) and polls the ack (`==2`) idempotently across scans.
- [x] *(landed 2026-07-07)* Registration-time lifecycle-hook validation. `InitRegistries` now runs a
  cross-plane pass rejecting a `Persistent` type that registers no `GrantOP.retract_drain` hook (via the pure
  `CoordLifecycleHookOk` predicate in `buffer_types.cuh`); a `Persistent`-without-hook registration fails
  `InitRegistries` and the daemon never launches. `OneShot` types may omit it. Gated by the
  `lifecycle-hook-validation` case (exercises the predicate: Persistent+hook accepted, Persistent-without-hook
  and Persistent-without-GrantOP rejected, OneShot omit accepted); the live registrations still pass at boot.
- [x] *(landed 2026-07-07)* Baton readiness (D5.11). **Landed:**
  `CoordReadyQueues` is now allocated + P2P-wired (`d_config.local_ready` / `peer_ready[]`, zero-init; was
  unwired). It is the bitmap form of §3 — per-slot generation-qualified `grant_ready`/`grant_revoke` refs +
  armed flags, with **forward and retract on SEPARATE channels** (§3 commitment 1) and **generation
  qualification** against slot reuse (commitment 2). Producers arm at every grant-transition site:
  `CoordGrantPoster` (local create → forward), `CoordGrantPermitter` (cross-device requester confirm →
  forward into the *provider's* ready queue over P2P), requester revoke and provider self-revoke (→ the
  revoke channel). The Grant daemon drains its ready set each pass (`ConsumeGrantBatons`, clear-before-read,
  generation-validated). **L20X-4 verified 2026-07-07** via `expertshare-full-house` baton counters
  (`ready_consumed=3` forward = create + permit, `revoke_consumed=2`), proving producers hand off readiness
  incl. cross-device. **Grant side now AUTHORITATIVE (2026-07-07):** `CoordGrantTracker` no longer scans the
  whole pool each pass — the per-slot body is factored into `ProcessGrantSlot` and driven by (a) the baton
  fast lane (`ConsumeGrantBatons` → the armed set) with **self-re-arm** of any in-progress slot (arm-exactly-
  one-successor = self, §3 amendment), then (b) a **bounded round-robin audit slice** of
  `coord_grant_audit_budget` slots/pass (0 = full pool = safe default; `UINT32_MAX` = audit OFF) as the
  dropped-baton backstop. Proven by the `baton-authoritative` case: with the audit scan **fully OFF**, the
  full ExpertShare migration + teardown still completes to `CR_EMPTY` (ready_consumed=20, revoke_consumed=1) —
  targeted readiness alone drives normal progress. **Request side now AUTHORITATIVE too (2026-07-07):**
  provider-owned `CR_CLAIMED`/`CR_FULFILLED`/`CR_CANCELED` transitions arm the requester's `request_ready`
  channel; `CoordRequestTracker` consumes that fast lane, self-re-arms active `CR_FULFILLED` monitoring, and
  uses `coord_request_audit_budget` as the bounded dropped-baton backstop. Proven by
  `request-baton-authoritative`: with Request audit **fully OFF**, the real ExpertShare lifecycle still
  completes and consumes request batons (`request_baton_consumed_delta > 0`). Serving-side layer *selection*
  was already done.

### D. Runtime-controlled triggering (host-live, DESIGN §5 / D5.10)
- [x] `CoordTriggerControl`: enabled-coordination table (`MAX_ENABLED_COORDS`) + `RuntimeConfig`/per-entry
  params + per-layer enabled indexes (`COORD_URGENCY_LEVELS`). **2026-07-06:** the Trigger daemon now
  actually *scans* `enabled_by_layer` in layer order (`CoordEnabledTableScan`) under the
  `coord_daemon_pass_max_steps` budget — closing the gap where the table was populated but never read.
- [x] New `HostCommandType` arms `EnableCoord`/`DisableCoord`/`UpdateCoordParams`; optional debug-only inject
  keeps the `test_coord_inject` use case out of the normal API.
- [x] `HostCommandDecoder` handles enable/disable/update; trigger/posting path scans enabled entries by
  urgency layer and posts ordinary `CoordRequest` records only when conditions fire.
- [x] Boundary guard: `ApplyEnableCoord` rejects unregistered condition/type pairs (checks
  `g_coord_trigger_available`/`g_request_op_available`/`g_grant_op_available`/`g_coord_proto_available`),
  out-of-range enabled slots, and invalid urgency layer (verified by `mixed-runtime-control`'s
  "rejects unregistered CoordType"); debug inject clamps an out-of-range `CoordType` to `TestEcho`.
- [ ] *(Step 6)* Introspection plumbing (D5.15): name strings on coordination-plane registrars carry the
  `#tag` today; the host-side accepted enabled-table snapshot + public `dump_config` API is Step 6.

### E. Host-signal substrate (D5.13, DESIGN §5A)
- [x] `HostSignalCell`/`HostSignalPool` generalize `HostActionInstruction`/`HostActionQueue`
  (0→1→2→0 release/acquire state discipline; generation per cell).
- [x] Device ABI `EmitHostSignal`→`HostSignalRef` + `HostSignalDone(ref)` (generation-checked); substrate
  assigns cells — dev never declares a flag byte.
- [x] Host handler table `g_host_signal_handlers[]` ({fn, completion, name}); static registration only.
- [x] `StartActionMonitor` switch → handler-table lookup; keep batched stream-sync tail (`StreamOrdered`);
  add `Immediate` (done at handler return).
- [x] Dogfood: ExpertShare DMA = first `StreamOrdered` handler; `TestEcho` = `Immediate` no-op handler.
- [x] Done-flag = input readiness (D5.11 amendment) — **substrate + probe done**: `HostSignalDone` is an
  acquire-poll with a generation check, and the `RunSegmentBurst` unready-input exit records a self re-arm
  (verified by `host-signal-and-aba` rearm accounting + `segment-stop-and-unready-rearm`). *(5b)* wiring the
  *real* emitting daemon (`TriggerHostAction`) onto segment-policy polling + self-rearm rides the same
  blocking-wait conversion deferred in §C.
- [x] Boundary: handlers get cell + stream only (no coordination-record access); unregistered signal id =
  explicit error (`g_host_signal_available` device mirror + `EmitHostSignal` reject, verified by
  `host-signal-and-aba`); coordination-plane instance only (data-plane sibling stays 5b).

### F. Tests
- [x] `tests/coord_registry_test.cu` exists and `Makefile` builds `coord-registry-test`; named full-house cases are declared but not all implemented.
- [x] `testecho-persistent-lifecycle`: `TestEcho` through the Step-5 target; ordered `CR_*` lifecycle milestones
  preserved; peer provider claim observed; final requester cleanup to `CR_EMPTY`.
- [x] `oneshot-echo-reclaim`: synthetic `OneShotEcho` registered by SDK entries only; finalize publishes a
  deterministic marker before provider/requester reclaim to `CG_EMPTY`/`CR_EMPTY`; no retract hooks on happy path.
  **L20X-4 verified 2026-07-06.** Generic OneShot reclaim reads `g_coord_proto[type].lifecycle` (type not
  hardcoded); marker `{cookie, provider_dev+1, expert}` published with a trailing release before the reclaim
  stores. Injection carries a `CoordType` + payload cookie (`test_coord_inject_type`/`test_coord_cookie`);
  cookie rides `CoordRequest.user[0]` and is echoed by finalize. Observed `CR_CLAIMED→GRANTED→CANCELED→EMPTY`
  (no `CR_STALED`), grant reclaimed to `CG_EMPTY`.
- [x] `expertshare-full-house`: N devices / N experts, skewed traffic crosses `hotspot_sb_threshold`,
  `ExpertShare` request posts, one provider wins, DMA runs through registered `StreamOrdered` host signal,
  router map sends later traffic to helper, then idle retract/drain/cleanup succeeds. **L20X-4 verified
  2026-07-06 (stable ×3 + in `--all` ×2).** Real path: a background feeder sustains skewed traffic to home
  expert 0 (threshold=1 on the serialized/admission-gated feeder); dev0 posts a real `ExpertShare` request;
  a peer wins the CAS claim; weights migrate via the real `cudaMemcpyPeerAsync` `StreamOrdered` handler
  (`CR_FULFILLED` + peer `CG_ACTIVE` + router-map update); stopping traffic drives revoke → drain →
  `CR_CANCELED` → `CR_EMPTY`. **Surfaced + fixed a real Phase-4B bug (issue #48):** `DrainTokenQueue` only
  acked the retract drain while processing a token, so with the provider queue idle the retract wedged at
  `CR_STALED`; it now wakes on a timed wait and acks any pending `expert_drain[]` regardless of queue state.
  (Retract transients `CR_STALED`/`CR_CANCELED` flash by fast; the assertion is `saw_fulfilled && CR_EMPTY`,
  which can only be reached via the full revoke→drain→cancel→cleanup path.)
- [x] `layer-arbitration`: at least three enabled entries across `FaultControl`, `EfficiencyCritical`, and
  `Background`; higher layers win selection, bursting reaches target within budget, background still
  eventually advances. **L20X-4 verified 2026-07-06.** The Trigger daemon (`CoordEnabledTableScan`, thread-0
  in `CoordRequester`) now scans `g_coord_trigger_control.enabled_by_layer` in layer order under the
  `coord_daemon_pass_max_steps` per-pass budget — `ExpertHotspot` stays the dedicated all-thread leaf, every
  other enabled entry routes through the table. With budget=1 the observed post order is exactly
  `{0 0 1 1 2 2}` (strict priority; all layers drain). Test-layer work is host-seeded
  (`RuntimeConfig.test_layer_pending[]`) and the per-post layer is recorded in `test_layer_post_order[]`.
  **Note:** this wires the *trigger-side* layer selection + budget. Serving-side layer selection also landed
  (see `granter-urgency-serving`); a per-slot ready-index/baton (`CoordReadyQueues`) over the durable pools
  is the remaining 5b optimization (pools still scanned linearly, not index-partitioned).
- [x] `same-type-contention`: multiple same-type requests do not double-claim, corrupt grant back-pointers,
  or allocate conflicting provider resources. **L20X-4 verified 2026-07-06.** Two same-expert `TestEcho`
  requests posted from dev0+dev1; each observed exactly one peer winner (never self), the two claims are
  distinct (different providers, or same provider with distinct grant slots — the same-expert `can_take`
  guard forces the former), both winners confirmed to `CR_GRANTED`. Test tracks the exact new slot via the
  pre-inject queue tail (stale slots keep their `type` field) and only reads provider/grant fields at
  `CR_CLAIMED`+ (a fresh slot is zero-inited).
- [x] `mixed-runtime-control`: host API/decoder smoke covers enable, disable, retune (`RuntimeConfig`
  threshold write), and unregistered `CoordType` rejection. Full skewed-traffic "posting starts/stops"
  assertion remains open.
- [x] `lifecycle-hook-validation`: host-only case exercising the pure `CoordLifecycleHookOk` predicate that
  `InitRegistries` enforces — Persistent+hook accepted; Persistent-without-hook and Persistent-without-GrantOP
  rejected; OneShot may omit. **L20X-4 verified 2026-07-07.** The live daemon booting proves the real
  ExpertShare/TestEcho/LayerEcho (Persistent) registrations pass the rule.
- [x] `host-signal-order-reclaim`: regression for the nonblocking Grant daemon's out-of-ring-order HMQ
  reclaim. A device probe emits two host-signal cells on one local HMQ, waits both done, reclaims the
  YOUNGER first, and asserts `ReclaimHostSignal` advances `head` only over the contiguous consumed run —
  younger reclaim leaves `head` put and keeps the older cell's capacity slot (`count==2`), only the older
  reclaim advances `head` by 2 to empty; a third emit then drains cleanly. **L20X-4 verified 2026-07-07**
  (`adv_young=0 cnt_young=2 adv_old=2 cnt_old=0 reuse_ok=1`). The pre-fix bare per-completion `head++`
  would give `adv_young=1 cnt_young=1` and fail — proving the case discriminates the fix.
- [x] `host-signal-and-aba`: `Immediate` + `StreamOrdered` roundtrips; unregistered signal id errors; stale
  `HostSignalRef` never falsely done; pending-signal yield self-re-arms. **L20X-4 verified 2026-07-06.**
  Added a device-visible `g_host_signal_available[MAX_HOST_SIGNAL]` mirror (uploaded in `InitRegistries`)
  so `EmitHostSignal` rejects an unregistered id explicitly instead of publishing an undrained cell. A
  test-only `CoordHostSignalProbe` (driven by `RuntimeConfig.test_hs_*`) emits directly and records
  emit/done/stale/rearm: Immediate (`TestEcho`) done at handler return, StreamOrdered (`ExpertShareDma`,
  0-byte safe copy) done after stream sync, stale-generation ref never reads done (ABA guard), unregistered
  id returns no valid ref. **Caveat:** the self-rearm *count* stayed 0 because both handlers completed on the
  first poll; the yield-while-pending path is present but only truly stressed by a held-pending signal
  (`segment-stop-and-unready-rearm`, also landed).
- [x] `segment-stop-and-unready-rearm`: `BurstToMilestone` stops at target, budget, and pending external
  input; owner re-arms and resumes when input becomes ready. **L20X-4 verified 2026-07-06.** A synthetic
  `RunSegmentBurst` over a real `CoordSegmentPolicy` (built from host-driven `RuntimeConfig.test_seg_*`)
  proves all three stop reasons: reaches `CoordSegmentStop.cr_target` (progress==target), stops at
  `max_steps` budget (progress==max_steps), stops on unready input (`test_seg_input_ready==0`, progress
  unchanged) recording a self re-arm; a follow-up burst with input ready resumes from the persisted state to
  the target with the re-arm count preserved. Models D5.11 (host done-flag = input readiness).
- [x] `direct-write-transport`: arms test protocols to propose `DirectWriteIntent`, injects `TestEcho`, and
  asserts the migration reaches `CR_FULFILLED` via `CoordDirectTransport` (device `FencedPeerStore` + system
  fence) — the direct-transport counter advances and the provider's P2P cookie lands in the requester record.
  **L20X-4 verified 2026-07-06.**
- [x] `granter-urgency-serving`: posts three `LayerEcho` requests in one pass in REVERSE priority slot order
  (slot order = layer 2,1,0), asserts the provider seeker claims layer 0 (highest slot, posted last) before
  layer 2 and layer 2 last — distinguishing per-layer serving from naive first-by-slot. **L20X-4 verified
  2026-07-06.**
- [x] Source/ABI gates: `tests/phase5a_step5_source_contracts.sh` and `tests/phase5a_step5_contracts.cu`.
- [x] `Makefile` target `coord-registry-test`; `coord-e2e` remains as transition alias.

### G. Verify on node
- [x] L20X-4 native: `bash tests/phase5a_step5_source_contracts.sh`; `nvcc -std=c++17 -Iinclude -arch=sm_89 -dc tests/phase5a_step5_contracts.cu`; `make clean coord-registry-test ARCH=sm_89`; `timeout 60s ./build/coord_registry_test 0 1 2 --all` → PASS (`testecho-persistent-lifecycle` + `mixed-runtime-control`).
- [x] Adjacent L20X-4 regression: `workerop_test` → `4 passed, 0 failed`; `wheel_e2e_test 0 1 2 --all` → `22 passed, 0 failed, 0 blocked`.
- [x] **2026-07-06 L20X-4 — full eight-case gate GREEN:** `make clean coord-registry-test ARCH=sm_89` →
  `./build/coord_registry_test 0 1 2 --all` → ALL PASS (8/8 cases; stable over 2 back-to-back runs;
  `expertshare-full-house` also stable ×3 standalone); source gate + ABI contract compile pass; adjacent
  `workerop_test` 4/0 and `wheel_e2e_test 0 1 2` 22/0/0 still green after the non-test-build-affecting
  `EmitHostSignal`/`InitRegistries`/ActionMonitor-state-gate/`DrainTokenQueue`(#48) changes.
- [x] **2026-07-06 L20X-4 — 10/10 gate GREEN after the three beyond-gate items** (macro dogfood,
  `propose_transport`/`DirectWriteIntent`, per-layer serving): `make clean coord-registry-test ARCH=sm_89` →
  `./build/coord_registry_test 0 1 2 --all` → ALL PASS (10/10, stable ×2; adds `direct-write-transport` +
  `granter-urgency-serving`); source + ABI contract gates pass; adjacent `workerop_test` 4/0 and
  `wheel_e2e_test 0 1 2` 22/0/0 still green (macro/registry/seeker changes affect non-test builds).
- [x] **2026-07-07 L20X-4 — 15/15 gate GREEN after D5.11 authoritative baton + 256 MiB direct copy:**
  `make coord-registry-test ARCH=sm_89 NVCC=/usr/local/cuda/bin/nvcc` →
  `timeout 360s ./build/coord_registry_test 0 1 2 --all` → ALL PASS (15/15; adds
  `baton-authoritative`, `request-baton-authoritative`, `direct-write-large-copy`). Source + ABI gates pass
  (`phase5a_step5_source_contracts.sh`; `nvcc -std=c++17 -Iinclude -arch=sm_89 -dc
  tests/phase5a_step5_contracts.cu`); adjacent `workerop_test` 4/0 and `wheel_e2e_test 0 1 2 --all` 22/0/0
  still green.
- [x] Step-5 substrate CLOSED (15/15 verified); only Step 6 `dump_config` introspection remains deferred.

## Decisions log
- D5.2 **closed by freeze** (separate `CoordTrigger` table — OVERVIEW §1.4).
- D5.5 **decided: keep phase-2's 4 daemons, registry-driven** (Trigger + Request + Provider + Grant; symmetric
  2×2 of {requester,provider}×{originate,track}; non-blocking one-step-per-scan is the precondition). Abstraction inherits the topology; no merge.
- D5.7 **decided: lifecycle classes** (`CoordLifecycle{Persistent, OneShot}`, DESIGN §0) — runtime-read
  per-`CoordType` metadata selecting the ACTIVE-exit contract. 5a production types are `Persistent`;
  a test-only synthetic `OneShot` type exercises the reclaim branch, while real KV migration remains 5b.
  Pool-churn sizing → IMPLEMENT.
- D5.8 **decided: segment scheduling** (segment is the scheduling unit; `BurstToMilestone` vs budgeted
  `OneReadyStep` is `run_mode`, not priority). **Amended 2026-07-06:** milestone = target record state
  (`CoordSegmentStop{cr_target, cg_target}`, no protocol-named enum); per-segment `CoordUrgency` field
  dropped (enabled-entry layer covers priority, `run_mode` covers burst behavior).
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
- Drop-in macro/SDK mechanism: **landed and dogfooded in Step 5 (2026-07-06)** — ExpertShare + the test
  protocols register through `REGISTER_REQUEST_OP`/`GRANT_OP`/`COORD_PROTOCOL`/`COORD_TRIGGER`/`HOST_SIGNAL`
  with no daemon fallbacks. What stays **Step 6** is the higher-level SDK surface (`load_model`, layer-shape
  templates, `feed`/`gather`, `dump_config`, `sdk-test`), not the coordination registration mechanism. The
  GrantOP `propose_transport` hook + host-signal substrate (D5.13) are the mechanism under a future
  `CoordTransportService`'s host-mediated arms. File edits + test commands: see IMPLEMENT.
