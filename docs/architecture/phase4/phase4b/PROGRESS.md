# Phase 4B Progress

**Status: COMPLETE (in-tree scope)** — all five coordination seams dispatch by
`CoordType`/`ConditionType`, typed payload union landed; `REGISTER_*` macros remain
the post-phase-6 developer-extension track (see bottom).

Live-GPU validation on Node_H200 (sm_89): phase4-e2e 4/4, ipc-e2e 9/9,
coord-e2e TestEcho lifecycle PASS.

Prerequisite: Phase 4A complete ✓, Phase 4.5 complete ✓.

Verified on Node_H200 / L20X (`sm_89`, CUDA 13.0):
- flagless `phase4-e2e` 4/4 PASS, `ipc-e2e` 9/9 ALL PASS (ExpertShare behavior unchanged)
- `coord-e2e` TestEcho lifecycle PASS — observed
  `PENDING → CLAIMED → GRANTED → FULFILLED → STALED → CANCELED → EMPTY` (claimed by peer)

Commits: step 1 (rename), step 2a (dispatch seams), step 2b (TestEcho dummy + test).

See [OVERVIEW.md](OVERVIEW.html) for full design rationale.

---

## Struct / Enum Rename (mechanical, no behavior change) — ✓ DONE (step 1)

| Item | Status | Notes |
|------|--------|-------|
| `HelpRequestStatus` → `CoordStatus` (same values, `HR_`→`CR_`) | `[x]` | `buffer_types.cuh` |
| `HelpRequest` → `CoordRequest`; add `CoordType type` field + typed payload union | `[x]` | `CoordType` enum added; typed union landed: `expert_share` arm (`matrix`+`swap_slot_idx`) + `kv_xfer` demonstrator arm |
| `HelpGrant` → `CoordGrant`; add `CoordType type` | `[x]` | type carried from request for provider-side dispatch |
| `HelpRequestQueue` → `CoordRequestQueue` | `[x]` | same layout |
| `HelpGrantList` → `CoordGrantList` (`HG_`→`CG_`) | `[x]` | |
| `HostMemcpyInstruction` → `HostActionInstruction`; add `CoordType type` | `[x]` | `done` flag retained (Decision 2) |
| `HostMemcpyQueue` → `HostActionQueue` | `[x]` | |
| `MemcpyMonitor` → `ActionMonitor`; `TriggerHostMemcpy` → `TriggerHostAction` | `[x]` | |
| `SwapExpertSlot` / `SwapExpertMap` / `SE_*` | `[x]` | kept as-is (swap-slot lifecycle, not Help-specific) |

---

## Dispatch Seams (CoordType) — ✓ DONE (step 2a/2b)

Implemented as explicit `switch (CoordType)` dispatch functions. The generic CAS protocol
and `CoordStatus` state machine are unchanged; each party still owns its own transition.

| Seam | Function | Status | Notes |
|------|----------|--------|-------|
| Host action | `ActionMonitor` switch on `instr.type` | `[x]` | ExpertShare = `cudaMemcpyPeerAsync`; batched sync + `done` stay generic |
| Device finalize | `FulfillFinalizeDispatch` (provider-owned) | `[x]` | ExpertShare = `SwapStateActivator` (SE_ACTIVE + router map); advances `CR_FULFILLED`/`CG_ACTIVE` |
| Retraction drain | `RetractDrainDispatch` (provider-owned) | `[x]` | **5th seam** — token-drain handshake is ExpertShare-specific; per-type so a stream-less type does not block on a `DrainTokenQueue` ACK |
| Provider initiate | `FulfillPreClaimCheck` + `FulfillResourceAlloc` | `[x]` | pre-claim guard before the generic CAS extracted into `FulfillPreClaimCheck`; resource alloc after claim into `FulfillResourceAlloc`; CAS itself stays generic |
| Condition | `ConditionDispatch` + `ExpertShareCondition` | `[x]` | requester loop body extracted into `ConditionDispatch`; ExpertShare hotspot path reached via `ExpertShareCondition`; `CoordTestInject` remains the test-only condition injector |

---

## TestEcho Dummy + State-Machine Test — ✓ DONE (step 2b, behind `#ifdef TAPID_TEST_COORD`)

| Item | Status | Notes |
|------|--------|-------|
| `CoordType::TestEcho` enum value | `[x]` | test-only; compiled out of production binary |
| `CoordTestInject` (host-triggered via `rt_cfg.test_coord_inject`) | `[x]` | posts one TestEcho request; bypasses hotspot detector |
| `TestEchoFinalize` | `[x]` | provider finalize without router-map publish (dummy serves no real expert) |
| Host accessors `InjectTestCoord` / `ReadCRQ` | `[x]` | `DeviceAgent` + `HostScheduler` |
| `make coord-e2e` single-shot flagged build | `[x]` | flagged objects never mix with production targets |
| `tests/coord_registry_runner.cu` lifecycle assertions | `[x]` | asserts ordered multi-party transitions + return to EMPTY |

---

## Verification

| Item | Status |
|------|--------|
| Flagless build clean (`make ARCH=sm_89 phase4-e2e ipc-e2e`) | `[x]` |
| `phase4-e2e` all 4 cases pass | `[x]` |
| `ipc-e2e` all 9 cases pass | `[x]` |
| ExpertShare behavior identical to pre-4B (hotspot-threshold exercises full path) | `[x]` |
| `coord-e2e` TestEcho full lifecycle pass (multi-party, multi-stage) | `[x]` |

---

## Deferred (post-phase-6 developer-extension track)

- **`REGISTER_*` macros** — dispatch is explicit `switch` for now; macro sugar over the
  switches belongs to the Post-Phase-6 developer-extension track (per grand roadmap).
