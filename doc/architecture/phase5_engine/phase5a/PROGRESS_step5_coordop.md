# Phase 5a · Step 5 — CoordOp (progress)

**Status: NOT STARTED.** Design: [DESIGN_step5_coordop.md](DESIGN_step5_coordop.md).
**Blocked on:** Step 4 (paired-registry pattern). **Note:** the 4 coord daemons already exist; this
thins them — it does not add a daemon.

## Task checklist

### A. Registry types
- [ ] `include/config.cuh`: `MAX_COORD_TYPE`, `MAX_CONDITION_TYPE` (mirror `MAX_BLOCK_CLASS`).
- [ ] `include/buffer_types.cuh`: `CoordOp` (5 callbacks) + `CoordTrigger` (`ConditionType→CoordType`).
- [ ] `include/coordinate_daemons.cuh`: declare `g_coord_ops[]`, `g_coord_triggers[]` + init entry.

### B. Move switch bodies → registered fns
- [ ] `FulfillPreClaimCheck` switch → per-type `pre_claim_check` ([coordinate_daemons.cu:524](../../../../src/coordinate_daemons.cu)).
- [ ] `FulfillResourceAlloc` switch → per-type `resource_alloc` ([:551](../../../../src/coordinate_daemons.cu)).
- [ ] `FulfillFinalizeDispatch` switch → `finalize` (`SwapStateActivator`/`TestEchoFinalize`) ([:893](../../../../src/coordinate_daemons.cu)).
- [ ] `RetractDrainDispatch` switch → `retract_drain` ([:986](../../../../src/coordinate_daemons.cu)).
- [ ] `ConditionDispatch` switch → `CoordTrigger.condition` + `raises` ([:742](../../../../src/coordinate_daemons.cu)).

### C. Thin the daemons (table-index, lifecycle unchanged)
- [ ] `CoordRequester` → `g_coord_triggers[ct]`.
- [ ] `CoordProvider` → `g_coord_ops[r.type].pre_claim_check/resource_alloc`.
- [ ] `CoordGrantTracker` → `g_coord_ops[grant.type].finalize/retract_drain` (own block; `CG_*` unchanged).
- [ ] `CoordRequestTracker` → `CR_*` unchanged (+ optional `req_finalize`).

### D. Tests
- [ ] `tests/coord_registry_test.cu` — `TestEcho` flow through the table; all `CG_*`/`CR_*` preserved.
- [ ] No-op 3rd `CoordType` via a `CoordOp` entry only (no daemon edit) → post→grant→finalize→clean.
- [ ] Regression: `ExpertShare` migration grants/activates/drains/retracts (`ProviderIdleRetractIters`).
- [ ] `Makefile` target `coord-registry-test`.

### E. Verify on node
- [ ] `make coord-registry-test ARCH=sm_89 && ./build/coord_registry_test` → PASS.
- [ ] Record commit + node result.

## Decisions log
- (pending) D5.1 (`req_finalize` needed?), D5.2 (trigger/protocol split — lean separate),
  D5.3 (table home — lean `__device__` globals), D5.4 (`HostCommandDecoder` → table — defer).

## Notes
- Behavior-preserving refactor: the `switch` leaves move to the registry; daemons keep all lifecycle
  + state machines. `ExpertShare` + `TestEcho` are the two existing types proving the seam.
- The drop-in macro/SDK mechanism is **Step 6** — Step 5 keeps a Tier-1 table (like Step 4).
