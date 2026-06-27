# Phase 5a · Step 5 — CoordOp (control-plane registry)

**Depends on:** Step 4 (the paired-registry pattern + two-contract split — same shape, applied to the
control plane). **Status:** not started.
**Sibling of:** the data-plane registry family `{Pipeline (2), SOP (3), WorkerOp (4)}`. This is the
**fourth** member, on the **coordination** plane. The drop-in registration *mechanism* (macros +
device-upload + SDK headers) is **Step 6** — this step keeps the Tier-1 table behind the boundary,
exactly like Step 4.

## 1. Scope

The coordination subsystem (`src/coordinate_daemons.cu`) already has the **thin-wrapper + per-type
logic** shape — but the per-`CoordType` logic is **smeared across five `switch` sites**, so adding a
new coordination protocol means editing all five. Unify them into **one registered `CoordOp` per
`CoordType`**; the daemons become dumb dispatchers, mirroring `JobIssuer`/`PersistentCore`.

The per-type behavior, today, scattered:

| Switch site | line | what varies per `CoordType` |
|---|---|---|
| `FulfillPreClaimCheck(CoordType)` | [:524](../../../../src/coordinate_daemons.cu) | can this provider fulfill the request? |
| `FulfillResourceAlloc(CoordType)` | [:551](../../../../src/coordinate_daemons.cu) | grab which resource slot |
| `FulfillFinalizeDispatch(grant.type)` | [:893](../../../../src/coordinate_daemons.cu) | commit (`SwapStateActivator` / `TestEchoFinalize`) |
| `RetractDrainDispatch(grant.type)` | [:986](../../../../src/coordinate_daemons.cu) | abort / drain on revoke |
| `ConditionDispatch(ConditionType)` | [:742](../../../../src/coordinate_daemons.cu) | when to *raise* a request (`ExpertShareCondition`) |

`ExpertShare` + `TestEcho` ([buffer_types.cuh:339](../../../../include/buffer_types.cuh)) already
prove the seam — a third `CoordType` today = edit five sites; after this step = register one descriptor.

### The four daemons already exist — this step does **not** add one
The provider/requester sides are already the symmetric 2×2 (verified in code). The refactor **thins**
them, it does not grow them:

| Daemon | line | role | lifecycle SM | CoordOp callbacks it calls |
|---|---|---|---|---|
| `CoordRequester` | [:757](../../../../src/coordinate_daemons.cu) | decide + post a request | — | `condition` (via the trigger table, §3) |
| `CoordRequestTracker` | [:794](../../../../src/coordinate_daemons.cu) | request lifecycle | `CR_*` | (request-side cleanup; optional `req_finalize` hook) |
| `CoordProvider` | [:812](../../../../src/coordinate_daemons.cu) | seek + post a grant | — | `pre_claim_check`, `resource_alloc` |
| `CoordGrantTracker` | [:1016](../../../../src/coordinate_daemons.cu) | grant lifecycle (own block, so blocking drains don't stall seeking) | `CG_*` | `finalize`, `retract_drain` |

`CG_*` = `CG_EMPTY→PENDING→GRANTED→ACTIVE→ABORTED/REVOKED`
([buffer_types.cuh:376](../../../../include/buffer_types.cuh)); `CR_*` is the request-side mirror.
**The state machines and lifecycle stay in the daemons (the core); only the per-type leaves move into
the registry.**

### In scope
- `CoordOp` descriptor (the five callbacks) + a device-resident `g_coord_ops[MAX_COORD_TYPE]` table.
- `MAX_COORD_TYPE` cap in `config.cuh` (mirrors `MAX_BLOCK_CLASS`, Step 2).
- Move the five `switch` bodies into per-type registered functions; the existing
  `ExpertShareCondition` / `SwapStateActivator` / `TestEchoFinalize` *become* the `ExpertShare`
  callbacks; the `ExpertShare`/`TestEcho` cases of pre-claim/alloc/retract become entries.
- Thin the four daemons to index the table (Tier-1: a table populated like Step 4's, **not** the
  Step-6 macro registry yet).
- A small **trigger table** keyed by `ConditionType` → which `CoordType` to raise (the requester half;
  see §3 / D5.2).

### Out of scope
- The macro-based **drop-in registration** + SDK header carve-out — **Step 6**.
- `HostCommandDecoder` switch ([:115](../../../../src/coordinate_daemons.cu)) → a `HostCommandOp`
  table — smaller churn, host-control plane; **note it, defer to Step 6 or later.**
- New coordination protocols themselves (this step ships `ExpertShare` + `TestEcho` re-expressed).

## 2. Model

```cpp
struct CoordOp {
    // provider half (CoordProvider + CoordGrantTracker)
    bool     (*pre_claim_check)(uint32_t expert_id);                       // FulfillPreClaimCheck
    uint32_t (*resource_alloc)(CoordRequest& req, /*ctx*/);                // FulfillResourceAlloc
    void     (*finalize)(CoordGrant&, CoordRequest&, uint32_t swap_slot);  // SwapStateActivator / TestEchoFinalize
    void     (*retract_drain)(CoordGrant&);                                // RetractDrainDispatch
    // requester half (optional request-side completion hook)
    void     (*req_finalize)(CoordRequest&);                               // nullable
};
__device__ CoordOp g_coord_ops[MAX_COORD_TYPE];

// requester trigger: when does a condition raise a request, and of which type? (D5.2)
struct CoordTrigger { bool (*condition)(const RequesterCooldownState&); CoordType raises; };
__device__ CoordTrigger g_coord_triggers[MAX_CONDITION_TYPE];
```

Two small tables, not one, because **trigger ≠ protocol**: a `ConditionType` (e.g. `ExpertHotspot`)
*decides when* to ask; a `CoordType` (e.g. `ExpertShare`) *is* the protocol. They are not 1:1 (a
future condition could raise the same protocol). Keeping them separate keeps the requester trigger
independent of the provider/grant protocol.

## 3. Where it is consulted

```
CoordRequester (per pass):
  for ct in conditions:
     if g_coord_triggers[ct].condition(cooldown):  post CoordRequest{ type = g_coord_triggers[ct].raises }
CoordProvider (when idle, found a peer request r):
  if g_coord_ops[r.type].pre_claim_check(r.expert):
     slot = g_coord_ops[r.type].resource_alloc(r)
     post CoordGrant{ type = r.type, slot }                 // CG_PENDING
CoordGrantTracker (grant lifecycle, own block):
  on memcpy-done:  g_coord_ops[grant.type].finalize(grant, req, slot)   // → CG_ACTIVE
  on revoke/idle:  g_coord_ops[grant.type].retract_drain(grant)         // drain → CG_REVOKED → clean
CoordRequestTracker:  CR_* transitions (unchanged); optional g_coord_ops[type].req_finalize on fulfill
```

The daemons keep **all** lifecycle, seeking, granting, CAS, and `CG_*`/`CR_*` transitions. They lose
only the `switch` — replaced by a single indexed call. **Adding a `CoordType` = register one
`CoordOp` (+ a `CoordTrigger` if it has a new condition) — touch no daemon.**

## 4. Two-plane symmetry (this step completes it)

```
DATA plane :  Pipeline ─▶ JobIssuer + PersistentCore ─registry─▶ {SOP, WorkerOp}   (Steps 2,3,4)
CTRL plane :  Trigger  ─▶ Requester+RequestTracker + Provider+GrantTracker ─registry─▶ CoordOp  (Step 5)
```

Same shape both planes: **thin wrappers own lifecycle; a device-resident registry owns the per-op
leaves.** Data plane is driven by the Pipeline program (buffer `pc`); control plane by Conditions/Events.

## 5. Files touched

| File | Change |
|------|--------|
| `include/config.cuh` | add `MAX_COORD_TYPE`, `MAX_CONDITION_TYPE` (mirror `MAX_BLOCK_CLASS`) |
| `include/buffer_types.cuh` | add `CoordOp`, `CoordTrigger` structs |
| `include/coordinate_daemons.cuh` | declare `g_coord_ops`, `g_coord_triggers`; init entry |
| `src/coordinate_daemons.cu` | delete the 5 `switch` bodies; their cases become registered fns; the 4 daemons index the table |
| `include/device_config.cuh` | (tables live in `__device__` globals or `d_config` — D5.3) |
| `tests/` | coord-registry test (below) |

## 6. Test gate

- **Registry-equivalence** — re-run the existing `TestEcho` coordination flow (`TAPID_TEST_COORD`)
  through the `CoordOp` table; every `CG_*`/`CR_*` transition fires identically to the pre-refactor
  `switch` path (behavior-preserving refactor).
- **Third-type stub** — register a no-op third `CoordType` purely via a `CoordOp` entry (no daemon
  edit); a request of that type flows post→grant→finalize→clean. Proves "register, don't edit."
- **Regression** — `ExpertShare` expert-migration path still grants, activates the router map, drains,
  and retracts on idle (`ProviderIdleRetractIters`).

`make coord-registry-test ARCH=sm_89 && ./build/coord_registry_test` → PASS.

## 7. Open questions

- **D5.1 — `req_finalize` needed?** Does any current type need a request-side completion callback, or
  is `CR_FULFILLED` handling generic? *Lean: nullable hook, unused by `ExpertShare`/`TestEcho`.*
- **D5.2 — trigger/protocol split.** Confirm `CoordTrigger` (`ConditionType→CoordType`) as a separate
  table vs folding `condition` into `CoordOp`. *Lean: separate — trigger and protocol are not 1:1.*
- **D5.3 — table home.** `__device__` globals (like the planned WorkerOp table) vs a pointer in
  `d_config`. *Lean: `__device__` globals, populated at init; matches Step 6's upload path.*
- **D5.4 — `HostCommandDecoder`.** Same switch shape ([:115](../../../../src/coordinate_daemons.cu)) —
  fold into a `HostCommandOp` table now or defer? *Lean: defer; lower churn, host-control plane.*
