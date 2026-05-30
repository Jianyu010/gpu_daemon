# Phase 4B Finish — Full CoordType Dispatch + Typed Payload Union

**Date:** 2026-05-30
**Branch:** phase4b-coordsystem
**Status:** design approved (pending spec review)

## Goal

Bring Phase 4B to its final state: ExpertShare runs through `switch(CoordType)` /
`switch(ConditionType)` dispatch at **all five** coordination seams, with **no hardcoded
ExpertShare logic remaining in the daemon loop bodies**. Add the typed `CoordRequest` payload
union. This is the achievable completion of Phase 4B's stated scope.

**Explicitly NOT in scope** (stays post-phase-6 per `doc/grand_roadmap.md`):
- `REGISTER_*` macros / dynamic function-pointer registry. Dispatch is explicit `switch`.
  For a fixed in-tree `CoordType` enum the switch is equivalent in capability; the macros are
  ergonomic sugar only and CUDA device-function-pointer machinery adds real risk for zero
  runtime gain.

**Hard constraint:** no behavior change to the production ExpertShare path. Every extraction is
code motion. All existing E2E/contract tests must pass unmodified.

## Background — the five seams

| # | Seam | Side | Current state |
|---|------|------|---------------|
| 1 | Condition (detect + post) | requester | **hardcoded** `HotSpotIdentifier` + guards + `CoordRequesterPoster` |
| 2 | Provider initiate (claim + alloc) | provider | **hardcoded** in `CoordGrantPoster` |
| 3 | Host action | host | done — `ActionMonitor` switch on `instr.type` |
| 4 | Device finalize | provider | done — `FulfillFinalizeDispatch` |
| 5 | Retraction drain | provider | done — `RetractDrainDispatch` |

This spec converts seams 1 and 2 to the same dispatch idiom already established by seams 3–5.

## Design

### Seam 1 — Condition dispatch (requester)

Add:

```cpp
enum class ConditionType : uint8_t {
    ExpertHotspot = 0,   // produces CoordType::ExpertShare
};
```

Extract the existing requester body (`src/coordinate_daemons.cu` lines ~654–726: the
`HotSpotIdentifier` call, Guard A swap-expert filter, Guard B in-flight filter, Guard C
FULFILLED cooldown, and the `CoordRequesterPoster` call) **verbatim** into:

```cpp
__device__ void ExpertShareCondition(/* shared cooldown state passed by ref */);
```

The delicate guards and the per-expert cooldown shared state (`s_fulfilled_at[]`,
`s_was_fulfilled[]`, `s_sb_completions`, `s_sb_was_in_use[]`) are moved unchanged. Because
`HotSpotIdentifier` uses block-wide `__syncthreads`, `ExpertShareCondition` is called by all
threads; the all-thread detect runs first, then `if (linear_id == 0)` wraps the guards + post,
exactly as today.

Add the thin dispatcher mirroring `FulfillFinalizeDispatch`:

```cpp
__device__ void ConditionDispatch(ConditionType ct, /* shared state refs */) {
    switch (ct) {
        case ConditionType::ExpertHotspot:
            ExpertShareCondition(/* refs */);
            break;
    }
}
```

`CoordRequester()` keeps its shared-state declarations + init, and in the loop calls
`ConditionDispatch(ConditionType::ExpertHotspot, ...)` instead of naming the ExpertShare logic
directly. New condition types (KV pressure, token reroute) become new enum values + cases.

`CoordTestInject` is unchanged — it remains the test-only condition (its own injection seam
under `#ifdef TAPID_TEST_COORD`), bypassing the production detector as it does now.

### Seam 2 — Provider-initiate dispatch (two-hook, behavior-preserving)

`CoordGrantPoster()` orchestration order is preserved exactly:
`pre-claim check → CAS claim → resource alloc → grant publish`. Only the type-specific blocks
become dispatch leaves; the CAS claim and grant-slot publish stay generic in `CoordGrantPoster`.

```cpp
// ExpertShare leaf: duplicate-swap-expert guard (current lines 534–544)
__device__ bool FulfillPreClaimCheck(CoordType t, uint32_t expert_id);

// ExpertShare leaf: SE_EMPTY -> SE_MIGRATING swap-slot alloc + slot field fill
// (current lines 553–572). Returns swap_slot, or UINT32_MAX on failure.
__device__ uint32_t FulfillResourceAlloc(CoordType t, CoordRequest& req, uint32_t req_dev,
                                         uint32_t req_slot);
```

Each is a `switch(t)` with the ExpertShare case holding the moved code and a `default`. Revised
`CoordGrantPoster`:

1. `if (!FulfillPreClaimCheck(req.type, req.expert_id)) return;`  *(generic order point)*
2. CAS `CR_PENDING → CR_CLAIMED` — **generic, unchanged**
3. `uint32_t swap_slot = FulfillResourceAlloc(req.type, req, req_dev, req_slot);`
   `if (swap_slot == UINT32_MAX) { req.status.store(CR_PENDING); return; }`
4. Grant-slot find + base grant field fill + publish `CG_PENDING` — **generic, unchanged**

No claim-then-revert on the duplicate path (pre-claim check stays before the CAS), so behavior
is identical to today.

### Typed payload union (CoordRequest)

```cpp
struct CoordRequest {
    uint32_t expert_id;             // protocol-level: grant tracking keys on it
    uint32_t requester_device_id;
    uint32_t provider_device_id;    // filled by provider after CAS
    uint32_t grant_slot_idx;        // protocol-level resource handle
    CoordType type{CoordType::ExpertShare};
    union {
        struct { float* matrix; uint32_t swap_slot_idx; } expert_share;
        struct { uint32_t page_ids[8]; uint32_t n_pages; } kv_xfer;  // demonstrator arm
    } payload;
    cuda::atomic<CoordStatus, cuda::thread_scope_system> status{CR_EMPTY};
};
```

Per approved Decision-1: `swap_slot_idx` **moves out of base into `payload.expert_share`**
alongside `matrix`. `grant_slot_idx` and `expert_id` stay in base (protocol-level).

Migration sites (small, all in `src/coordinate_daemons.cu` unless noted):
- `req.matrix` → `req.payload.expert_share.matrix`: lines 239, 276, 859
- `req.swap_slot_idx` → `req.payload.expert_share.swap_slot_idx`: lines 244, 281, 594
- Any read-back of `req.swap_slot_idx` in the requester cleanup/tracker path (verify during
  implementation; grep `req.*swap_slot_idx` across src/include before editing).

Note: `CoordGrant.swap_slot_idx` and `HostActionInstruction.swap_slot_idx` are separate cached
copies on separate structs — they are NOT part of this union and do not move.

The `kv_xfer` arm has no consumer yet; it exists to prove the union is real and to give the next
in-tree type a landing spot. This is the one deliberate non-YAGNI inclusion, per explicit
direction to add the union now.

## Files touched

- `include/buffer_types.cuh` — `CoordRequest` union; `enum class ConditionType`.
- `include/coordinate_daemons.cuh` — declarations for `ConditionDispatch`, `ExpertShareCondition`,
  `FulfillPreClaimCheck`, `FulfillResourceAlloc`.
- `src/coordinate_daemons.cu` — extract seam 1 + seam 2 bodies into the new functions; rewire
  `CoordRequester` and `CoordGrantPoster`; payload-union field migrations.
- `src/device_agent.cu` — `req`-side `swap_slot_idx`/`matrix` debug-print references if any
  (grant-side `g.swap_slot_idx` at line 227 is unaffected).
- `README.md` — refresh stale `HelpRequester`/`HelpProvider`/`HostMemcpyQueue` terminology to
  `Coord*`/`HostAction*` (separate cleanup, bundled since docs are being corrected).
- `doc/phase4/phase4b/PROGRESS.md` — flip the two `[~]` seams to `[x]`, move "Genericized
  requester/provider loops" and "payload union" out of Deferred; mark Phase 4B COMPLETE for the
  in-tree scope; restate that `REGISTER_*` macros remain post-phase-6.

## Testing

- `make ARCH=sm_89 phase4-e2e ipc-e2e coord-e2e test-phase4-contracts test-phase4-e2e-source`
- Behavior-preserving extraction ⇒ all existing cases pass unmodified: `phase4-e2e` 4/4,
  `ipc-e2e` 9/9, `coord-e2e` TestEcho full lifecycle.
- `python3 -m pytest -q python/tests` (protocol/ABI) — payload-union changes the `CoordRequest`
  layout; if any Python ABI test mirrors that struct, update it in lockstep and document the
  offset change.

**Environment caveat:** this host has no live GPU (no `nvcc`; Docker GPU passthrough fails with
`failed to discover GPU vendor from CDI`). Verification here is limited to Docker compile +
source-contract + Python ABI. Live `phase4-e2e`/`ipc-e2e`/`coord-e2e` runtime must be run on
Node_H200 (sm_89), matching the validation pattern of prior Phase 4B commits.

## Risks

- **ABI shift:** moving `swap_slot_idx` into the union changes `CoordRequest` size/offsets.
  Anything that memcpy's or mirrors the struct (Python ABI tests, IPC layout asserts) must be
  updated together. Mitigation: run `test-phase4-contracts` + `pytest python/tests` first to
  surface layout asserts.
- **Shared-state plumbing (seam 1):** the cooldown shared arrays must remain `__shared__` at
  kernel scope in `CoordRequester` and be passed by reference into `ExpertShareCondition` — they
  cannot be declared inside the extracted function. Mitigation: pass a small refs struct/pointers.
- **No live-GPU gate here:** logic regressions in the P2P protocol cannot be caught locally.
  Mitigation: keep every change as pure code motion; land behind the same Node_H200 run the
  prior commits used before declaring COMPLETE.
