# Phase 4B Finish — Full CoordType Dispatch + Payload Union Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert the last two hardcoded coordination seams (requester condition, provider initiate) to `switch`-dispatch and add the typed `CoordRequest` payload union, so ExpertShare runs entirely through dispatch with zero behavior change.

**Architecture:** Pure code motion. Extract ExpertShare-specific bodies into `switch(ConditionType)` / `switch(CoordType)` leaf functions mirroring the existing `FulfillFinalizeDispatch` / `RetractDrainDispatch` idiom. The generic CAS protocol and `CoordStatus` state machine are untouched. `REGISTER_*` macros stay post-phase-6.

**Tech Stack:** CUDA C++ (`sm_89`), `cuda::atomic` system-scope. All builds/tests run on remote `Node_H200` (no CUDA on the dev box). Spec: `docs/superpowers/specs/2026-05-30-phase4b-finish-dispatch-design.md`.

---

## Build / test conventions (read once)

Local box has NO `nvcc`. Every build+run happens on `Node_H200` (4× L20X, `sm_89`, CUDA at `/usr/local/cuda/bin`). Per task:

```bash
# sync sources to the remote checkout
rsync -az ./src ./include ./tests ./Makefile Node_H200:/root/jylong/GPU_Daemon/
# build + run on the remote
ssh Node_H200 'cd ~/jylong/GPU_Daemon && export PATH=/usr/local/cuda/bin:$PATH && \
  make ARCH=sm_89 phase4-e2e ipc-e2e coord-e2e && \
  ./build/phase4_e2e_runner 0 1 2 --all && \
  ./build/ipc_e2e_runner 0 1 2 --all && \
  ./build/coord_registry_runner 0 1 2 --all'
```

GREEN baseline = `phase4_e2e` 4/4 PASS, `ipc_e2e` 9/9 PASS, `coord_e2e` TestEcho lifecycle PASS. `coord-e2e` is the `-DTAPID_TEST_COORD` single-shot build. Source-only checks (`test-phase4-e2e-source`) are grep-based and run locally.

Note (zsh on the dev box): unquoted `$VAR` is not word-split; quote remote commands in single quotes as shown.

---

## Task 0: Capture GREEN baseline (no code change)

**Files:** none.

- [ ] **Step 1: Confirm remote == local before building**

```bash
git hash-object src/coordinate_daemons.cu include/buffer_types.cuh
rsync -az ./src ./include ./tests ./Makefile Node_H200:/root/jylong/GPU_Daemon/
ssh Node_H200 'cd ~/jylong/GPU_Daemon && git hash-object src/coordinate_daemons.cu include/buffer_types.cuh'
```
Expected: hashes match on both sides.

- [ ] **Step 2: Build + run the full baseline on Node_H200**

```bash
ssh Node_H200 'cd ~/jylong/GPU_Daemon && export PATH=/usr/local/cuda/bin:$PATH && \
  make clean && make ARCH=sm_89 phase4-e2e ipc-e2e coord-e2e && \
  ./build/phase4_e2e_runner 0 1 2 --all && \
  ./build/ipc_e2e_runner 0 1 2 --all && \
  ./build/coord_registry_runner 0 1 2 --all'
```
Expected: `phase4_e2e` 4/4 PASS, `ipc_e2e` 9/9 PASS, `coord_e2e` lifecycle PASS. **Do not proceed if any baseline case fails** — investigate first.

---

## Task 1: Typed payload union on `CoordRequest`

**Files:**
- Modify: `include/buffer_types.cuh:346-355`
- Modify: `src/coordinate_daemons.cu` (refs at 239, 244, 276, 281, 594, 859)

- [ ] **Step 1: Grep every `req`-side `matrix` / `swap_slot_idx` read or write**

```bash
grep -rn "\.matrix\|->matrix\|\.swap_slot_idx\|->swap_slot_idx" src include | \
  grep -v "matrices\|local_eml\|eml->\|g\.swap_slot_idx\|grant\.\|instr\.\|->slots\[.*\]\.swap_slot_idx"
```
Expected: only the `req.matrix` / `req.swap_slot_idx` sites listed in this task. If grep surfaces an extra `req.swap_slot_idx` **read** (e.g. in the requester cleanup path), add it to Step 3's migration list before editing.

- [ ] **Step 2: Replace the `CoordRequest` struct with the union form**

In `include/buffer_types.cuh`, replace the struct at lines 346-355:

```cpp
struct CoordRequest {
    uint32_t expert_id;             // protocol-level: grant tracking keys on it
    uint32_t requester_device_id;
    uint32_t provider_device_id;    // filled by Provider after CAS
    uint32_t grant_slot_idx;        // protocol-level resource handle into Provider's grant list
    CoordType type{CoordType::ExpertShare};  // keys per-leaf dispatch
    union CoordPayload {
        // ExpertShare (and the TestEcho dummy that mirrors it): weight pointer + swap-region slot
        struct { float* matrix; uint32_t swap_slot_idx; } expert_share;
        // KvPageTransfer demonstrator arm — no consumer yet; proves the union is real
        struct { uint32_t page_ids[8]; uint32_t n_pages; } kv_xfer;
    } payload;
    cuda::atomic<CoordStatus, cuda::thread_scope_system> status{CR_EMPTY};
};
```

Note: `matrix` and `swap_slot_idx` leave the base struct; `expert_id` and `grant_slot_idx` stay (protocol-level). `payload` has no brace-initializer — every writer sets it explicitly.

- [ ] **Step 3: Migrate the six field references in `src/coordinate_daemons.cu`**

- Line 239 (`CoordRequesterPoster`): `req.matrix = mat;` → `req.payload.expert_share.matrix = mat;`
- Line 244 (`CoordRequesterPoster`): `req.swap_slot_idx = UINT32_MAX;` → `req.payload.expert_share.swap_slot_idx = UINT32_MAX;`
- Line 276 (`CoordTestInject`): `req.matrix = nullptr;` → `req.payload.expert_share.matrix = nullptr;`
- Line 281 (`CoordTestInject`): `req.swap_slot_idx = UINT32_MAX;` → `req.payload.expert_share.swap_slot_idx = UINT32_MAX;`
- Line 594 (`CoordGrantPoster`): `req.swap_slot_idx = swap_slot;` → `req.payload.expert_share.swap_slot_idx = swap_slot;`
- Line 859 (`TriggerHostAction`): `float* src_ptr = req.matrix;` → `float* src_ptr = req.payload.expert_share.matrix;`

Plus any extra read surfaced in Step 1.

- [ ] **Step 4: Build + run on Node_H200**

```bash
rsync -az ./src ./include ./tests ./Makefile Node_H200:/root/jylong/GPU_Daemon/
ssh Node_H200 'cd ~/jylong/GPU_Daemon && export PATH=/usr/local/cuda/bin:$PATH && \
  make ARCH=sm_89 phase4-e2e ipc-e2e coord-e2e && \
  ./build/phase4_e2e_runner 0 1 2 --all && \
  ./build/ipc_e2e_runner 0 1 2 --all && \
  ./build/coord_registry_runner 0 1 2 --all'
```
Expected: same GREEN as Task 0 (4/4, 9/9, lifecycle PASS). A compile error here means a missed `req.matrix`/`req.swap_slot_idx` reference — fix and re-run.

- [ ] **Step 5: Run local source + Python checks**

```bash
make test-phase4-e2e-source && python3 -m pytest -q python/tests
```
Expected: source grep checks pass; `6 passed`.

- [ ] **Step 6: Commit**

```bash
git add include/buffer_types.cuh src/coordinate_daemons.cu
git commit -m "Phase 4B: typed CoordRequest payload union (matrix+swap_slot_idx -> expert_share arm)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 2: Provider-initiate dispatch (Seam 2, two-hook behavior-preserving)

**Files:**
- Modify: `include/coordinate_daemons.cuh` (add 2 declarations)
- Modify: `src/coordinate_daemons.cu` (add 2 functions before `CoordGrantPoster` at 521; rewrite `CoordGrantPoster`)

- [ ] **Step 1: Declare the two leaf hooks**

In `include/coordinate_daemons.cuh`, near the other Block-4 declarations (around line 50):

```cpp
// Phase 4B provider-initiate seam (CoordType dispatch). Claim stays generic in CoordGrantPoster;
// these two leaves hold the type-specific pre-claim guard and resource allocation.
__device__ bool     FulfillPreClaimCheck(CoordType t, uint32_t expert_id);
__device__ uint32_t FulfillResourceAlloc(CoordType t, CoordRequest& req,
                                          uint32_t req_dev, uint32_t req_slot);
```

- [ ] **Step 2: Add the two leaf functions immediately before `CoordGrantPoster`**

Insert in `src/coordinate_daemons.cu` just above line 521:

```cpp
// Type-specific pre-claim guard. ExpertShare (and the TestEcho dummy that mirrors it) reject a
// request whose expert is already being provided via an active/migrating swap slot. A future
// type with no swap region returns true (default). Moved verbatim from CoordGrantPoster.
__device__ bool FulfillPreClaimCheck(CoordType t, uint32_t expert_id)
{
    switch (t) {
        case CoordType::ExpertShare:
#ifdef TAPID_TEST_COORD
        case CoordType::TestEcho:
#endif
        {
            for (uint32_t i = 0; i < N_MAX_SWAP_EXPERT; i++) {
                SwapExpertStatus ss = d_config.local_sem->slots[i].status
                                          .load(cuda::memory_order_acquire);
                if ((ss == SE_MIGRATING || ss == SE_ACTIVE)
                        && d_config.local_sem->slots[i].id == expert_id) {
                    return false;  // already providing this expert; reject duplicate
                }
            }
            return true;
        }
        default:
            return true;
    }
}

// Type-specific resource allocation, run AFTER the generic CAS claim. ExpertShare (and TestEcho)
// reserve a free SwapExpertSlot (SE_EMPTY -> SE_MIGRATING) and fill its bookkeeping. Returns the
// swap-slot index, or UINT32_MAX if none free (caller reverts the claim). Moved verbatim from
// CoordGrantPoster steps 2.
__device__ uint32_t FulfillResourceAlloc(CoordType t, CoordRequest& req,
                                         uint32_t req_dev, uint32_t req_slot)
{
    switch (t) {
        case CoordType::ExpertShare:
#ifdef TAPID_TEST_COORD
        case CoordType::TestEcho:
#endif
        {
            for (uint32_t i = 0; i < N_MAX_SWAP_EXPERT; i++) {
                SwapExpertStatus se_expected = SE_EMPTY;
                if (d_config.local_sem->slots[i].status.compare_exchange_strong(
                        se_expected, SE_MIGRATING,
                        cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
                    d_config.local_sem->slots[i].id                  = req.expert_id;
                    d_config.local_sem->slots[i].requester_device_id = req_dev;
                    d_config.local_sem->slots[i].cr_slot_idx         = req_slot;
                    d_config.local_sem->slots[i].offset              = (uint64_t)i * MATRIX_BYTES;
                    return i;
                }
            }
            return UINT32_MAX;
        }
        default:
            return UINT32_MAX;
    }
}
```

- [ ] **Step 3: Rewrite `CoordGrantPoster` to call the hooks around the generic claim**

Replace the body of `CoordGrantPoster` (lines 521-617) so the duplicate guard (534-544) and swap alloc (553-572) are gone, replaced by hook calls. Keep the CAS claim, grant-slot find, back-pointers, and grant publish exactly as before:

```cpp
__device__ void CoordGrantPoster(uint32_t found_dev, uint32_t found_slot, bool request_found)
{
    // CAS CR_PENDING -> CR_CLAIMED to win the request, allocate a swap slot (type-specific) and
    // grant slot, write back-pointers into the request, and publish CG_PENDING on own grant list.

    if (!request_found) return;

    uint32_t req_dev  = found_dev;
    uint32_t req_slot = found_slot;
    CoordRequestQueue* crq = d_config.peer_crq[req_dev];
    CoordRequest& req = crq->slots[req_slot];

    // Pre-claim guard (type-specific). ExpertShare: reject if already providing this expert.
    if (!FulfillPreClaimCheck(req.type, req.expert_id)) return;

    // Step 1: CAS CR_PENDING -> CR_CLAIMED (generic; bail if another provider won)
    CoordStatus expected_hr = CR_PENDING;
    if (!req.status.compare_exchange_strong(expected_hr, CR_CLAIMED,
            cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
        return;
    }

    // Step 2: type-specific resource allocation (ExpertShare: SE_EMPTY -> SE_MIGRATING swap slot)
    uint32_t swap_slot = FulfillResourceAlloc(req.type, req, req_dev, req_slot);
    if (swap_slot == UINT32_MAX) {
        req.status.store(CR_PENDING, cuda::memory_order_release);  // revert claim
        return;
    }

    // Step 3: Find a free CoordGrant slot (generic; scan for CG_EMPTY, do NOT set status yet).
    uint32_t grant_slot = UINT32_MAX;
    for (uint32_t i = 0; i < GRANT_LIST_CAPACITY; i++) {
        if (d_config.local_cgl->slots[i].status.load(cuda::memory_order_acquire) == CG_EMPTY) {
            grant_slot = i;
            break;
        }
    }
    if (grant_slot == UINT32_MAX) {
        // No grant slot available; revert swap slot and request
        d_config.local_sem->slots[swap_slot].status.store(SE_EMPTY, cuda::memory_order_release);
        req.status.store(CR_PENDING, cuda::memory_order_release);
        return;
    }

    // Step 4: Fill back-pointers into the requester's CoordRequest slot.
    req.provider_device_id = d_config.self_device_id;
    req.grant_slot_idx     = grant_slot;
    req.payload.expert_share.swap_slot_idx = swap_slot;

    // Step 5: Fill ALL CoordGrant fields before publishing CG_PENDING.
    CoordGrant& grant = d_config.local_cgl->slots[grant_slot];
    grant.expert_id            = req.expert_id;
    grant.provider_device_id   = d_config.self_device_id;
    grant.cr_slot_idx          = req_slot;
    grant.requester_device_id  = req_dev;
    grant.swap_slot_idx        = swap_slot;
    grant.type                 = req.type;   // carry coord type to provider-side dispatch
    __threadfence_system();
    grant.status.store(CG_PENDING, cuda::memory_order_release);
    d_config.local_cgl->count.fetch_add(1u, cuda::memory_order_release);
    printf("[CoordProvider gpu%u] claimed expert %u from dev%u, grant_slot=%u swap_slot=%u\n",
        d_config.self_device_id, req.expert_id, req_dev, grant_slot, swap_slot);
    // ExpertRouterMap updated by CoordGrantTracker after the P2P memcpy confirms SE_ACTIVE.
}
```

- [ ] **Step 4: Build + run on Node_H200**

```bash
rsync -az ./src ./include ./tests ./Makefile Node_H200:/root/jylong/GPU_Daemon/
ssh Node_H200 'cd ~/jylong/GPU_Daemon && export PATH=/usr/local/cuda/bin:$PATH && \
  make ARCH=sm_89 phase4-e2e ipc-e2e coord-e2e && \
  ./build/phase4_e2e_runner 0 1 2 --all && \
  ./build/ipc_e2e_runner 0 1 2 --all && \
  ./build/coord_registry_runner 0 1 2 --all'
```
Expected: GREEN (4/4, 9/9, lifecycle PASS). Same behavior — the duplicate guard still runs before the CAS, alloc after, identical order.

- [ ] **Step 5: Commit**

```bash
git add include/coordinate_daemons.cuh src/coordinate_daemons.cu
git commit -m "Phase 4B: extract provider-initiate seam to FulfillPreClaimCheck + FulfillResourceAlloc

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 3: Condition dispatch (Seam 1, requester)

**Files:**
- Modify: `include/buffer_types.cuh` (add `ConditionType` enum after `CoordType` at ~344)
- Modify: `include/coordinate_daemons.cuh` (add `RequesterCooldownState`, `ExpertShareCondition`, `ConditionDispatch` decls)
- Modify: `src/coordinate_daemons.cu` (extract `CoordRequester` body 654-728 into `ExpertShareCondition`; add `ConditionDispatch`; rewrite `CoordRequester` loop)

- [ ] **Step 1: Add the `ConditionType` enum**

In `include/buffer_types.cuh`, immediately after the `CoordType` enum (line 344):

```cpp
// Phase 4B: requester-side condition keys the detect+post seam. Each condition produces a
// request of some CoordType. New triggers (KV pressure, token reroute) add an enum value + leaf.
enum class ConditionType : uint8_t {
    ExpertHotspot = 0,   // scoreboard hotspot -> produces CoordType::ExpertShare
};
```

- [ ] **Step 2: Declare the cooldown-state struct and the two functions**

In `include/coordinate_daemons.cuh`, near the Block-2 declarations (around line 16-23):

```cpp
// Phase 4B requester-condition seam. CoordRequester owns the __shared__ cooldown state and passes
// it by reference into the condition leaf; ConditionDispatch keys on ConditionType.
struct RequesterCooldownState {
    bool*     s_sb_was_in_use;   // [N_SCORE_BOARD] in_use state from previous iteration
    uint64_t* s_sb_completions;  // monotonically increasing batch-completion counter
    uint64_t* s_fulfilled_at;    // [MAX_EXPERT_ID] completions-count when FULFILLED first seen
    bool*     s_was_fulfilled;   // [MAX_EXPERT_ID] had a FULFILLED slot last iteration
    uint32_t* s_hot_expert;      // shared scalar written by HotSpotIdentifier
};
__device__ void ExpertShareCondition(const RequesterCooldownState& st);
__device__ void ConditionDispatch(ConditionType ct, const RequesterCooldownState& st);
```

- [ ] **Step 3: Add `ExpertShareCondition` + `ConditionDispatch` before `CoordRequester`**

Insert in `src/coordinate_daemons.cu` just above `CoordRequester` (line 628). This is the current loop body (654-728) moved verbatim, with `s_hot_expert` → `*st.s_hot_expert`, `s_sb_completions` → `*st.s_sb_completions`, and the `[]` arrays via `st.`:

```cpp
// ExpertShare condition leaf: detect a scoreboard hotspot (all-thread; HotSpotIdentifier syncs),
// then thread-0 advances the batch-completion counter and applies Guards A/B/C before posting.
// Moved verbatim from the old CoordRequester loop body — no logic change.
__device__ void ExpertShareCondition(const RequesterCooldownState& st)
{
    bool hotspot = HotSpotIdentifier(st.s_hot_expert);
    const ThreadLayout t = LinearThreadLayout();

    if (t.linear_id == 0) {
#ifdef TAPID_TEST_COORD
        CoordTestInject();   // test-only: post one TestEcho request when host triggers
#endif
        // Step A — unconditional: advance batch-completion counter via in_use 1->0 transitions.
        for (size_t i = 0; i < d_config.sb_size; i++) {
            bool now_in_use =
                (d_config.sb[i]->in_use.load(cuda::memory_order_acquire) != 0);
            if (st.s_sb_was_in_use[i] && !now_in_use) (*st.s_sb_completions)++;
            st.s_sb_was_in_use[i] = now_in_use;
        }

        if (hotspot) {
            uint32_t hot = *st.s_hot_expert;
            // Guard A — swap-expert filter.
            bool is_swap_expert = false;
            SwapExpertMap* sem = d_config.local_sem;
            for (int s = 0; s < (int)N_MAX_SWAP_EXPERT; s++) {
                SwapExpertStatus ss = sem->slots[s].status.load(cuda::memory_order_acquire);
                if ((ss == SE_MIGRATING || ss == SE_ACTIVE) && sem->slots[s].id == hot) {
                    is_swap_expert = true;
                    break;
                }
            }

            if (!is_swap_expert) {
                CoordRequestQueue* crq = d_config.peer_crq[d_config.self_device_id];
                uint32_t head = crq->head.load(cuda::memory_order_acquire);
                uint32_t tail = crq->tail.load(cuda::memory_order_acquire);

                // Guard B — block if any in-flight setup request for this expert exists.
                bool setup_in_progress = false;
                bool any_fulfilled     = false;
                for (uint32_t s = head; s != tail; s++) {
                    CoordRequest& r = crq->slots[s % CR_QUEUE_CAPACITY];
                    CoordStatus rs = r.status.load(cuda::memory_order_acquire);
                    if (r.expert_id != hot) continue;
                    if (rs == CR_PENDING || rs == CR_CLAIMED || rs == CR_GRANTED) {
                        setup_in_progress = true; break;
                    }
                    if (rs == CR_FULFILLED) any_fulfilled = true;
                }

                // Step B — first FULFILLED transition starts the cooldown clock.
                if (any_fulfilled && !st.s_was_fulfilled[hot]) {
                    st.s_fulfilled_at[hot] = *st.s_sb_completions;
                }
                st.s_was_fulfilled[hot] = any_fulfilled;

                // Guard C — FULFILLED cooldown across scoreboard completions.
                static constexpr uint64_t BATCHES_BEFORE_NEW_HELPER = 3;
                bool fulfilled_cooldown = any_fulfilled &&
                    (*st.s_sb_completions - st.s_fulfilled_at[hot]
                        < BATCHES_BEFORE_NEW_HELPER);

                if (!setup_in_progress && !fulfilled_cooldown) {
                    st.s_was_fulfilled[hot] = false;
                    CoordRequesterPoster(hot);
                }
            }
        }
    }
    __syncthreads();
}

// Phase 4B requester-condition dispatch. One case per in-tree ConditionType, mirroring
// FulfillFinalizeDispatch. New triggers add a case; the requester loop body stays generic.
__device__ void ConditionDispatch(ConditionType ct, const RequesterCooldownState& st)
{
    switch (ct) {
        case ConditionType::ExpertHotspot:
            ExpertShareCondition(st);
            break;
    }
}
```

- [ ] **Step 4: Rewrite `CoordRequester` to keep shared state + dispatch**

Replace `CoordRequester` (lines 628-732) with the slim driver — declarations and init unchanged, loop body delegated:

```cpp
// Block 2: detects conditions and posts new coord requests. Owns the __shared__ cooldown state;
// delegates the per-condition detect+post to ConditionDispatch.
__device__ void CoordRequester()
{
    __shared__ uint32_t s_hot_expert;
    __shared__ bool     s_sb_was_in_use[N_SCORE_BOARD];
    __shared__ uint64_t s_sb_completions;
    __shared__ uint64_t s_fulfilled_at[MAX_EXPERT_ID];
    __shared__ bool     s_was_fulfilled[MAX_EXPERT_ID];

    const ThreadLayout t = LinearThreadLayout();

    if (t.linear_id == 0) {
        for (size_t i = 0; i < N_SCORE_BOARD; i++)   s_sb_was_in_use[i] = false;
        s_sb_completions = 0;
        for (uint32_t e = 0; e < (uint32_t)MAX_EXPERT_ID; e++) {
            s_fulfilled_at[e]   = 0;
            s_was_fulfilled[e]  = false;
        }
    }
    __syncthreads();

    RequesterCooldownState st{
        s_sb_was_in_use, &s_sb_completions, s_fulfilled_at, s_was_fulfilled, &s_hot_expert
    };

    while (ShouldRun()) {
        ConditionDispatch(ConditionType::ExpertHotspot, st);
        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
}
```

- [ ] **Step 5: Build + run on Node_H200**

```bash
rsync -az ./src ./include ./tests ./Makefile Node_H200:/root/jylong/GPU_Daemon/
ssh Node_H200 'cd ~/jylong/GPU_Daemon && export PATH=/usr/local/cuda/bin:$PATH && \
  make ARCH=sm_89 phase4-e2e ipc-e2e coord-e2e && \
  ./build/phase4_e2e_runner 0 1 2 --all && \
  ./build/ipc_e2e_runner 0 1 2 --all && \
  ./build/coord_registry_runner 0 1 2 --all'
```
Expected: GREEN (4/4, 9/9, lifecycle PASS). The hotspot-threshold case in `phase4_e2e` exercises the full ExpertShare path through the new dispatch.

- [ ] **Step 6: Commit**

```bash
git add include/buffer_types.cuh include/coordinate_daemons.cuh src/coordinate_daemons.cu
git commit -m "Phase 4B: extract requester condition seam to ConditionDispatch + ExpertShareCondition

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 4: Documentation — un-stale README + mark Phase 4B complete

**Files:**
- Modify: `README.md` (the `HelpRequester`/`HelpProvider`/`HostMemcpyQueue` block around line 100)
- Modify: `doc/phase4/phase4b/PROGRESS.md`

- [ ] **Step 1: Refresh README terminology**

In `README.md`, replace stale names with the current ones (read the section first to match exact phrasing): `HelpRequester` → `CoordRequester`, `HelpProvider` → `CoordProvider`, `HostMemcpyQueue` → `HostActionQueue`, `HelpRequest`/`HelpGrant` → `CoordRequest`/`CoordGrant`. Update any prose describing "memcpy queue" to "host action queue / ActionMonitor".

- [ ] **Step 2: Flip the two `[~]` seams to `[x]` in PROGRESS.md**

In `doc/phase4/phase4b/PROGRESS.md` "Dispatch Seams" table (lines 46-47): change the `Provider initiate` and `Condition` rows from `[~]` to `[x]`, updating notes to reference `FulfillPreClaimCheck`/`FulfillResourceAlloc` and `ConditionDispatch`/`ExpertShareCondition`.

- [ ] **Step 3: Update the Deferred section + status line**

In `doc/phase4/phase4b/PROGRESS.md`: remove "Genericized requester/provider loops" and "CoordRequest payload union" from the Deferred section. Leave `REGISTER_*` macros listed as deferred (post-phase-6). Change the document's `IN PROGRESS` status header to `COMPLETE (in-tree scope)`. Add a note: live-GPU validation performed on Node_H200 (sm_89); `REGISTER_*` macros remain the post-phase-6 developer-extension track.

- [ ] **Step 4: Run local source checks**

```bash
make test-phase4-e2e-source
grep -rn "HelpRequester\|HelpProvider\|HostMemcpyQueue" README.md include src
```
Expected: source grep checks pass; second grep returns **no matches** (README fully de-staled; code was already clean).

- [ ] **Step 5: Commit**

```bash
git add README.md doc/phase4/phase4b/PROGRESS.md
git commit -m "Phase 4B docs: un-stale README to Coord/HostAction; mark Phase 4B complete (in-tree)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Final verification

- [ ] **Full clean build + all suites on Node_H200**

```bash
rsync -az ./src ./include ./tests ./Makefile Node_H200:/root/jylong/GPU_Daemon/
ssh Node_H200 'cd ~/jylong/GPU_Daemon && export PATH=/usr/local/cuda/bin:$PATH && \
  make clean && \
  make ARCH=sm_89 all test-phase4-contracts test-phase4-e2e-source phase4-e2e ipc-e2e coord-e2e && \
  ./build/phase4_e2e_runner 0 1 2 --all && \
  ./build/ipc_e2e_runner 0 1 2 --all && \
  ./build/coord_registry_runner 0 1 2 --all'
```
Expected: clean build, `phase4_e2e` 4/4, `ipc_e2e` 9/9, `coord_e2e` lifecycle PASS.

- [ ] **Local protocol/ABI tests**

```bash
python3 -m pytest -q python/tests
```
Expected: `6 passed`.

---

## Notes for the implementer

- **Every behavior must be identical to Task 0's baseline.** These are extractions, not redesigns. If any E2E case changes result, stop and diff against the original function body — you almost certainly dropped or reordered a line.
- **TestEcho rides the ExpertShare path** in `CoordGrantPoster` today (the function is currently type-agnostic). Both `FulfillPreClaimCheck` and `FulfillResourceAlloc` group `ExpertShare` and `TestEcho` in one case to preserve that. Do not give TestEcho a `default` no-op path here.
- **Shared cooldown arrays must stay `__shared__` in `CoordRequester`** and be passed by pointer via `RequesterCooldownState`. They cannot be declared inside `ExpertShareCondition` (would be per-thread local, breaking the cross-iteration cooldown).
- **No live GPU on the dev box** — never claim a runtime PASS you have not seen come back from Node_H200.
