#include "coordinate_daemons.cuh"

extern __constant__ DeviceConfig d_config;

__device__ HostCommandResult ApplySetPipeline(const SetPipelinePayload& payload)
{
    if (payload.n_stages > MAX_PIPELINE_STAGES) {
        return HostCommandResult::InvalidPayload;
    }

    if (payload.n_stages == 0u) {
        return HostCommandResult::InvalidPayload;
    }

    // G8: validate MAX_BARRIER_FREE_DEPTH. Count consecutive non-FullBarrier
    // StageDependency entries; reject if any contiguous run exceeds the cap.
    // Required before Task 10 allocates intermediate buffers.
    {
        uint32_t run = 0u;
        for (uint32_t i = 0; i < payload.n_stages; i++) {
            if (payload.stages[i].dep == StageDependency::FullBarrier) {
                run = 0u;
            } else {
                run++;
                if (run > MAX_BARRIER_FREE_DEPTH) {
                    return HostCommandResult::InvalidPayload;
                }
            }
        }
    }

    PipelineDescriptor* pipeline = d_config.pipeline;
    uint32_t version = pipeline->version.load(cuda::memory_order_acquire);
    if (version & 1u) version++;
    pipeline->version.store(version + 1u, cuda::memory_order_release);
    __threadfence_system();

    pipeline->n_stages = payload.n_stages;
    for (uint32_t i = 0; i < payload.n_stages; i++) {
        pipeline->stages[i] = payload.stages[i];
    }
    for (uint32_t i = payload.n_stages; i < MAX_PIPELINE_STAGES; i++) {
        pipeline->stages[i] = StageDirective{};
    }

    __threadfence_system();
    pipeline->version.store(version + 2u, cuda::memory_order_release);
    return HostCommandResult::Ok;
}

__device__ HostCommandResult ApplyUpdateConfig(const UpdateConfigPayload& payload)
{
    RuntimeConfig* rc = d_config.rt_cfg;
    if (rc == nullptr) return HostCommandResult::InvalidPayload;
    if (payload.value == 0u) return HostCommandResult::InvalidPayload;
    switch (payload.field) {
        case ConfigField::HotspotSbThreshold:
            rc->hotspot_sb_threshold = payload.value; break;
        case ConfigField::NanosleepPollDelayNs:
            rc->nanosleep_poll_delay_ns = payload.value; break;
        case ConfigField::NanosleepSlotWaitNs:
            rc->nanosleep_slot_wait_ns = payload.value; break;
        case ConfigField::ProviderIdleRetractIters:
            rc->provider_idle_retract_iters = payload.value; break;
        case ConfigField::OmniRetryLimit:
            rc->omni_retry_limit = payload.value; break;
        default:
            return HostCommandResult::InvalidPayload;
    }
    __threadfence();
    return HostCommandResult::Ok;
}

__device__ HostCommandResult ApplyUpdateDirective(const UpdateDirectivePayload& payload)
{
    PipelineDescriptor* pipeline = d_config.pipeline;
    uint32_t n_stages = pipeline->n_stages;
    if (payload.stage_idx >= n_stages || n_stages > MAX_PIPELINE_STAGES) {
        return HostCommandResult::InvalidPayload;
    }

    // P3-SW bug fix: revalidate MAX_BARRIER_FREE_DEPTH for the whole pipeline with
    // the substituted stage. update_directive can change a stage's dep such that
    // the pipeline now has a contiguous non-FullBarrier run > MAX_BARRIER_FREE_DEPTH,
    // even if the original set_pipeline passed validation.
    {
        uint32_t run = 0u;
        for (uint32_t i = 0; i < n_stages; i++) {
            StageDependency dep = (i == payload.stage_idx)
                ? payload.directive.dep
                : pipeline->stages[i].dep;
            if (dep == StageDependency::FullBarrier) {
                run = 0u;
            } else {
                run++;
                if (run > MAX_BARRIER_FREE_DEPTH) {
                    return HostCommandResult::InvalidPayload;
                }
            }
        }
    }

    uint32_t version = pipeline->version.load(cuda::memory_order_acquire);
    if (version & 1u) version++;
    pipeline->version.store(version + 1u, cuda::memory_order_release);
    __threadfence_system();

    pipeline->stages[payload.stage_idx] = payload.directive;

    __threadfence_system();
    pipeline->version.store(version + 2u, cuda::memory_order_release);
    return HostCommandResult::Ok;
}

__device__ HostCommandResult DecodeHostCommand(HostCommand& cmd)
{
    switch (cmd.type) {
    case HostCommandType::SetPipeline:
        return ApplySetPipeline(*reinterpret_cast<const SetPipelinePayload*>(cmd.payload));
    case HostCommandType::UpdateDirective:
        return ApplyUpdateDirective(*reinterpret_cast<const UpdateDirectivePayload*>(cmd.payload));
    case HostCommandType::UpdateConfig:
        return ApplyUpdateConfig(*reinterpret_cast<const UpdateConfigPayload*>(cmd.payload));
    default:
        return HostCommandResult::InvalidType;
    }
}

__device__ void HostCommandDecoder()
{
    const ThreadLayout t = LinearThreadLayout();

    while (ShouldRun()) {
        if (t.linear_id == 0 && d_config.hcq != nullptr && d_config.pipeline != nullptr) {
            for (uint32_t i = 0; i < CMD_QUEUE_DEPTH; i++) {
                HostCommand& cmd = d_config.hcq->slots[i];
                if (cmd.ready.load(cuda::memory_order_acquire) != 1u) {
                    continue;
                }
                HostCommandResult result = DecodeHostCommand(cmd);
                cmd.result = result;
                __threadfence_system();
                cmd.ready.store(2u, cuda::memory_order_release);
            }
        }
        __syncthreads();
        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
}


// ======================================
// Shared-memory layout for coordinator blocks
//
// Both HelpRequester (block 2) and HelpProvider (block 4) use
// __shared__ variables to communicate between thread 0 (which drives logic)
// and all threads (which participate in HelpRequestSeeker).
// ======================================


// ======================================
// Help Request Poster
// ======================================

__device__ bool HotSpotIdentifier(uint32_t* s_hot_expert)
{
    // Should decide based on the occupancy of scoreboards instead of jobqueue length.
    // JobQueue length is largely decided by JobIssuer efficiency and the nature of Worker;
    // the latter could be an important component for async pipelines, but is unrelated to
    // "inter-device" imbalance -- we should not trigger on this.
    //
    // Scan all active scoreboards. Sum (n_jobs_expected - n_jobs_finished) per expert.
    // MAX_EXPERT_ID = 64, so a 256-byte stack array is fine.

    __shared__ bool s_found;
    const ThreadLayout t = LinearThreadLayout();

    if (t.linear_id == 0) {
        uint32_t pending[MAX_EXPERT_ID] = {};
        for (size_t i = 0; i < d_config.ti_size; i++) {
            TokenInBuffer* ti = d_config.ti[i];
            BufferStatus st = ti->status.load(cuda::memory_order_acquire);
            if (st != B_READY && st != B_INUSE) continue;
            uint32_t exp = ti->expert;
            if (exp < MAX_EXPERT_ID) pending[exp] += 1;
        }
        uint32_t max_pending = 0;
        uint32_t hot = UINT32_MAX;
        for (uint32_t e = 0; e < MAX_EXPERT_ID; e++) {
            if (pending[e] > max_pending) {
                max_pending = pending[e];
                hot = e;
            }
        }
        s_found        = (max_pending >= d_config.rt_cfg->hotspot_sb_threshold);
        *s_hot_expert  = hot;
    }
    __syncthreads();
    return s_found;
}

__device__ void HelpRequesterPoster(uint32_t hot_expert)
{
    // the assembly of Request Poster logic. This function only handles posting help requests
    // to the tail of the HelpRequestQueue.
    //
    // CAS on own HRQ tail to reserve a slot, then writes fields and sets HR_PENDING.

    const ThreadLayout t = LinearThreadLayout();
    if (t.linear_id != 0) return;

    // Find expert matrix pointer FIRST — bail if expert is not in local (home) map.
    float* mat = nullptr;
    ExpertMapLocal* eml = d_config.local_eml;
    for (int i = 0; i < (int)N_LOCAL_EXPERT_PER_DEVICE; i++) {
        if (eml->ids[i] == hot_expert) {
            mat = eml->matrices + eml->offsets[i];
            break;
        }
    }
    if (mat == nullptr) return;   // not a home expert; do not post

    HelpRequestQueue* hrq = d_config.peer_hrq[d_config.self_device_id];

    // Check capacity
    uint32_t head = hrq->head.load(cuda::memory_order_acquire);
    uint32_t tail = hrq->tail.load(cuda::memory_order_acquire);
    if (tail - head >= HR_QUEUE_CAPACITY) { return; }

    // CAS to reserve slot
    uint32_t reserved = tail;
    if (!hrq->tail.compare_exchange_strong(reserved, tail + 1,
            cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
        return;
    }
    uint32_t slot = reserved % HR_QUEUE_CAPACITY;
    HelpRequest& req = hrq->slots[slot];

    req.matrix              = mat;
    req.expert_id           = hot_expert;
    req.requester_device_id = d_config.self_device_id;
    req.provider_device_id  = UINT32_MAX;
    req.grant_slot_idx      = UINT32_MAX;
    req.swap_slot_idx       = UINT32_MAX;
    __threadfence_system();
    req.status.store(HR_PENDING, cuda::memory_order_release);

    hrq->count.fetch_add(1u, cuda::memory_order_release);
    printf("[HelpRequester gpu%u] posted HR_PENDING for expert %u in slot %u\n",
        d_config.self_device_id, hot_expert, slot);
}


__device__ void HelpGrantPermitter()
{
    // after posting help request, the requester needs to wait for the provider to CAS the
    // request and post a help grant. This function checks each HR_CLAIMED slot in own HRQ,
    // reads grant_slot_idx from the request, polls the provider's HelpGrantList via P2P,
    // and CAS HG_PENDING -> HG_GRANTED to confirm. If HG_ABORTED, marks request HR_STALED.

    const ThreadLayout t = LinearThreadLayout();
    if (t.linear_id != 0) return;

    HelpRequestQueue* hrq = d_config.peer_hrq[d_config.self_device_id];
    uint32_t head = hrq->head.load(cuda::memory_order_acquire);
    uint32_t tail = hrq->tail.load(cuda::memory_order_acquire);

    for (uint32_t s = head; s != tail; s++) {
        uint32_t slot = s % HR_QUEUE_CAPACITY;
        HelpRequest& req = hrq->slots[slot];
        HelpRequestStatus status = req.status.load(cuda::memory_order_acquire);

        if (status != HR_CLAIMED) continue;

        uint32_t prov_dev   = req.provider_device_id;
        uint32_t grant_slot = req.grant_slot_idx;
        if (prov_dev >= (uint32_t)N_DEVICES || grant_slot >= GRANT_LIST_CAPACITY) continue;

        HelpGrant& grant = d_config.peer_hgl[prov_dev]->slots[grant_slot];
        HelpGrantStatus gs = grant.status.load(cuda::memory_order_acquire);

        if (gs == HG_PENDING) {
            HelpGrantStatus expected = HG_PENDING;
            if (grant.status.compare_exchange_strong(expected, HG_GRANTED,
                    cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
                req.status.store(HR_GRANTED, cuda::memory_order_release);
            }
        }
        // HG_ABORTED is handled by the provider's HelpGrantTracker, which will
        // P2P-write HR_CANCELED directly — no action needed here.
    }
}


// ======================================
// Help Request Tracker
// ======================================

__device__ void HelpRequestCleaner(uint32_t slot)
{
    // Cleans a CANCELED/STALED/FULFILLED request slot.
    // slot: raw queue index (before modulo) passed in by the caller.

    const ThreadLayout t = LinearThreadLayout();
    if (t.linear_id != 0) return;

    HelpRequestQueue* hrq = d_config.peer_hrq[d_config.self_device_id];
    HelpRequest& req = hrq->slots[slot % HR_QUEUE_CAPACITY];
    req.status.store(HR_EMPTY, cuda::memory_order_release);
    hrq->count.fetch_sub(1u, cuda::memory_order_release);
    hrq->head.fetch_add(1u, cuda::memory_order_release);
}


__device__ void TrackHelpRequest()
{
    // Full requester-side state machine for all HRQ slots.
    // Runs thread-0 only; cannot call HotSpotIdentifier (uses __syncthreads).
    // Hotspot check in HR_FULFILLED is inlined as a thread-0-only scoreboard scan.
    //
    // HR_CANCELED is always written by the provider via P2P — covers both retraction
    // (HG_REVOKED) and abort (HG_ABORTED) paths. Requester only reads and cleans on it.

    const ThreadLayout t = LinearThreadLayout();
    if (t.linear_id != 0) return;

    HelpRequestQueue* hrq = d_config.peer_hrq[d_config.self_device_id];
    uint32_t head = hrq->head.load(cuda::memory_order_acquire);
    uint32_t tail = hrq->tail.load(cuda::memory_order_acquire);

    // Pre-pass: count active providers per expert so the revocation threshold
    // can scale down proportionally, preventing oscillation when multiple helpers
    // are simultaneously active for the same expert.
    uint32_t n_active_providers[MAX_EXPERT_ID] = {};
    for (uint32_t s2 = head; s2 != tail; s2++) {
        HelpRequest& r2 = hrq->slots[s2 % HR_QUEUE_CAPACITY];
        if (r2.status.load(cuda::memory_order_acquire) == HR_FULFILLED
                && r2.expert_id < (uint32_t)MAX_EXPERT_ID) {
            n_active_providers[r2.expert_id]++;
        }
    }

    for (uint32_t s = head; s != tail; s++) {
        uint32_t slot = s % HR_QUEUE_CAPACITY;
        HelpRequest& req = hrq->slots[slot];
        HelpRequestStatus status = req.status.load(cuda::memory_order_acquire);

        switch (status) {
        case HR_PENDING:
            // Nothing to do yet; provider will CAS to HR_CLAIMED
            break;

        case HR_CLAIMED:
            // Provider filled provider_device_id and grant_slot_idx; permit the grant
            HelpGrantPermitter();
            break;

        case HR_GRANTED:
            // Provider is transferring weights; wait for HR_FULFILLED (set by provider)
            break;

        case HR_FULFILLED: {
            // Provider is actively sharing workload.
            // Thread-0-only scoreboard scan (no __syncthreads) to check if hotspot persists.
            uint32_t pending[MAX_EXPERT_ID] = {};
            for (size_t i = 0; i < d_config.ti_size; i++) {
                TokenInBuffer* ti = d_config.ti[i];
                BufferStatus st = ti->status.load(cuda::memory_order_acquire);
                if (st != B_READY && st != B_INUSE) continue;
                uint32_t exp = ti->expert;
                if (exp < MAX_EXPERT_ID) pending[exp] += 1;
            }
            uint32_t np  = n_active_providers[req.expert_id];
            if (np == 0) np = 1;
            uint32_t raw = d_config.rt_cfg->hotspot_sb_threshold / (np + 1);
            // Clamp to minimum 1: pending < 1 fires only when pending == 0
            // (truly idle), so no provider can stay permanently sticky.
            uint32_t revoke_threshold = (raw > 0u) ? raw - 1u : 0u;
            if (revoke_threshold < 1u) revoke_threshold = 1u;
            if (pending[req.expert_id] < revoke_threshold) {
                // Hotspot gone: flip provider's grant HG_ACTIVE -> HG_REVOKED.
                // HelpGrantTracker will clear router map, drain jobs,
                // P2P-write HR_CANCELED here, then clean its grant slot.
                uint32_t prov_dev   = req.provider_device_id;
                uint32_t grant_slot = req.grant_slot_idx;
                // Guard: provider hasn't written back-pointers yet (or stale sentinel); retry next cycle.
                if (prov_dev >= (uint32_t)N_DEVICES || grant_slot >= GRANT_LIST_CAPACITY) break;
                HelpGrant& grant = d_config.peer_hgl[prov_dev]->slots[grant_slot];
                HelpGrantStatus expected = HG_ACTIVE;
                grant.status.compare_exchange_strong(expected, HG_REVOKED,
                    cuda::memory_order_acq_rel, cuda::memory_order_acquire);
                req.status.store(HR_STALED, cuda::memory_order_release);
            }
            // else: hotspot still active — provider keeps helping, do nothing
            break;
        }

        case HR_STALED:
            // Retraction signaled. Wait for provider to P2P-write HR_CANCELED after draining.
            break;

        case HR_CANCELED:
            // Provider confirmed full retraction (covers both HG_REVOKED and HG_ABORTED paths).
            HelpRequestCleaner(s);
            break;

        default:
            break;
        }
    }
}


// ======================================
// Help Provider
// ======================================

__device__ bool SelfIdleChecker()
{
    // check if self is idle by looking at the scoreboard, if idle then seek for help requests
    // from other devices.

    const ThreadLayout t = LinearThreadLayout();
    __shared__ bool s_idle;

    if (t.linear_id == 0) {
        s_idle = true;
        for (size_t i = 0; i < d_config.ti_size; i++) {
            TokenInBuffer* ti = d_config.ti[i];
            BufferStatus st = ti->status.load(cuda::memory_order_acquire);
            if (st == B_READY || st == B_INUSE) { s_idle = false; break; }
        }
    }
    __syncthreads();
    return s_idle;
}


__device__ void HelpRequestSeeker(uint32_t* s_found_dev, uint32_t* s_found_slot,
                                   bool* s_request_found)
{
    // seek for available help requests from other devices' HelpRequestQueue.
    // since it would be multi-thread by device nature, use each thread to keep track of a device
    // there will be a minimum of 32 threads (GPU warp), and a maximum of 8 devices per node,
    // this would be sufficient.
    //
    // Thread (linear_id % N_DEVICES) scans that device's peer_hrq for HR_PENDING (skip self).
    // First found is written to shared vars owned by the caller; thread 0 reads after __syncthreads().

    const ThreadLayout t = LinearThreadLayout();

    if (t.linear_id == 0) {
        *s_found_dev     = UINT32_MAX;
        *s_found_slot    = UINT32_MAX;
        *s_request_found = false;
    }
    __syncthreads();

    uint32_t target_dev = (uint32_t)(t.linear_id % N_DEVICES);
    if (target_dev != d_config.self_device_id) {
        HelpRequestQueue* hrq = d_config.peer_hrq[target_dev];
        uint32_t head = hrq->head.load(cuda::memory_order_acquire);
        uint32_t tail = hrq->tail.load(cuda::memory_order_acquire);
        for (uint32_t s = head; s != tail; s++) {
            uint32_t slot = s % HR_QUEUE_CAPACITY;
            if (hrq->slots[slot].status.load(cuda::memory_order_acquire) == HR_PENDING) {
                // Use atomicCAS to ensure only one thread wins the write
                if (atomicCAS((unsigned int*)s_found_dev, UINT32_MAX, target_dev) == UINT32_MAX) {
                    *s_found_slot    = slot;
                    *s_request_found = true;
                }
                break;
            }
        }
    }
    __syncthreads();
}


__device__ void HelpGrantPoster(uint32_t found_dev, uint32_t found_slot, bool request_found)
{
    // CAS HR_PENDING -> HR_CLAIMED to win the request, allocate a swap slot and grant slot,
    // write back-pointers into the request, and publish HG_PENDING on own grant list.
    // Router map is updated later by HelpGrantTracker after P2P memcpy confirms SE_ACTIVE.

    if (!request_found) return;

    uint32_t req_dev  = found_dev;
    uint32_t req_slot = found_slot;
    HelpRequestQueue* hrq = d_config.peer_hrq[req_dev];
    HelpRequest& req = hrq->slots[req_slot];

    // Guard: reject if this provider already has an active or migrating swap slot
    // for the same expert — prevents a single provider from holding duplicate grants.
    uint32_t incoming_expert = req.expert_id;
    for (uint32_t i = 0; i < N_MAX_SWAP_EXPERT; i++) {
        SwapExpertStatus ss = d_config.local_sem->slots[i].status
                                  .load(cuda::memory_order_acquire);
        if ((ss == SE_MIGRATING || ss == SE_ACTIVE)
                && d_config.local_sem->slots[i].id == incoming_expert) {
            return;  // already providing this expert; reject duplicate
        }
    }

    // Step 1: CAS HR_PENDING -> HR_CLAIMED (bail if another provider won)
    HelpRequestStatus expected_hr = HR_PENDING;
    if (!req.status.compare_exchange_strong(expected_hr, HR_CLAIMED,
            cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
        return;
    }

    // Step 2: Find a free SwapExpertSlot (SE_EMPTY -> SE_MIGRATING)
    uint32_t swap_slot = UINT32_MAX;
    for (uint32_t i = 0; i < N_MAX_SWAP_EXPERT; i++) {
        SwapExpertStatus se_expected = SE_EMPTY;
        if (d_config.local_sem->slots[i].status.compare_exchange_strong(
                se_expected, SE_MIGRATING,
                cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
            d_config.local_sem->slots[i].id                  = req.expert_id;
            d_config.local_sem->slots[i].requester_device_id = req_dev;
            d_config.local_sem->slots[i].hr_slot_idx         = req_slot;
            d_config.local_sem->slots[i].offset              = (uint64_t)i * MATRIX_BYTES;
            swap_slot = i;
            break;
        }
    }
    if (swap_slot == UINT32_MAX) {
        // No swap slot available; revert request to HR_PENDING
        req.status.store(HR_PENDING, cuda::memory_order_release);
        return;
    }

    // Step 3: Find a free HelpGrant slot (scan for HG_EMPTY, do NOT set status yet).
    // HelpGrantPoster runs single-threaded (thread 0 only), so there is no concurrent
    // writer to local_hgl from this device; reading without a CAS is safe.
    uint32_t grant_slot = UINT32_MAX;
    for (uint32_t i = 0; i < GRANT_LIST_CAPACITY; i++) {
        if (d_config.local_hgl->slots[i].status.load(cuda::memory_order_acquire) == HG_EMPTY) {
            grant_slot = i;
            break;
        }
    }
    if (grant_slot == UINT32_MAX) {
        // No grant slot available; revert
        d_config.local_sem->slots[swap_slot].status.store(SE_EMPTY, cuda::memory_order_release);
        req.status.store(HR_PENDING, cuda::memory_order_release);
        return;
    }

    // Step 4: Fill back-pointers into the requester's HelpRequest slot.
    req.provider_device_id = d_config.self_device_id;
    req.grant_slot_idx     = grant_slot;
    req.swap_slot_idx      = swap_slot;

    // Step 5: Fill ALL HelpGrant fields before publishing HG_PENDING.
    // Ordering guarantee: any reader that observes HG_PENDING (via the release store below)
    // is guaranteed to see all field values — eliminating the race where HelpGrantPermitter
    // could CAS HG_PENDING→HG_GRANTED before hr_slot_idx/swap_slot_idx were written.
    HelpGrant& grant = d_config.local_hgl->slots[grant_slot];
    grant.expert_id            = req.expert_id;
    grant.provider_device_id   = d_config.self_device_id;
    grant.hr_slot_idx          = req_slot;
    grant.requester_device_id  = req_dev;
    grant.swap_slot_idx        = swap_slot;
    __threadfence_system();
    // Publish: HG_PENDING visible only after all fields are written.
    grant.status.store(HG_PENDING, cuda::memory_order_release);
    d_config.local_hgl->count.fetch_add(1u, cuda::memory_order_release);
    printf("[HelpProvider gpu%u] claimed expert %u from dev%u, grant_slot=%u swap_slot=%u\n",
        d_config.self_device_id, req.expert_id, req_dev, grant_slot, swap_slot);

    // NOTE: ExpertRouterMap is updated by HelpGrantTracker after the P2P memcpy confirms
    // SE_ACTIVE — updating it here (before weights land) would let the DataFeeder send tokens
    // to this device while FindExpertById still returns nullptr, dropping jobs and stalling buffers.
}



// ======================================
// Top-level daemon entry points
// ======================================

// Block 2: detects hotspot experts and posts new help requests.
// Runs a persistent loop; does NOT call TrackHelpRequest
// (that lives in its own block).
__device__ void HelpRequester()
{
    __shared__ uint32_t s_hot_expert;
    // Batch-completion counter: incremented each time any scoreboard transitions
    // in_use 1→0.  Used to pace re-requests after a helper becomes FULFILLED.
    __shared__ bool     s_sb_was_in_use[N_SCORE_BOARD]; // in_use state from previous iteration
    __shared__ uint64_t s_sb_completions;               // monotonically increasing
    // Per-expert state for the FULFILLED cooldown (replaces fixed-time Guard C).
    __shared__ uint64_t s_fulfilled_at[MAX_EXPERT_ID];  // s_sb_completions when FULFILLED first seen
    __shared__ bool     s_was_fulfilled[MAX_EXPERT_ID]; // had FULFILLED slot last iteration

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

    while (ShouldRun()) {

        // HotSpotIdentifier uses __syncthreads internally; all threads must participate
        bool hotspot = HotSpotIdentifier(&s_hot_expert);

        if (t.linear_id == 0) {
            // Step A — unconditional every iteration: advance the batch-completion
            // counter by detecting in_use 1→0 transitions across all scoreboards.
            for (size_t i = 0; i < d_config.sb_size; i++) {
                bool now_in_use =
                    (d_config.sb[i]->in_use.load(cuda::memory_order_acquire) != 0);
                if (s_sb_was_in_use[i] && !now_in_use) s_sb_completions++;
                s_sb_was_in_use[i] = now_in_use;
            }

            if (hotspot) {
                // Guard A — swap-expert filter: don't request help for an expert this device
                // is already providing via a swap slot.  Zeroing the pending count inside
                // HotSpotIdentifier would wrongly promote a non-hotspot local expert.
                bool is_swap_expert = false;
                SwapExpertMap* sem = d_config.local_sem;
                for (int s = 0; s < (int)N_MAX_SWAP_EXPERT; s++) {
                    SwapExpertStatus ss = sem->slots[s].status.load(cuda::memory_order_acquire);
                    if ((ss == SE_MIGRATING || ss == SE_ACTIVE)
                            && sem->slots[s].id == s_hot_expert) {
                        is_swap_expert = true;
                        break;
                    }
                }

                if (!is_swap_expert) {
                    HelpRequestQueue* hrq = d_config.peer_hrq[d_config.self_device_id];
                    uint32_t head = hrq->head.load(cuda::memory_order_acquire);
                    uint32_t tail = hrq->tail.load(cuda::memory_order_acquire);

                    // Guard B (revised): block if any in-flight request for this expert is
                    // in a setup state (HR_PENDING / HR_CLAIMED / HR_GRANTED).
                    // HR_FULFILLED requests are handled separately via the batch cooldown.
                    bool setup_in_progress = false;
                    bool any_fulfilled     = false;
                    for (uint32_t s = head; s != tail; s++) {
                        HelpRequest& r = hrq->slots[s % HR_QUEUE_CAPACITY];
                        HelpRequestStatus rs =
                            r.status.load(cuda::memory_order_acquire);
                        if (r.expert_id != s_hot_expert) continue;
                        if (rs == HR_PENDING || rs == HR_CLAIMED || rs == HR_GRANTED) {
                            setup_in_progress = true; break;
                        }
                        if (rs == HR_FULFILLED) any_fulfilled = true;
                    }

                    // Step B — detect first FULFILLED transition for this expert to
                    // start the cooldown clock (must come AFTER the HRQ scan above).
                    if (any_fulfilled && !s_was_fulfilled[s_hot_expert]) {
                        s_fulfilled_at[s_hot_expert] = s_sb_completions;
                    }
                    s_was_fulfilled[s_hot_expert] = any_fulfilled;

                    // Guard C (revised): block until BATCHES_BEFORE_NEW_HELPER
                    // scoreboard completions have elapsed since the last helper became
                    // FULFILLED.  Cooldown starts from FULFILLED, not from post time.
                    static constexpr uint64_t BATCHES_BEFORE_NEW_HELPER = 3;
                    bool fulfilled_cooldown = any_fulfilled &&
                        (s_sb_completions - s_fulfilled_at[s_hot_expert]
                            < BATCHES_BEFORE_NEW_HELPER);

                    if (!setup_in_progress && !fulfilled_cooldown) {
                        // Reset so next FULFILLED detection starts a fresh cooldown
                        s_was_fulfilled[s_hot_expert] = false;
                        HelpRequesterPoster(s_hot_expert);
                    }
                }
            }
        }
        __syncthreads();

        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
}


// Block 3: continuously advances the request state machine for all outstanding requests.
// Runs independently from HelpRequester so tracking is never gated behind hotspot
// detection, and the queue drains continuously.
__device__ void HelpRequestTracker()
{
    const ThreadLayout t = LinearThreadLayout();

    while (ShouldRun()) {
        if (t.linear_id == 0) {
            TrackHelpRequest();  // non-blocking single-pass scan
        }
        __syncthreads();

        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
}


// Block 4: when idle, seeks pending help requests from peers and posts grants.
// Non-blocking each pass; does NOT call HelpGrantTracker
// (HelpGrantTracker lives in its own block so blocking waits don't stall seeking).
__device__ void HelpProvider()
{
    __shared__ uint32_t s_found_dev;
    __shared__ uint32_t s_found_slot;
    __shared__ bool     s_request_found;

    const ThreadLayout t = LinearThreadLayout();

    while (ShouldRun()) {

        // SelfIdleChecker uses __syncthreads; all threads participate
        bool idle = SelfIdleChecker();

        if (idle) {
            // HelpRequestSeeker: all threads scan in parallel, ends with __syncthreads
            HelpRequestSeeker(&s_found_dev, &s_found_slot, &s_request_found);

            if (t.linear_id == 0) {
                HelpGrantPoster(s_found_dev, s_found_slot, s_request_found);
            }
        }
        __syncthreads();

        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
}


// ======================================
// HelpGrantTracker helpers
// ======================================

__device__ void JobDrainer(uint32_t swap_slot)
{
    while (ShouldRun() &&
           d_config.local_sem->slots[swap_slot].n_act_job
               .load(cuda::memory_order_acquire) > 0) {
        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
}

__device__ void SwapStateActivator(HelpGrant& grant, HelpRequest& req, uint32_t swap_slot)
{
    // Only after confirmed memcpy: activate swap slot, advertise in router map, then
    // fulfil the request. Updating the map here (not in HelpGrantPoster) ensures the
    // DataFeeder only routes tokens here after FindExpertById will actually succeed.
    d_config.local_sem->slots[swap_slot].status.store(SE_ACTIVE,
        cuda::memory_order_release);
    d_config.router_map->expert_to_devices[grant.expert_id]
                                          [d_config.self_device_id] = 1u;
    __threadfence_system();
    printf("[HelpGrantTracker gpu%u] memcpy done for expert %u,"
        " router map updated, setting HR_FULFILLED\n",
        d_config.self_device_id, grant.expert_id);
    req.status.store(HR_FULFILLED, cuda::memory_order_release);
    // Transition grant to HG_ACTIVE: slot stays alive until the requester signals
    // retraction (HG_ACTIVE -> HG_REVOKED CAS). Do NOT clean or decrement count yet.
    grant.status.store(HG_ACTIVE, cuda::memory_order_release);
}

__device__ void TriggerHostMemcpy(HelpGrant& grant, HelpRequest& req,
                                   uint32_t req_dev, uint32_t swap_slot)
{
    float* src_ptr = req.matrix;
    float* dst_ptr = (float*)((char*)d_config.local_sem->matrices
                              + swap_slot * MATRIX_BYTES);

    uint32_t hmq_tail = d_config.local_hmq->tail.load(cuda::memory_order_acquire);
    uint32_t hmq_head = d_config.local_hmq->head.load(cuda::memory_order_acquire);
    if (hmq_tail - hmq_head >= HOST_MEMCPY_QUEUE_CAPACITY) return;

    uint32_t reserved = hmq_tail;
    if (!d_config.local_hmq->tail.compare_exchange_strong(reserved, hmq_tail + 1,
            cuda::memory_order_acq_rel, cuda::memory_order_acquire)) return;

    uint32_t hmq_slot = reserved % HOST_MEMCPY_QUEUE_CAPACITY;
    HostMemcpyInstruction& instr = d_config.local_hmq->slots[hmq_slot];
    instr.src           = src_ptr;
    instr.dst           = dst_ptr;
    instr.size          = MATRIX_BYTES;
    instr.src_gpu       = d_config.peer_gpu_ids[req_dev];
    instr.dst_gpu       = d_config.self_physical_gpu_id;
    instr.swap_slot_idx = swap_slot;
    instr.done.store(0u, cuda::memory_order_relaxed);
    __threadfence_system();
    d_config.local_hmq->count.fetch_add(1u, cuda::memory_order_release);

    // Blocking wait: host signals done after cudaStreamSynchronize.
    // Check ShouldRun() so shutdown doesn't leave this block stuck when the
    // MemcpyMonitor host thread has already exited.
    while (ShouldRun() && instr.done.load(cuda::memory_order_acquire) == 0) {
        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
    if (!ShouldRun()) return;  // early exit: skip HMQ bookkeeping and state advance

    d_config.local_hmq->head.fetch_add(1u, cuda::memory_order_release);
    d_config.local_hmq->count.fetch_sub(1u, cuda::memory_order_release);

    SwapStateActivator(grant, req, swap_slot);
}

__device__ void HelpAbortHandler(HelpGrant& grant, HelpRequest& req, uint32_t swap_slot)
{
    // Provider aborted before memcpy; no router map entry was made.
    // Notify requester so TrackHelpRequest can clean the slot uniformly.
    d_config.local_sem->slots[swap_slot].status.store(SE_EMPTY,
        cuda::memory_order_release);
    req.status.store(HR_CANCELED, cuda::memory_order_release);
    __threadfence_system();
    grant.status.store(HG_EMPTY, cuda::memory_order_release);
    d_config.local_hgl->count.fetch_sub(1u, cuda::memory_order_release);
}

// Thread-0-only scoreboard scan. Returns true if this device has pending jobs.
// No __syncthreads or shared memory — safe to call from within the HelpGrantTracker scan.
__device__ bool IsProviderBusy()
{
    for (size_t i = 0; i < d_config.sb_size; i++) {
        ScoreBoard* sb = d_config.sb[i];
        if (sb->in_use.load(cuda::memory_order_acquire) == 0) continue;
        uint32_t exp = sb->n_jobs_expected.load(cuda::memory_order_relaxed);
        uint32_t fin = sb->n_jobs_finished.load(cuda::memory_order_relaxed);
        if (exp > fin) return true;
    }
    return false;
}


// Block 5: scans ALL local grant slots each iteration and handles confirmations / cleanup.
// Blocking waits (host memcpy done, active-job drain) are safe here because this block
// is dedicated to tracking and does not hold back the provider seeker.
__device__ void HelpGrantTracker()
{
    const ThreadLayout t = LinearThreadLayout();

    __shared__ uint32_t s_idle_iters[GRANT_LIST_CAPACITY];
    if (t.linear_id == 0) {
        for (uint32_t i = 0; i < GRANT_LIST_CAPACITY; i++) s_idle_iters[i] = 0;
    }
    __syncthreads();

    while (ShouldRun()) {

        if (t.linear_id == 0) {
            for (uint32_t i = 0; i < GRANT_LIST_CAPACITY; i++) {
                HelpGrant& grant = d_config.local_hgl->slots[i];
                HelpGrantStatus gs = grant.status.load(cuda::memory_order_acquire);
                if (gs == HG_EMPTY) continue;

                uint32_t req_dev   = grant.requester_device_id;
                uint32_t req_slot  = grant.hr_slot_idx;
                uint32_t swap_slot = grant.swap_slot_idx;

                // Guard: skip if grant fields are not yet visible (stale from prior slot
                // reuse or cross-device coherence lag). Will be valid next scan iteration.
                if (req_dev  >= (uint32_t)N_DEVICES
                        || req_slot  >= HR_QUEUE_CAPACITY
                        || swap_slot >= N_MAX_SWAP_EXPERT) continue;

                HelpRequest& req = d_config.peer_hrq[req_dev]->slots[req_slot];

                if (gs == HG_ACTIVE) {
                    // Provider-initiated idle retraction: if no job has landed on this
                    // swap slot for PROVIDER_IDLE_RETRACT_ITERS cycles, self-revoke so
                    // the requester is not the only retraction path.
                    SwapExpertSlot& slot = d_config.local_sem->slots[swap_slot];
                    if (slot.n_act_job.load(cuda::memory_order_acquire) == 0) {
                        s_idle_iters[i]++;
                    } else {
                        s_idle_iters[i] = 0;
                    }
                    if (s_idle_iters[i] >= d_config.rt_cfg->provider_idle_retract_iters) {
                        HelpGrantStatus expected = HG_ACTIVE;
                        if (grant.status.compare_exchange_strong(expected, HG_REVOKED,
                                cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
                            s_idle_iters[i] = 0;
                        }
                    }
                    continue;
                } else if (gs == HG_PENDING) {
                    // Requester hasn't confirmed yet; abort if we're no longer idle.
                    // Race with requester's CAS(HG_PENDING→HG_GRANTED) is safe: only one wins.
                    if (IsProviderBusy()) {
                        HelpGrantStatus expected = HG_PENDING;
                        grant.status.compare_exchange_strong(expected, HG_ABORTED,
                            cuda::memory_order_acq_rel, cuda::memory_order_acquire);
                        // HelpAbortHandler will run on the next iteration when gs == HG_ABORTED
                    }
                    // else: still idle — wait for requester to confirm
                } else if (gs == HG_GRANTED) {
                    // Gate memcpy on idle check; abort before the blocking wait if busy.
                    if (IsProviderBusy()) {
                        HelpGrantStatus expected = HG_GRANTED;
                        grant.status.compare_exchange_strong(expected, HG_ABORTED,
                            cuda::memory_order_acq_rel, cuda::memory_order_acquire);
                    } else {
                        TriggerHostMemcpy(grant, req, req_dev, swap_slot);
                    }
                } else if (gs == HG_ABORTED) {
                    HelpAbortHandler(grant, req, swap_slot);
                } else if (gs == HG_REVOKED) {
                    // Step 1: clear router map — DataFeeder stops routing new tokens here.
                    d_config.router_map->expert_to_devices[grant.expert_id]
                                                          [d_config.self_device_id] = 0u;
                    __threadfence_system();
                    // Step 2: signal host DrainTokenQueue to flush any tokens for this expert
                    // that are already queued but haven't reached TokenInBuffer yet.
                    // Without this, DrainTokenQueue could fill a TokenInBuffer slot after
                    // JobDrainer returns and the swap weight buffer is freed.
                    d_config.drain_sig->expert_drain[grant.expert_id]
                        .store(1u, cuda::memory_order_release);
                    __threadfence_system();
                    // Step 3: wait for host ACK — guarantees no further tokens for this expert
                    // will be placed into TokenInBuffer before we release the swap weights.
                    // Check ShouldRun() so shutdown doesn't deadlock when DrainTokenQueue
                    // host thread has already been joined and will never write the ACK.
                    while (ShouldRun() &&
                           d_config.drain_sig->expert_drain[grant.expert_id]
                               .load(cuda::memory_order_acquire) != 2u) {
                        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                    }
                    if (!ShouldRun()) break;  // skip remaining retraction steps; shutting down
                    // Step 4: drain active GPU jobs (safe: map cleared + host acked).
                    JobDrainer(swap_slot);
                    // Step 5: notify requester — P2P write HR_CANCELED so TrackHelpRequest
                    // can clean the HRQ slot. Must happen before grant slot is torn down.
                    req.status.store(HR_CANCELED, cuda::memory_order_release);
                    __threadfence_system();
                    // Step 6: free swap slot and clean grant.
                    d_config.local_sem->slots[swap_slot].status.store(SE_STALE,
                        cuda::memory_order_release);
                    d_config.local_sem->slots[swap_slot].status.store(SE_EMPTY,
                        cuda::memory_order_release);
                    // Step 7: reset drain signal before releasing the grant, so a future
                    // swap of the same expert sees a clean state.
                    d_config.drain_sig->expert_drain[grant.expert_id]
                        .store(0u, cuda::memory_order_release);
                    __threadfence_system();
                    grant.status.store(HG_EMPTY, cuda::memory_order_release);
                    d_config.local_hgl->count.fetch_sub(1u, cuda::memory_order_release);
                }
            }
        }
        __syncthreads();

        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
}
