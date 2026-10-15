#include "core/device_side/daemon/coordinate_daemons.cuh"
#include "tapid/coordination.cuh"   // REGISTER_COORD_* macros (SDK dogfood registration below)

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

// Step 2 — install a flat pc-program. Validate + unroll via the shared authority (same rules
// as the host fail-fast + Gate A1), then publish steps[] + reserve_peak[] under the SAME seqlock
// as ApplySetPipeline. The exact work-pool free counter replaces the old scalar permit path.
__device__ HostCommandResult ApplySetProgram(const SetProgramPayload& payload)
{
    PipelineProgram* program = d_config.program;
    if (program == nullptr) return HostCommandResult::InvalidPayload;

    // Validate + unroll BEFORE the write window — the live program is untouched on rejection.
    // ProgramUnroll is ~6 KB; it lives in this single decoder thread's local memory.
    ProgramUnroll unroll;
    // Issue #187: the host published this install's ParallelPlan into the device
    // mailbox before sending the command (the payload itself is size-pinned).
    const tapid::ps::ParallelPlan plan = tapid::ps::LoadPlan(&tapid::ps::g_plan_mailbox);
    HostCommandResult vr = ValidateAndUnrollProgram(payload, unroll, d_config.work_slabs, &plan);
    if (vr != HostCommandResult::Ok) return vr;

    // Seqlock writer (mirror ApplySetPipeline): odd → fence → write → fence → even.
    uint32_t version = program->version.load(cuda::memory_order_acquire);
    if (version & 1u) version++;
    program->version.store(version + 1u, cuda::memory_order_release);
    __threadfence_system();

    program->entry_pc = unroll.entry_pc;
    program->n_steps  = unroll.n_steps;
    tapid::ps::g_plan_installed = plan;   // readers see it with the new program version
    tapid::ps::ResetEntryAdmission();     // old program drained: feed_seq / in-flight restart
    for (uint32_t i = 0; i < unroll.n_steps; i++) {
        program->steps[i] = unroll.staging[i];
        program->reserve_peak[i] = unroll.reserve_peak[i];
    }
    for (uint32_t i = unroll.n_steps; i < MAX_PROGRAM_STEPS; i++) {
        program->steps[i] = Step{};
        program->reserve_peak[i] = 0u;
    }

    __threadfence_system();
    program->version.store(version + 2u, cuda::memory_order_release);

    if (d_config.work_pool_free != nullptr) {
        d_config.work_pool_free->store((uint32_t)d_config.work_slabs, cuda::memory_order_release);
    }
    return HostCommandResult::Ok;
}

__device__ HostCommandResult ApplyUpdateConfig(const UpdateConfigPayload& payload)
{
    RuntimeConfig* rc = d_config.rt_cfg;
    if (rc == nullptr) return HostCommandResult::InvalidPayload;
    // Step 2: per-field validation. The old blanket `value == 0 → Invalid` would reject
    // SchedMode::T (== 0), the default mode; positive-only numeric knobs keep their guard
    // inside their own case.
    switch (payload.field) {
        case ConfigField::HotspotSbThreshold:
            if (payload.value == 0u) return HostCommandResult::InvalidPayload;
            rc->hotspot_sb_threshold = payload.value; break;
        case ConfigField::NanosleepPollDelayNs:
            if (payload.value == 0u) return HostCommandResult::InvalidPayload;
            rc->nanosleep_poll_delay_ns = payload.value; break;
        case ConfigField::NanosleepSlotWaitNs:
            if (payload.value == 0u) return HostCommandResult::InvalidPayload;
            rc->nanosleep_slot_wait_ns = payload.value; break;
        case ConfigField::NanosleepPollMaxNs:
            // No zero guard and no >= poll-delay guard: a ceiling at or below the base
            // delay is the documented way to disable backoff for an A/B run (#130).
            rc->nanosleep_poll_max_ns = payload.value; break;
        case ConfigField::ProviderIdleRetractIters:
            if (payload.value == 0u) return HostCommandResult::InvalidPayload;
            rc->provider_idle_retract_iters = payload.value; break;
        case ConfigField::OmniRetryLimit:
            if (payload.value == 0u) return HostCommandResult::InvalidPayload;
            rc->omni_retry_limit = payload.value; break;
        case ConfigField::SchedMode:
            if (payload.value > 2u) return HostCommandResult::InvalidPayload;  // {0=T,1=L,2=P}
            rc->sched_mode = (SchedMode)payload.value; break;
        case ConfigField::CoordDaemonPassMaxSteps:
            rc->coord_daemon_pass_max_steps = payload.value; break;
        case ConfigField::CoordGrantAuditBudget:
            rc->coord_grant_audit_budget = payload.value; break;
        case ConfigField::CoordRequestAuditBudget:
            rc->coord_request_audit_budget = payload.value; break;
        case ConfigField::ExpertShareActiveBalance:
            if (payload.value > 1u) return HostCommandResult::InvalidPayload;
            rc->expert_share_active_balance = payload.value; break;
        default:
            return HostCommandResult::InvalidPayload;
    }
    __threadfence();
    return HostCommandResult::Ok;
}

__device__ HostCommandResult ApplyEnableCoord(const EnableCoordPayload& payload)
{
    if (payload.slot >= MAX_ENABLED_COORDS) return HostCommandResult::InvalidPayload;
    if (payload.urgency_layer >= COORD_URGENCY_LEVELS) return HostCommandResult::InvalidPayload;
    uint32_t cond = (uint32_t)payload.condition;
    uint32_t type = (uint32_t)payload.raises;
    if (cond >= MAX_CONDITION_TYPE || type >= MAX_COORD_TYPE) return HostCommandResult::InvalidPayload;
    if (g_coord_trigger_available[cond] == 0u ||
        g_request_op_available[type] == 0u ||
        g_grant_op_available[type] == 0u ||
        g_coord_proto_available[type] == 0u) {
        return HostCommandResult::InvalidPayload;
    }

    EnabledCoordEntry& e = g_coord_trigger_control.entries[payload.slot];
    e.condition = payload.condition;
    e.raises = payload.raises;
    e.urgency_layer = payload.urgency_layer;
    e.param_slot = payload.param_slot;
    e.generation++;
    __threadfence_system();
    e.enabled = 1u;

    CoordLayerIndex& idx = g_coord_trigger_control.enabled_by_layer[payload.urgency_layer];
    bool present = false;
    for (uint16_t i = 0; i < idx.count && i < MAX_ENABLED_COORDS; i++) {
        if (idx.entries[i] == payload.slot) present = true;
    }
    if (!present && idx.count < MAX_ENABLED_COORDS) {
        idx.entries[idx.count++] = payload.slot;
    }
    return HostCommandResult::Ok;
}

__device__ HostCommandResult ApplyDisableCoord(const DisableCoordPayload& payload)
{
    if (payload.slot >= MAX_ENABLED_COORDS) return HostCommandResult::InvalidPayload;
    EnabledCoordEntry& e = g_coord_trigger_control.entries[payload.slot];
    e.enabled = 0u;
    e.generation++;
    __threadfence_system();
    return HostCommandResult::Ok;
}

__device__ HostCommandResult ApplyUpdateCoordParams(const UpdateCoordParamsPayload& payload)
{
    if (payload.slot >= MAX_ENABLED_COORDS) return HostCommandResult::InvalidPayload;
    EnabledCoordEntry& e = g_coord_trigger_control.entries[payload.slot];
    e.param_slot = payload.param_slot;
    e.generation++;
    if (payload.value != 0u && d_config.rt_cfg != nullptr) {
        d_config.rt_cfg->hotspot_sb_threshold = payload.value;
    }
    __threadfence_system();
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
    case HostCommandType::SetProgram:
        return ApplySetProgram(*reinterpret_cast<const SetProgramPayload*>(cmd.payload));
    case HostCommandType::EnableCoord:
        return ApplyEnableCoord(*reinterpret_cast<const EnableCoordPayload*>(cmd.payload));
    case HostCommandType::DisableCoord:
        return ApplyDisableCoord(*reinterpret_cast<const DisableCoordPayload*>(cmd.payload));
    case HostCommandType::UpdateCoordParams:
        return ApplyUpdateCoordParams(*reinterpret_cast<const UpdateCoordParamsPayload*>(cmd.payload));
    default:
        return HostCommandResult::InvalidType;
    }
}

__device__ void HostCommandDecoder()
{
    const ThreadLayout t = LinearThreadLayout();

    __shared__ bool s_round_active;      // #134: any command decoded this round
    uint32_t backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
    uint32_t backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
    PollBackoff backoff = MakePollBackoff(backoff_base_ns);

    while (ShouldRun()) {
        if (t.linear_id == 0) s_round_active = false;
        __syncthreads();
        if (t.linear_id == 0 && d_config.hcq != nullptr &&
            (d_config.pipeline != nullptr || d_config.program != nullptr)) {
            for (uint32_t i = 0; i < CMD_QUEUE_DEPTH; i++) {
                HostCommand& cmd = d_config.hcq->slots[i];
                if (cmd.ready.load(cuda::memory_order_acquire) != 1u) {
                    continue;
                }
                HostCommandResult result = DecodeHostCommand(cmd);
                cmd.result = result;
                __threadfence_system();
                cmd.ready.store(2u, cuda::memory_order_release);
                s_round_active = true;
            }
        }
        __syncthreads();
        backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
        backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
        PollBackoffSleep(backoff, !s_round_active, backoff_base_ns, backoff_max_ns,
                         NANOSLEEP_POLL_GROWTH);
    }
}


// ======================================
// Shared-memory layout for coordinator blocks
//
// Both CoordRequester (block 2) and CoordProvider (block 4) use
// __shared__ variables to communicate between thread 0 (which drives logic)
// and all threads (which participate in CoordRequestSeeker).
// ======================================


// ======================================
// Coord Request Poster
// ======================================

__device__ bool HotSpotIdentifier(uint32_t* s_hot_expert)
{
    // Should decide based on the occupancy of scoreboards instead of jobqueue length.
    // JobQueue length is largely decided by JobIssuer efficiency and the nature of Worker;
    // the latter could be an important component for async pipelines, but is unrelated to
    // "inter-device" imbalance -- we should not trigger on this.
    //
    // Scan all active scoreboards. Sum (n_jobs_expected - n_jobs_finished) per expert.
    // MAX_EXPERT_ID = 256 (Qwen3.6), so a 1 KiB stack array is fine.

    __shared__ bool s_found;
    const ThreadLayout t = LinearThreadLayout();

    if (t.linear_id == 0) {
        uint32_t pending[MAX_EXPERT_ID] = {};
        for (size_t i = 0; i < d_config.term_in_size; i++) {
            DataBlock* ti = d_config.term_in[i];
            // Issue #162: read the HBM mirror instead of the host-mapped word.
            // Device claims write the mirror too, so it tracks device-driven
            // transitions without staleness regression. A stale mirror just
            // skews this heuristic scan by one round.
            BufferStatus st = (d_config.term_in_hint != nullptr)
                ? (BufferStatus)d_config.term_in_hint[i].load(cuda::memory_order_acquire)
                : ti->status.load(cuda::memory_order_acquire);
            if (st != B_READY && st != B_INUSE) continue;
            uint32_t exp = ti->expert_id;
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

__device__ bool IsProviderBusy();

// Issue #236: opt-in demand-aware ExpertShare. Telemetry counts admitted rows
// through output collection, so terminal gaps do not falsely expire queued work.
__device__ bool ActiveExpertBalance()
{
    return d_config.rt_cfg->expert_share_active_balance != 0u &&
        d_config.drain_sig->active_balance.load(cuda::memory_order_acquire) != 0u;
}

__device__ bool TrackedExpertDemand(const CoordRequest& req)
{
    return req.type == CoordType::ExpertShare && ActiveExpertBalance() &&
        req.requester_device_id < d_config.active_device_count &&
        req.expert_id < MAX_EXPERT_ID &&
        d_config.peer_drain_sig[req.requester_device_id]->active_balance.load(
            cuda::memory_order_acquire) != 0u;
}

__device__ uint32_t SourceExpertRows(const CoordRequest& req)
{
    // The seeker observes without owning the request cell. Snapshot and validate
    // indices locally; the winner repeats admission after its CAS claim.
    const uint32_t source = req.requester_device_id;
    const uint32_t expert = req.expert_id;
    if (source >= d_config.active_device_count || expert >= MAX_EXPERT_ID) return 0u;
    return d_config.peer_drain_sig[source]->expert_rows[expert]
        .load(cuda::memory_order_acquire);
}

__device__ uint32_t ActiveAdmissionRows(const CoordRequest& req)
{
    const uint32_t source_id = req.requester_device_id;
    if (source_id >= d_config.active_device_count) return 0u;
    const uint32_t expert = SourceExpertRows(req);
    const uint32_t source = d_config.peer_drain_sig[source_id]->outstanding_rows
        .load(cuda::memory_order_acquire);
    uint64_t target = d_config.drain_sig->outstanding_rows.load(cuda::memory_order_acquire);
    // Provider is the single claim writer. Account for accepted incoming work
    // before subsequent claims, including an ACTIVE replica not yet used.
    for (uint32_t i = 0; i < GRANT_LIST_CAPACITY; ++i) {
        const CoordGrant& g = d_config.local_cgl->slots[i];
        const CoordGrantStatus st = g.status.load(cuda::memory_order_acquire);
        if (st == CG_PENDING || st == CG_GRANTED || st == CG_ACTIVE)
            target += g.reserved_rows;
    }
    if (source <= target) return 0u;
    const uint32_t budget = (uint32_t)((source - target) / 2u);
    return expert < budget ? expert : budget;
}

__device__ void CoordRequesterPoster(uint32_t hot_expert)
{
    // the assembly of Request Poster logic. This function only handles posting help requests
    // to the tail of the CoordRequestQueue.
    //
    // CAS on own HRQ tail to reserve a slot, then writes fields and sets CR_PENDING.

    const ThreadLayout t = LinearThreadLayout();
    if (t.linear_id != 0) return;

    // Find expert matrix pointer FIRST — bail if expert is not in local (home) map.
    // offsets[] are ELEMENTS, so the byte scale is explicit (issue #71). This site was missed
    // in the step-3 sweep: as float* arithmetic it looked like the others and read correctly
    // only because the scale happened to match the storage.
    void* mat = nullptr;
    ExpertMapLocal* eml = d_config.local_eml;
    for (int i = 0; i < (int)N_LOCAL_EXPERT_PER_DEVICE; i++) {
        if (eml->ids[i] == hot_expert) {
            mat = (char*)eml->matrices + (uint64_t)eml->offsets[i] * DTypeBytes(eml->dtype);
            break;
        }
    }
    if (mat == nullptr) return;   // not a home expert; do not post

    CoordRequestQueue* crq = d_config.peer_crq[d_config.self_device_id];

    // Check capacity
    uint32_t head = crq->head.load(cuda::memory_order_acquire);
    uint32_t tail = crq->tail.load(cuda::memory_order_acquire);
    if (tail - head >= CR_QUEUE_CAPACITY) { return; }

    // CAS to reserve slot
    uint32_t reserved = tail;
    if (!crq->tail.compare_exchange_strong(reserved, tail + 1,
            cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
        return;
    }
    uint32_t slot = reserved % CR_QUEUE_CAPACITY;
    CoordRequest& req = crq->slots[slot];

    req.payload.expert_share.matrix        = mat;
    req.payload.expert_share.element_size  = DTypeBytes(eml->dtype);
    req.expert_id           = hot_expert;
    req.requester_device_id = d_config.self_device_id;
    req.provider_device_id  = UINT32_MAX;
    req.grant_slot_idx      = UINT32_MAX;
    req.payload.expert_share.swap_slot_idx = UINT32_MAX;
    req.type                = CoordType::ExpertShare;
    req.generation++;
    // Account before publication: a peer may immediately cancel expired demand.
    crq->count.fetch_add(1u, cuda::memory_order_release);
    // ExpertShare publication point (fields still exclusively owned here).
    __threadfence_system();
    req.status.store(CR_PENDING, cuda::memory_order_release);
    printf("[CoordRequester gpu%u] posted CR_PENDING for expert %u in slot %u\n",
        d_config.self_device_id, hot_expert, slot);
}


#ifdef TAPID_TEST_COORD
// Test-only injection (thread-0): when the host sets rt_cfg->test_coord_inject, post exactly
// one CoordType::TestEcho request onto own queue, then reset the flag. This is the dummy's
// "condition" — it bypasses the ExpertShare hotspot detector so production requester logic is
// untouched. The request rides the same generic CAS protocol as every real CoordType.
__device__ void CoordTestInject()
{
    if (d_config.rt_cfg->test_coord_inject != 1u) return;

    CoordRequestQueue* crq = d_config.peer_crq[d_config.self_device_id];
    uint32_t head = crq->head.load(cuda::memory_order_acquire);
    uint32_t tail = crq->tail.load(cuda::memory_order_acquire);
    if (tail - head >= CR_QUEUE_CAPACITY) return;   // full; retry next iter (flag stays set)

    uint32_t reserved = tail;
    if (!crq->tail.compare_exchange_strong(reserved, tail + 1,
            cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
        return;
    }
    uint32_t slot = reserved % CR_QUEUE_CAPACITY;
    CoordRequest& req = crq->slots[slot];
    // The injected CoordType selects which SDK-authored test protocol drives the lifecycle
    // (TestEcho persistent, OneShotEcho one-shot, ...). All ride the same generic CAS path.
    uint32_t type_val = d_config.rt_cfg->test_coord_inject_type;
    CoordType inject_type = (type_val < MAX_COORD_TYPE) ? (CoordType)type_val : CoordType::TestEcho;
    req.payload.expert_share.matrix        = nullptr;   // test host action is a no-op; never dereferenced
    req.expert_id           = TEST_ECHO_EXPERT_ID;
    req.requester_device_id = d_config.self_device_id;
    req.provider_device_id  = UINT32_MAX;
    req.grant_slot_idx      = UINT32_MAX;
    req.payload.expert_share.swap_slot_idx = UINT32_MAX;
    req.type                = inject_type;
    req.user[0]             = d_config.rt_cfg->test_coord_cookie;   // deterministic payload cookie
    req.generation++;
    __threadfence_system();
    req.status.store(CR_PENDING, cuda::memory_order_release);
    crq->count.fetch_add(1u, cuda::memory_order_release);

    d_config.rt_cfg->test_coord_inject = 0u;   // post exactly one
    __threadfence_system();
    printf("[CoordRequester gpu%u] test coord type %u injected CR_PENDING in slot %u\n",
        d_config.self_device_id, (uint32_t)inject_type, slot);
}

// Test-only host-signal substrate probe (Case host-signal-and-aba). Thread-0; driven by
// rt_cfg->test_hs_go. Emits one signal via the substrate ABI, polls for done, checks the
// stale-generation guard, and writes results back. Exercises the D5.13 device→host path
// directly (both completion modes selectable by the emitted SignalId) without a coord request.
__device__ void CoordHostSignalProbe()
{
    if (d_config.rt_cfg->test_hs_go != 1u) return;
    uint32_t sid = d_config.rt_cfg->test_hs_signal_id;

    HostSignalRef ref = EmitHostSignal(sid, nullptr, 0u);
    bool emit_ok = (ref.cell != 0xFFFFu);
    uint32_t done = 0u, rearm = 0u, stale_done = 0u;

    if (emit_ok) {
        // Neutralize the cell's transport fields so a StreamOrdered DMA handler performs a safe
        // 0-byte peer copy — this probe tests the substrate handshake, not a real migration.
        HostSignalCell& cell = d_config.local_haq->slots[ref.cell];
        cell.src = nullptr; cell.dst = nullptr; cell.size = 0u;
        cell.src_gpu = d_config.self_physical_gpu_id;
        cell.dst_gpu = d_config.self_physical_gpu_id;
        cell.state.store(1u, cuda::memory_order_release);
        __threadfence_system();

        // Bounded poll; done = external input readiness (D5.11 amendment). Each yield-while-pending
        // is where the owner re-arms its own bit — counted here to prove the pending path runs.
        for (uint32_t i = 0; i < 2000u && ShouldRun(); i++) {
            if (HostSignalDone(ref)) { done = 1u; break; }
            rearm++;
            __nanosleep(100000u);   // 100us; independent of the slow test poll delay
        }
        // ABA guard: a ref with a mismatched generation must never read done, even though the
        // live cell reached state==2. Proves the per-cell generation check in HostSignalDone.
        HostSignalRef stale{ref.cell, ref.generation + 0x1000u};
        if (HostSignalDone(stale)) stale_done = 1u;

        // Reclaim the cell (same FIFO-safe discipline as the Grant daemon) so repeated probes
        // don't leak.
        if (done) ReclaimHostSignal(ref.cell);
    }

    d_config.rt_cfg->test_hs_emit_ok    = emit_ok ? 1u : 0u;
    d_config.rt_cfg->test_hs_done       = done;
    d_config.rt_cfg->test_hs_stale_done = stale_done;
    d_config.rt_cfg->test_hs_rearm      = rearm;
    __threadfence_system();
    d_config.rt_cfg->test_hs_result_ready = 1u;   // publish results before clearing the go flag
    d_config.rt_cfg->test_hs_go = 0u;
    __threadfence_system();
    printf("[CoordRequester gpu%u] host-signal probe sid=%u emit_ok=%u done=%u stale=%u rearm=%u\n",
        d_config.self_device_id, sid, emit_ok ? 1u : 0u, done, stale_done, rearm);
}

// Test-only host-signal FIFO-reclaim order probe (Case host-signal-order-reclaim). Thread-0;
// driven by rt_cfg->test_hso_go. Emits TWO cells on the same local HMQ (A older, B younger),
// waits both done, then reclaims OUT of ring order (B first) and records the head advance + count
// at each step. Directly exercises ReclaimHostSignal's contiguous-advance: reclaiming the younger
// cell must not move head while the older cell is still in flight, so the older slot stays reserved
// and a later emit cannot wrap/reuse it. A final third emit proves the ring recovers cleanly.
// Publish a probe cell (neutral 0-byte transport fields) so the ActionMonitor dispatches it.
__device__ void HsoPublishCell(uint16_t cell)
{
    HostSignalCell& c = d_config.local_haq->slots[cell];
    c.src = nullptr; c.dst = nullptr; c.size = 0u;
    c.src_gpu = d_config.self_physical_gpu_id; c.dst_gpu = d_config.self_physical_gpu_id;
    c.state.store(1u, cuda::memory_order_release);
}

// Bounded poll for a probe cell's completion.
__device__ bool HsoWaitDone(HostSignalRef r)
{
    for (uint32_t i = 0; i < 4000u && ShouldRun(); i++) {
        if (HostSignalDone(r)) return true;
        __nanosleep(100000u);
    }
    return false;
}

__device__ void CoordHostSignalOrderProbe()
{
    if (d_config.rt_cfg->test_hso_go != 1u) return;
    uint32_t sid = (uint32_t)SignalId::TestEcho;   // Immediate handler: done at handler return

    HostSignalRef a = EmitHostSignal(sid, nullptr, 0u);
    HostSignalRef b = EmitHostSignal(sid, nullptr, 0u);
    bool emit_ok = (a.cell != 0xFFFFu && b.cell != 0xFFFFu);
    uint32_t both_done = 0u, count0 = 0u, adv_young = 0u, cnt_young = 0u,
             adv_old = 0u, cnt_old = 0u, reuse_ok = 0u;

    if (emit_ok) {
        HsoPublishCell(a.cell); HsoPublishCell(b.cell);
        __threadfence_system();
        bool ad = HsoWaitDone(a);
        bool bd = HsoWaitDone(b);
        both_done = (ad && bd) ? 1u : 0u;

        uint32_t head0 = d_config.local_haq->head.load(cuda::memory_order_acquire);
        count0         = d_config.local_haq->count.load(cuda::memory_order_acquire);

        // Reclaim YOUNGER (b) first — out of ring order. head must stay put (a still at head).
        ReclaimHostSignal(b.cell);
        adv_young = d_config.local_haq->head.load(cuda::memory_order_acquire) - head0;
        cnt_young = d_config.local_haq->count.load(cuda::memory_order_acquire);

        // Reclaim OLDER (a) — head now jumps over both consumed cells.
        ReclaimHostSignal(a.cell);
        adv_old = d_config.local_haq->head.load(cuda::memory_order_acquire) - head0;
        cnt_old = d_config.local_haq->count.load(cuda::memory_order_acquire);

        // Ring must recover: a third emit gets a fresh ref, drains, reclaims.
        HostSignalRef c = EmitHostSignal(sid, nullptr, 0u);
        if (c.cell != 0xFFFFu) {
            HsoPublishCell(c.cell);
            __threadfence_system();
            if (HsoWaitDone(c)) { ReclaimHostSignal(c.cell); reuse_ok = 1u; }
        }
    }

    d_config.rt_cfg->test_hso_emit_ok           = emit_ok ? 1u : 0u;
    d_config.rt_cfg->test_hso_both_done         = both_done;
    d_config.rt_cfg->test_hso_count0            = count0;
    d_config.rt_cfg->test_hso_head_adv_young    = adv_young;
    d_config.rt_cfg->test_hso_count_after_young = cnt_young;
    d_config.rt_cfg->test_hso_head_adv_old      = adv_old;
    d_config.rt_cfg->test_hso_count_after_old   = cnt_old;
    d_config.rt_cfg->test_hso_reuse_ok          = reuse_ok;
    __threadfence_system();
    d_config.rt_cfg->test_hso_result_ready = 1u;
    d_config.rt_cfg->test_hso_go = 0u;
    __threadfence_system();
    printf("[CoordRequester gpu%u] hso probe emit_ok=%u both_done=%u count0=%u "
           "adv_young=%u cnt_young=%u adv_old=%u cnt_old=%u reuse_ok=%u\n",
        d_config.self_device_id, emit_ok ? 1u : 0u, both_done, count0,
        adv_young, cnt_young, adv_old, cnt_old, reuse_ok);
}

// Test-only: post one request of `type` at urgency `layer` onto own CRQ. Returns false if the
// queue is full (caller retries next pass — its pending count is not consumed). Mirrors the
// generic CAS post path; the per-layer synthetic expert id keeps distinct layers from colliding
// on the same swap resource.
__device__ bool PostTestLayerRequest(CoordType type, uint32_t layer, uint32_t expert_id,
                                     uint32_t probe_cookie = 0u)
{
    CoordRequestQueue* crq = d_config.peer_crq[d_config.self_device_id];
    uint32_t head = crq->head.load(cuda::memory_order_acquire);
    uint32_t tail = crq->tail.load(cuda::memory_order_acquire);
    if (tail - head >= CR_QUEUE_CAPACITY) return false;
    uint32_t reserved = tail;
    if (!crq->tail.compare_exchange_strong(reserved, tail + 1,
            cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
        return false;
    }
    uint32_t slot = reserved % CR_QUEUE_CAPACITY;
    CoordRequest& req = crq->slots[slot];
    req.payload.expert_share.matrix        = nullptr;
    req.expert_id           = expert_id;
    req.requester_device_id = d_config.self_device_id;
    req.provider_device_id  = UINT32_MAX;
    req.grant_slot_idx      = UINT32_MAX;
    req.payload.expert_share.swap_slot_idx = UINT32_MAX;
    req.type                = type;
    req.urgency_layer       = (uint8_t)layer;
    req.user[0]             = 0u;
    req.user[1]             = probe_cookie;
    req.generation++;
    __threadfence_system();
    req.status.store(CR_PENDING, cuda::memory_order_release);
    crq->count.fetch_add(1u, cuda::memory_order_release);
    return true;
}

// Trigger daemon enabled-table scan (D5.10/D5.12). Walk g_coord_trigger_control.enabled_by_layer
// in urgency-layer order (0 = highest priority) under the coord_daemon_pass_max_steps per-pass
// budget. ExpertHotspot is handled by the dedicated all-thread leaf; every other enabled entry
// routes through here. The test-layer condition fires while host-seeded pending work remains, and
// records the layer of each post so layer-priority selection is observable. Thread-0 only.
__device__ void CoordEnabledTableScan()
{
    uint32_t budget = d_config.rt_cfg->coord_daemon_pass_max_steps;   // 0 = unlimited
    uint32_t posted = 0u;
    for (uint32_t layer = 0; layer < COORD_URGENCY_LEVELS; layer++) {
        CoordLayerIndex& idx = g_coord_trigger_control.enabled_by_layer[layer];
        for (uint16_t i = 0; i < idx.count && i < MAX_ENABLED_COORDS; i++) {
            EnabledCoordEntry& e = g_coord_trigger_control.entries[idx.entries[i]];
            if (e.enabled == 0u) continue;
            if (e.condition == ConditionType::ExpertHotspot) continue;  // all-thread leaf owns it
            uint32_t elayer = e.urgency_layer;
            if (elayer >= COORD_URGENCY_LEVELS) continue;
            if (d_config.rt_cfg->test_layer_pending[elayer] == 0u) continue;
            if (budget != 0u && posted >= budget) return;   // budget: higher layers post first
            uint32_t expert = TEST_ECHO_EXPERT_ID - elayer;
            if (PostTestLayerRequest(e.raises, elayer, expert)) {
                d_config.rt_cfg->test_layer_pending[elayer]--;
                uint32_t n = d_config.rt_cfg->test_layer_post_n;
                if (n < 16u) d_config.rt_cfg->test_layer_post_order[n] = elayer;
                d_config.rt_cfg->test_layer_post_n = n + 1u;
                __threadfence_system();
                posted++;
            }
        }
    }
}

// Synthetic segment-burst runner (Case segment-stop-and-unready-rearm). Exercises the real
// CoordSegmentPolicy ABI: advance a record's state toward the CoordSegmentStop target, stopping
// at the target, at the max_steps budget, or when external input is unready (D5.11: the host
// done-flag IS input readiness). Returns the stop reason.
__device__ uint32_t RunSegmentBurst(const CoordSegmentPolicy& pol, uint32_t& progress,
                                    bool input_ready)
{
    uint32_t target = pol.stop_at.cr_target;
    uint32_t steps_this_burst = 0u;
    while (true) {
        if (target != COORD_STOP_NONE && progress >= target) return COORD_SEG_STOP_TARGET;
        if (steps_this_burst >= pol.max_steps)                 return COORD_SEG_STOP_BUDGET;
        if (!input_ready)                                       return COORD_SEG_STOP_UNREADY;
        progress++;
        steps_this_burst++;
    }
}

// Thread-0 probe driving one burst per host trigger. On an unready-input exit the owner re-arms
// (records the yield); a later burst with input ready resumes from the persisted progress.
__device__ void CoordSegmentProbe()
{
    if (d_config.rt_cfg->test_seg_go != 1u) return;
    CoordSegmentPolicy pol{};
    pol.run_mode          = CoordRunMode::BurstToMilestone;
    pol.stop_at.cr_target = (uint8_t)d_config.rt_cfg->test_seg_target;
    pol.stop_at.cg_target = COORD_STOP_NONE;
    pol.max_steps         = d_config.rt_cfg->test_seg_max_steps;
    pol.timeout_ns        = 0ull;

    uint32_t progress = d_config.rt_cfg->test_seg_progress;
    bool     ready    = (d_config.rt_cfg->test_seg_input_ready != 0u);
    uint32_t reason   = RunSegmentBurst(pol, progress, ready);

    d_config.rt_cfg->test_seg_progress = progress;
    if (reason == COORD_SEG_STOP_UNREADY) d_config.rt_cfg->test_seg_rearm++;  // self re-arm on yield
    d_config.rt_cfg->test_seg_stop_reason = reason;
    __threadfence_system();
    d_config.rt_cfg->test_seg_result_ready = 1u;
    d_config.rt_cfg->test_seg_go = 0u;
    __threadfence_system();
}

// Granter-urgency probe: post three LayerEcho requests in one pass in REVERSE priority order
// (slot order = layer 2, then 1, then 0). Because the requests are all pending before any
// provider claims, the per-layer seeker must claim layer 0 (posted LAST, highest slot) first —
// distinguishing layer-priority serving from naive first-by-slot selection.
__device__ void CoordGranterInject()
{
    if (d_config.rt_cfg->test_granter_go != 1u) return;
    CoordRequestQueue* crq = d_config.peer_crq[d_config.self_device_id];
    crq->test_granter_batch_ready.store(0u, cuda::memory_order_release);
    PostTestLayerRequest(CoordType::LayerEcho, 2u, TEST_ECHO_EXPERT_ID - 2u,
                         TEST_GRANTER_COOKIE);
    PostTestLayerRequest(CoordType::LayerEcho, 1u, TEST_ECHO_EXPERT_ID - 1u,
                         TEST_GRANTER_COOKIE);
    PostTestLayerRequest(CoordType::LayerEcho, 0u, TEST_ECHO_EXPERT_ID - 0u,
                         TEST_GRANTER_COOKIE);
    // All three status release-stores precede this batch-ready release. Providers acquire the gate
    // before considering a marked request, proving that reverse slot order—not sequential publish
    // timing—is what the selector sees. Provider 1 logs the exact device-side serving order.
    crq->test_granter_batch_ready.store(1u, cuda::memory_order_release);
    d_config.rt_cfg->test_granter_go = 0u;
    __threadfence_system();
    printf("[CoordRequester gpu%u] granter probe posted 3 layer requests (slots 2,1,0)\n",
        d_config.self_device_id);
}

// Request-queue FIFO-reclaim probe. The Request tracker audit is disabled by the host while this
// runs, so the probe alone owns the two synthetic slots. It intentionally cleans the younger slot
// first, matching the real multi-provider teardown order that exposed the CR_CANCELED stall.
__device__ void CoordCrqReclaimProbe()
{
    if (d_config.rt_cfg->test_crq_reclaim_go != 1u) return;
    CoordRequestQueue* crq = d_config.peer_crq[d_config.self_device_id];
    uint32_t head0 = crq->head.load(cuda::memory_order_acquire);
    uint32_t tail0 = crq->tail.load(cuda::memory_order_acquire);
    uint32_t count0 = crq->count.load(cuda::memory_order_acquire);
    bool setup_ok = (head0 == tail0 && count0 == 0u);
    uint32_t adv_young = UINT32_MAX, count_young = UINT32_MAX;
    uint32_t adv_old = UINT32_MAX, count_old = UINT32_MAX;

    if (setup_ok) {
        CoordRequest& older = crq->slots[head0 % CR_QUEUE_CAPACITY];
        CoordRequest& younger = crq->slots[(head0 + 1u) % CR_QUEUE_CAPACITY];
        older.generation++;
        younger.generation++;
        older.status.store(CR_GRANTED, cuda::memory_order_release);
        younger.status.store(CR_CANCELED, cuda::memory_order_release);
        crq->count.store(2u, cuda::memory_order_release);
        crq->tail.store(head0 + 2u, cuda::memory_order_release);
        __threadfence_system();

        CoordRequestCleaner(head0 + 1u);
        adv_young = crq->head.load(cuda::memory_order_acquire) - head0;
        count_young = crq->count.load(cuda::memory_order_acquire);

        older.status.store(CR_CANCELED, cuda::memory_order_release);
        CoordRequestCleaner(head0);
        adv_old = crq->head.load(cuda::memory_order_acquire) - head0;
        count_old = crq->count.load(cuda::memory_order_acquire);
    }

    d_config.rt_cfg->test_crq_reclaim_setup_ok = setup_ok ? 1u : 0u;
    d_config.rt_cfg->test_crq_reclaim_count0 = count0;
    d_config.rt_cfg->test_crq_reclaim_head_adv_young = adv_young;
    d_config.rt_cfg->test_crq_reclaim_count_after_young = count_young;
    d_config.rt_cfg->test_crq_reclaim_head_adv_old = adv_old;
    d_config.rt_cfg->test_crq_reclaim_count_after_old = count_old;
    __threadfence_system();
    d_config.rt_cfg->test_crq_reclaim_result_ready = 1u;
    d_config.rt_cfg->test_crq_reclaim_go = 0u;
    __threadfence_system();
}
#endif


__device__ void CoordGrantPermitter()
{
    // after posting help request, the requester needs to wait for the provider to CAS the
    // request and post a help grant. This function checks each CR_CLAIMED slot in own HRQ,
    // reads grant_slot_idx from the request, polls the provider's CoordGrantList via P2P,
    // and CAS CG_PENDING -> CG_GRANTED to confirm. If CG_ABORTED, marks request CR_STALED.

    const ThreadLayout t = LinearThreadLayout();
    if (t.linear_id != 0) return;

    CoordRequestQueue* crq = d_config.peer_crq[d_config.self_device_id];
    uint32_t head = crq->head.load(cuda::memory_order_acquire);
    uint32_t tail = crq->tail.load(cuda::memory_order_acquire);

    for (uint32_t s = head; s != tail; s++) {
        uint32_t slot = s % CR_QUEUE_CAPACITY;
        CoordRequest& req = crq->slots[slot];
        CoordStatus status = req.status.load(cuda::memory_order_acquire);

        if (status != CR_CLAIMED) continue;

        uint32_t prov_dev   = req.provider_device_id;
        uint32_t grant_slot = req.grant_slot_idx;
        if (prov_dev >= d_config.active_device_count || grant_slot >= GRANT_LIST_CAPACITY) continue;

        CoordGrant& grant = d_config.peer_hgl[prov_dev]->slots[grant_slot];
        CoordGrantStatus gs = grant.status.load(cuda::memory_order_acquire);

        if (gs == CG_PENDING) {
            CoordGrantStatus expected = CG_PENDING;
            if (grant.status.compare_exchange_strong(expected, CG_GRANTED,
                    cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
                req.status.store(CR_GRANTED, cuda::memory_order_release);
                // D5.11 baton: hand the provider's Grant daemon the forward readiness (cross-device
                // into the provider's ready queue) so it starts transport without re-deriving by scan.
                ArmGrantBaton(d_config.peer_ready[prov_dev], grant.urgency_layer,
                              (uint16_t)grant_slot, grant.generation, /*revoke=*/false);
            }
        }
        // CG_ABORTED is handled by the provider's CoordGrantTracker, which will
        // P2P-write CR_CANCELED directly — no action needed here.
    }
}


// ======================================
// Coord Request Tracker
// ======================================

__device__ void CoordRequestCleaner(uint32_t slot)
{
    // Mark a terminal slot consumed, then reclaim only the contiguous consumed run at FIFO head.
    // Providers complete independently, so a younger CR_CANCELED may arrive first. Advancing head
    // for that slot would skip an older live request; merely storing EMPTY is also insufficient,
    // because EMPTY is the initial state of a tail slot reserved before its CR_PENDING publish.
    // CR_RECLAIMED is therefore the release-published consumed marker. The single Request tracker
    // scans it with acquire, clears the run to EMPTY while capacity is still withheld, accounts the
    // exact run with an atomic decrement (safe against concurrent producer increments), and only
    // then release-publishes the new head so the producer may reuse those slots.
    // `slot` is the raw queue index (before modulo) passed in by the caller.

    const ThreadLayout t = LinearThreadLayout();
    if (t.linear_id != 0) return;

    CoordRequestQueue* crq = d_config.peer_crq[d_config.self_device_id];
    CoordRequest& req = crq->slots[slot % CR_QUEUE_CAPACITY];
    req.status.store(CR_RECLAIMED, cuda::memory_order_release);

    uint32_t head = crq->head.load(cuda::memory_order_acquire);
    uint32_t tail = crq->tail.load(cuda::memory_order_acquire);
    uint32_t next = head;
    while (next != tail) {
        CoordRequest& candidate = crq->slots[next % CR_QUEUE_CAPACITY];
        if (candidate.status.load(cuda::memory_order_acquire) != CR_RECLAIMED) break;
        next++;
    }
    uint32_t reclaimed = next - head;
    if (reclaimed == 0u) return;

    // Clear before publishing head: after head moves, the producer may immediately reserve/reuse
    // these cells, so no cleaner store may touch them afterward.
    for (uint32_t s = head; s != next; s++) {
        crq->slots[s % CR_QUEUE_CAPACITY].status.store(CR_EMPTY, cuda::memory_order_release);
    }
    crq->count.fetch_sub(reclaimed, cuda::memory_order_acq_rel);
    crq->head.store(next, cuda::memory_order_release);
}

__device__ uint32_t RequestRawIndexForSlot(CoordRequestQueue* crq, uint32_t slot)
{
    uint32_t head = crq->head.load(cuda::memory_order_acquire);
    uint32_t tail = crq->tail.load(cuda::memory_order_acquire);
    for (uint32_t s = head; s != tail; s++) {
        if ((s % CR_QUEUE_CAPACITY) == slot) return s;
    }
    return UINT32_MAX;
}

__device__ bool ProcessRequestSlot(uint32_t slot)
{
    CoordRequestQueue* crq = d_config.peer_crq[d_config.self_device_id];
    CoordRequest& req = crq->slots[slot];
    CoordStatus status = req.status.load(cuda::memory_order_acquire);

    switch (status) {
    case CR_PENDING:
        // Provider daemon owns pending peer-request discovery/claim. No requester re-arm needed.
        return false;

    case CR_CLAIMED: {
        uint32_t prov_dev   = req.provider_device_id;
        uint32_t grant_slot = req.grant_slot_idx;
        if (prov_dev >= d_config.active_device_count || grant_slot >= GRANT_LIST_CAPACITY) return true;

        CoordGrant& grant = d_config.peer_hgl[prov_dev]->slots[grant_slot];
        CoordGrantStatus gs = grant.status.load(cuda::memory_order_acquire);
        if (gs == CG_PENDING) {
            CoordGrantStatus expected = CG_PENDING;
            if (grant.status.compare_exchange_strong(expected, CG_GRANTED,
                    cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
                req.status.store(CR_GRANTED, cuda::memory_order_release);
                ArmGrantBaton(d_config.peer_ready[prov_dev], grant.urgency_layer,
                              (uint16_t)grant_slot, grant.generation, /*revoke=*/false);
                return false;
            }
        }
        return true;   // claimed but provider grant not yet permit-ready; self-rearm
    }

    case CR_GRANTED:
        // Provider owns transport/finalize and will arm request_ready on CR_FULFILLED.
        return false;

    case CR_FULFILLED: {
        uint32_t pending[MAX_EXPERT_ID] = {};
        for (size_t i = 0; i < d_config.term_in_size; i++) {
            DataBlock* ti = d_config.term_in[i];
            // Issue #162: read the HBM mirror (relaxed) — this retract scan runs
            // every request round; the authoritative word is the claim's job.
            BufferStatus st = (d_config.term_in_hint != nullptr)
                ? (BufferStatus)d_config.term_in_hint[i].load(cuda::memory_order_acquire)
                : ti->status.load(cuda::memory_order_acquire);
            if (st != B_READY && st != B_INUSE) continue;
            uint32_t exp = ti->expert_id;
            if (exp < MAX_EXPERT_ID) pending[exp] += 1;
        }

        uint32_t active_same_expert = 0u;
        uint32_t head = crq->head.load(cuda::memory_order_acquire);
        uint32_t tail = crq->tail.load(cuda::memory_order_acquire);
        for (uint32_t s = head; s != tail; s++) {
            CoordRequest& r2 = crq->slots[s % CR_QUEUE_CAPACITY];
            if (r2.expert_id == req.expert_id &&
                r2.status.load(cuda::memory_order_acquire) == CR_FULFILLED) {
                active_same_expert++;
            }
        }
        if (active_same_expert == 0u) active_same_expert = 1u;
        uint32_t raw = d_config.rt_cfg->hotspot_sb_threshold / (active_same_expert + 1u);
        uint32_t revoke_threshold = (raw > 0u) ? raw - 1u : 0u;
        if (revoke_threshold < 1u) revoke_threshold = 1u;
        const bool exhausted = TrackedExpertDemand(req)
            ? SourceExpertRows(req) == 0u
            : pending[req.expert_id] < revoke_threshold;
        if (exhausted) {
            uint32_t prov_dev   = req.provider_device_id;
            uint32_t grant_slot = req.grant_slot_idx;
            if (prov_dev >= d_config.active_device_count || grant_slot >= GRANT_LIST_CAPACITY) return true;
            CoordGrant& grant = d_config.peer_hgl[prov_dev]->slots[grant_slot];

            // Claim the requester transition before making CG_REVOKED visible. A plain STALED
            // store is not sufficient: provider-initiated idle retract can race this path, publish
            // CR_CANCELED, and reclaim the grant after we read FULFILLED but before we write. The
            // CAS makes CANCELED terminal: losing the request transition means the provider already
            // advanced it, so this requester must not overwrite the request or touch the grant.
            CoordStatus expected_req = CR_FULFILLED;
            if (!req.status.compare_exchange_strong(expected_req, CR_STALED,
                    cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
                return false;
            }
            __threadfence_system();
            CoordGrantStatus expected = CG_ACTIVE;
            if (grant.status.compare_exchange_strong(expected, CG_REVOKED,
                cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
                ArmGrantBaton(d_config.peer_ready[prov_dev], grant.urgency_layer,
                              (uint16_t)grant_slot, grant.generation, /*revoke=*/true);
            }
            return false;
        }
        return true;   // still fulfilled/active; self-rearm to keep monitoring retract condition
    }

    case CR_STALED:
        // Provider will arm request_ready when drain reaches CR_CANCELED.
        return false;

    case CR_CANCELED: {
        uint32_t raw = RequestRawIndexForSlot(crq, slot);
        if (raw != UINT32_MAX) CoordRequestCleaner(raw);
        return false;
    }

    default:
        return false;
    }
}

__device__ void ReArmRequestForward(uint32_t i)
{
    CoordRequest& r = d_config.peer_crq[d_config.self_device_id]->slots[i];
    ArmRequestBaton(d_config.local_ready, r.urgency_layer, (uint16_t)i, r.generation);
}


// ======================================
// Coord Provider
// ======================================

__device__ bool SelfIdleChecker()
{
    // check if self is idle by looking at the scoreboard, if idle then seek for help requests
    // from other devices.

    const ThreadLayout t = LinearThreadLayout();
    __shared__ bool s_idle;

    if (t.linear_id == 0) {
        s_idle = true;
        for (size_t i = 0; i < d_config.term_in_size; i++) {
            DataBlock* ti = d_config.term_in[i];
            // Issue #162: read the HBM mirror (relaxed); this runs every
            // provider round. A stale mirror defers the idle/seeking decision
            // one round — never wrong about a slot being free.
            BufferStatus st = (d_config.term_in_hint != nullptr)
                ? (BufferStatus)d_config.term_in_hint[i].load(cuda::memory_order_acquire)
                : ti->status.load(cuda::memory_order_acquire);
            if (st == B_READY || st == B_INUSE) { s_idle = false; break; }
        }
    }
    __syncthreads();
    return s_idle;
}


__device__ void CoordRequestSeeker(uint32_t* s_found_dev, uint32_t* s_found_slot,
                                   bool* s_request_found, bool idle)
{
    // Seek an open peer help request to claim. Per-layer serving (D5.12): among all peers'
    // CR_PENDING requests, select the HIGHEST priority (lowest urgency_layer) first, ties broken
    // by scan order — so fault/control coordination preempts background at the SERVING stage, not
    // only at posting. Production ExpertShare requests all share one layer, so this degenerates to
    // the previous first-found scan (no behavior change for the single-layer workload).
    //
    // Thread 0 does the selection (active_device_count * CR_QUEUE_CAPACITY slots); the subsequent claim
    // (CoordGrantPoster) is thread-0-only anyway. All threads sync at the end.

    const ThreadLayout t = LinearThreadLayout();

    if (t.linear_id == 0) {
        *s_found_dev     = UINT32_MAX;
        *s_found_slot    = UINT32_MAX;
        *s_request_found = false;
        uint32_t best_layer = 0xFFFFFFFFu;
        for (uint32_t dev = 0; dev < d_config.active_device_count; dev++) {
            if (dev == d_config.self_device_id) continue;
            CoordRequestQueue* crq = d_config.peer_crq[dev];
            uint32_t head = crq->head.load(cuda::memory_order_acquire);
            uint32_t tail = crq->tail.load(cuda::memory_order_acquire);
            for (uint32_t s = head; s != tail; s++) {
                uint32_t slot = s % CR_QUEUE_CAPACITY;
                if (crq->slots[slot].status.load(cuda::memory_order_acquire) != CR_PENDING) continue;
                const CoordRequest& candidate = crq->slots[slot];
                const bool tracked = TrackedExpertDemand(candidate);
                if (!idle && !tracked) continue; // other protocols retain idle-only admission
                if (tracked && SourceExpertRows(candidate) != 0u &&
                    ActiveAdmissionRows(candidate) == 0u) continue;
                // Zero-demand requests are still claimed so their existing ownership
                // handshake can cancel them safely; no requester-side pending-slot ABA.

#ifdef TAPID_TEST_COORD
                if (crq->slots[slot].type == CoordType::LayerEcho &&
                    crq->slots[slot].user[1] == TEST_GRANTER_COOKIE &&
                    (d_config.self_device_id != 1u ||
                     crq->test_granter_batch_ready.load(cuda::memory_order_acquire) == 0u)) continue;
#endif
                uint32_t layer = crq->slots[slot].urgency_layer;
                if (layer < best_layer) {
                    best_layer       = layer;
                    *s_found_dev     = dev;
                    *s_found_slot    = slot;
                    *s_request_found = true;
                }
            }
        }
    }
    __syncthreads();
}


// Type-specific pre-claim guard. ExpertShare (and the TestEcho dummy that mirrors it) reject a
// request whose expert is already being provided via an active/migrating swap slot. A future
// type with no swap region returns true (default). Moved verbatim from CoordGrantPoster.
__device__ bool FulfillPreClaimCheck(CoordType t, uint32_t expert_id)
{
    uint32_t idx = (uint32_t)t;
    if (idx < MAX_COORD_TYPE && g_grant_op_available[idx] != 0u &&
        g_grant_ops[idx].can_take != nullptr) {
        CoordRequest tmp{};
        tmp.type = t;
        tmp.expert_id = expert_id;
        return g_grant_ops[idx].can_take(&tmp);
    }
    // No registered GrantOP.can_take: implementation error. Reject the claim (do not silently
    // proceed) — the request stays PENDING and the missing-entry surfaces in the log.
    printf("[CoordProvider gpu%u] missing GrantOP.can_take for coord type %u\n",
           d_config.self_device_id, idx);
    return false;
}

// Type-specific resource allocation, run AFTER the generic CAS claim. ExpertShare (and TestEcho)
// reserve a free SwapExpertSlot (SE_EMPTY -> SE_MIGRATING) and fill its bookkeeping. Returns the
// swap-slot index, or UINT32_MAX if none free (caller reverts the claim). Moved verbatim from
// CoordGrantPoster step 2.
__device__ uint32_t FulfillResourceAlloc(CoordType t, CoordRequest& req,
                                         uint32_t req_dev, uint32_t req_slot)
{
    uint32_t idx = (uint32_t)t;
    if (idx < MAX_COORD_TYPE && g_grant_op_available[idx] != 0u &&
        g_grant_ops[idx].claim != nullptr) {
        return g_grant_ops[idx].claim(&req, req_dev, req_slot);
    }
    // No registered GrantOP.claim: implementation error. Fail the allocation (caller reverts).
    printf("[CoordProvider gpu%u] missing GrantOP.claim for coord type %u\n",
           d_config.self_device_id, idx);
    return UINT32_MAX;
}

__device__ void CoordGrantPoster(uint32_t found_dev, uint32_t found_slot, bool request_found)
{
    // CAS CR_PENDING -> CR_CLAIMED to win the request, allocate a swap slot (type-specific) and
    // grant slot, write back-pointers into the request, and publish CG_PENDING on own grant list.

    if (!request_found) return;

    uint32_t req_dev  = found_dev;
    uint32_t req_slot = found_slot;
    CoordRequestQueue* crq = d_config.peer_crq[req_dev];
    CoordRequest& req = crq->slots[req_slot];

    // Step 1: CAS CR_PENDING -> CR_CLAIMED (generic; bail if another provider won)
    CoordStatus expected_hr = CR_PENDING;
    if (!req.status.compare_exchange_strong(expected_hr, CR_CLAIMED,
            cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
        return;
    }

    uint32_t reserved_rows = 0u;
    if (TrackedExpertDemand(req)) {
        if (SourceExpertRows(req) == 0u) {
            // We own CLAIMED. Capture the baton identity before making the terminal
            // state visible; the requester may immediately reclaim/reuse this cell.
            d_config.rt_cfg->expert_share_expired_claims++;
            const uint32_t generation = req.generation;
            const uint8_t layer = req.urgency_layer;
            req.status.store(CR_CANCELED, cuda::memory_order_release);
            ArmRequestBaton(d_config.peer_ready[req_dev], layer,
                            (uint16_t)req_slot, generation);
            return;
        }
        reserved_rows = ActiveAdmissionRows(req);
        if (reserved_rows == 0u) {
            req.status.store(CR_PENDING, cuda::memory_order_release);
            return;
        }
    }

    // Revalidate the actual claimed cell, not a pre-CAS snapshot. Expired active-mode
    // requests above can be canceled even if a previous replica is still draining.
    if (!FulfillPreClaimCheck(req.type, req.expert_id)) {
        req.status.store(CR_PENDING, cuda::memory_order_release);
        return;
    }

    // Step 2: type-specific resource allocation (ExpertShare: SE_EMPTY -> SE_MIGRATING swap slot)
    uint32_t swap_slot = FulfillResourceAlloc(req.type, req, req_dev, req_slot);
    if (swap_slot == UINT32_MAX) {
        req.status.store(CR_PENDING, cuda::memory_order_release);  // revert claim
        return;
    }

    // Step 3: Find a free CoordGrant slot (generic; scan for CG_EMPTY, do NOT set status yet).
    // CoordGrantPoster runs single-threaded (thread 0 only), so there is no concurrent
    // writer to local_cgl from this device; reading without a CAS is safe.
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
    // Ordering guarantee: any reader that observes CG_PENDING (via the release store below)
    // is guaranteed to see all field values — eliminating the race where CoordGrantPermitter
    // could CAS CG_PENDING→CG_GRANTED before cr_slot_idx/swap_slot_idx were written.
    CoordGrant& grant = d_config.local_cgl->slots[grant_slot];
    if (reserved_rows != 0u && IsProviderBusy())
        d_config.rt_cfg->expert_share_busy_claims++;
    grant.reserved_rows       = reserved_rows;
    grant.expert_id            = req.expert_id;
    grant.provider_device_id   = d_config.self_device_id;
    grant.cr_slot_idx          = req_slot;
    grant.requester_device_id  = req_dev;
    grant.swap_slot_idx        = swap_slot;
    grant.type                 = req.type;   // carry coord type to provider-side dispatch
    grant.urgency_layer        = req.urgency_layer;  // carry layer for baton/queue selection
    grant.generation++;
    grant.xfer.src             = req.payload.expert_share.matrix;
    grant.xfer.dst             = (char*)d_config.local_sem->matrices + swap_slot * MATRIX_BYTES;
    grant.xfer.bytes           = MATRIX_BYTES;
    grant.xfer.src_dev         = d_config.peer_gpu_ids[req_dev];
    grant.xfer.dst_dev         = d_config.self_physical_gpu_id;
    __threadfence_system();
    // Publish: CG_PENDING visible only after all fields are written.
    d_config.local_cgl->count.fetch_add(1u, cuda::memory_order_release);
    const uint32_t request_generation = req.generation;
    const uint32_t request_layer = req.urgency_layer;
    const uint32_t request_expert = req.expert_id;
    grant.status.store(CG_PENDING, cuda::memory_order_release);
#ifdef TAPID_TEST_COORD
    if (req.type == CoordType::LayerEcho && req.user[1] == TEST_GRANTER_COOKIE) {
        uint32_t n = d_config.rt_cfg->test_granter_claim_n;
        if (n < COORD_URGENCY_LEVELS) d_config.rt_cfg->test_granter_claim_order[n] = req.urgency_layer;
        d_config.rt_cfg->test_granter_claim_n = n + 1u;
        __threadfence_system();
        d_config.rt_cfg->test_granter_claim_ready = n + 1u;
        __threadfence_system();
    }
#endif
    // D5.11 baton: arm this local grant's forward readiness so the Grant daemon picks it up as a
    // targeted hand-off (creation arms the first bit, §3).
    ArmGrantBaton(d_config.local_ready, grant.urgency_layer, (uint16_t)grant_slot,
                  grant.generation, /*revoke=*/false);
    // D5.11 request baton: hand the requester its CR_CLAIMED record after back-pointers and the
    // provider grant are published.
    ArmRequestBaton(d_config.peer_ready[req_dev], request_layer, (uint16_t)req_slot,
                    request_generation);
    printf("[CoordProvider gpu%u] claimed expert %u from dev%u, grant_slot=%u swap_slot=%u\n",
        d_config.self_device_id, request_expert, req_dev, grant_slot, swap_slot);
    // NOTE: ExpertRouterMap is updated by CoordGrantTracker after the P2P memcpy confirms
    // SE_ACTIVE — updating it here (before weights land) would let the DataFeeder send tokens
    // to this device while FindExpertById still returns nullptr, dropping jobs and stalling buffers.
}



// ======================================
// Top-level daemon entry points
// ======================================

// ExpertShare condition leaf: detect a scoreboard hotspot (all-thread; HotSpotIdentifier syncs),
// then thread-0 advances the batch-completion counter and applies Guards A/B/C before posting.
// Moved verbatim from the old CoordRequester loop body — no logic change.
// Returns whether this pass saw anything worth staying at the tight poll cadence for
// (#134). Test builds always report active: the coord probes driven from here must keep
// their current cadence, so a TAPID_TEST_COORD binary behaves exactly as before.
__device__ bool ExpertShareCondition(const RequesterCooldownState& st)
{
    bool hotspot = HotSpotIdentifier(st.s_hot_expert);
    const ThreadLayout t = LinearThreadLayout();

    if (t.linear_id == 0) {
#ifdef TAPID_TEST_COORD
        CoordTestInject();        // test-only: post one request when host triggers
        CoordHostSignalProbe();   // test-only: exercise the host-signal substrate directly
        CoordHostSignalOrderProbe(); // test-only: out-of-ring-order HMQ reclaim (FIFO head safety)
        CoordEnabledTableScan();  // trigger daemon: scan enabled_by_layer under per-pass budget
        CoordSegmentProbe();      // test-only: exercise segment-burst stop/rearm semantics
        CoordGranterInject();     // test-only: post reverse-order layer requests for serving test
        CoordCrqReclaimProbe();   // test-only: out-of-FIFO-order request cleanup
#endif
        // Step A — unconditional every iteration: advance the batch-completion
        // counter by detecting in_use 1→0 transitions across all scoreboards.
        for (size_t i = 0; i < d_config.sb_size; i++) {
            bool now_in_use =
                (d_config.sb[i]->in_use.load(cuda::memory_order_acquire) != 0);
            if (st.s_sb_was_in_use[i] && !now_in_use) (*st.s_sb_completions)++;
            st.s_sb_was_in_use[i] = now_in_use;
        }

        if (hotspot) {
            uint32_t hot = *st.s_hot_expert;
            // Guard A — swap-expert filter: don't request help for an expert this device
            // is already providing via a swap slot.  Zeroing the pending count inside
            // HotSpotIdentifier would wrongly promote a non-hotspot local expert.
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

                // Guard B (revised): block if any in-flight request for this expert is
                // in a setup state (CR_PENDING / CR_CLAIMED / CR_GRANTED).
                // CR_FULFILLED requests are handled separately via the batch cooldown.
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

                // Step B — detect first FULFILLED transition for this expert to
                // start the cooldown clock (must come AFTER the HRQ scan above).
                if (any_fulfilled && !st.s_was_fulfilled[hot]) {
                    st.s_fulfilled_at[hot] = *st.s_sb_completions;
                }
                st.s_was_fulfilled[hot] = any_fulfilled;

                // Guard C (revised): block until BATCHES_BEFORE_NEW_HELPER
                // scoreboard completions have elapsed since the last helper became
                // FULFILLED.  Cooldown starts from FULFILLED, not from post time.
                static constexpr uint64_t BATCHES_BEFORE_NEW_HELPER = 3;
                bool fulfilled_cooldown = any_fulfilled &&
                    (*st.s_sb_completions - st.s_fulfilled_at[hot]
                        < BATCHES_BEFORE_NEW_HELPER);

                if (!setup_in_progress && !fulfilled_cooldown) {
                    // Reset so next FULFILLED detection starts a fresh cooldown
                    st.s_was_fulfilled[hot] = false;
                    CoordRequesterPoster(hot);
                }
            }
        }
    }
    __syncthreads();
#ifdef TAPID_TEST_COORD
    return true;
#else
    return hotspot;
#endif
}

// Registry-shaped requester-condition dispatch. The ExpertHotspot leaf still owns its
// all-thread shared-memory protocol; other conditions may route through g_coord_triggers.
__device__ bool ConditionDispatch(ConditionType ct, const RequesterCooldownState& st)
{
    if (ct == ConditionType::ExpertHotspot) {
        return ExpertShareCondition(st);
    }
    uint32_t idx = (uint32_t)ct;
    if (idx < MAX_CONDITION_TYPE && g_coord_trigger_available[idx] != 0u &&
        g_coord_triggers[idx].condition != nullptr) {
        CoordTriggerEvent ev{};
        // A registered trigger firing is activity; treat a registered-but-silent trigger
        // as idle so a quiescent coordination plane can actually relax.
        return g_coord_triggers[idx].condition((void*)&st, &ev);
    }
    return false;
}

// Block 2: detects conditions and posts new coord requests. Owns the __shared__ cooldown state;
// delegates the per-condition detect+post to ConditionDispatch.
__device__ void CoordRequester()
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

    RequesterCooldownState st{
        s_sb_was_in_use, &s_sb_completions, s_fulfilled_at, s_was_fulfilled, &s_hot_expert
    };

    uint32_t backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
    uint32_t backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
    PollBackoff backoff = MakePollBackoff(backoff_base_ns);
    while (ShouldRun()) {
        const bool active = ConditionDispatch(ConditionType::ExpertHotspot, st);
        backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
        backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
        PollBackoffSleep(backoff, !active, backoff_base_ns, backoff_max_ns,
                         NANOSLEEP_POLL_GROWTH);
    }
}


// Block 3: continuously advances the request state machine for all outstanding requests.
// Runs independently from CoordRequester so tracking is never gated behind hotspot
// detection, and the queue drains continuously.
__device__ void CoordRequestTracker()
{
    const ThreadLayout t = LinearThreadLayout();

    __shared__ uint8_t  s_need[CR_QUEUE_CAPACITY];
    __shared__ uint8_t  s_done[CR_QUEUE_CAPACITY];
    __shared__ uint32_t s_audit_cursor;
    if (t.linear_id == 0) s_audit_cursor = 0u;
    __syncthreads();

    __shared__ bool s_round_active;      // #134 per-round idle signal
    uint32_t backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
    uint32_t backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
    PollBackoff backoff = MakePollBackoff(backoff_base_ns);
    while (ShouldRun()) {
        if (t.linear_id == 0) s_round_active = false;
        __syncthreads();

        if (t.linear_id == 0) {
            for (uint32_t i = 0; i < CR_QUEUE_CAPACITY; i++) { s_need[i] = 0u; s_done[i] = 0u; }

            uint32_t request_ready = 0u;
            ConsumeRequestBatons(s_need, request_ready);
#ifdef TAPID_TEST_COORD
            if (d_config.rt_cfg != nullptr && request_ready != 0u) {
                d_config.rt_cfg->test_request_baton_consumed += request_ready;
            }
#endif
            for (uint32_t i = 0; i < CR_QUEUE_CAPACITY; i++) {
                if (!s_need[i]) continue;
                bool in_progress = ProcessRequestSlot(i);
                s_done[i] = 1u;
                if (in_progress) ReArmRequestForward(i);
            }

            uint32_t raw = d_config.rt_cfg->coord_request_audit_budget;
            uint32_t budget;
            if (raw == UINT32_MAX)                         budget = 0u;
            else if (raw == 0u || raw > CR_QUEUE_CAPACITY) budget = CR_QUEUE_CAPACITY;
            else                                           budget = raw;
            for (uint32_t k = 0; k < budget; k++) {
                uint32_t i = (s_audit_cursor + k) % CR_QUEUE_CAPACITY;
                if (s_done[i]) continue;
                CoordStatus st = d_config.peer_crq[d_config.self_device_id]->slots[i]
                                     .status.load(cuda::memory_order_acquire);
                if (st == CR_EMPTY) continue;
                bool in_progress = ProcessRequestSlot(i);
                s_done[i] = 1u;
                s_round_active = true;
                if (in_progress) ReArmRequestForward(i);
            }
            s_audit_cursor = (s_audit_cursor + budget) % CR_QUEUE_CAPACITY;
        }
        __syncthreads();

        backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
        backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
        PollBackoffSleep(backoff, !s_round_active, backoff_base_ns, backoff_max_ns,
                         NANOSLEEP_POLL_GROWTH);
    }
}


// Block 4: when idle, seeks pending help requests from peers and posts grants.
// Non-blocking each pass; does NOT call CoordGrantTracker
// (CoordGrantTracker lives in its own block so blocking waits don't stall seeking).
__device__ void CoordProvider()
{
    __shared__ uint32_t s_found_dev;
    __shared__ uint32_t s_found_slot;
    __shared__ bool     s_request_found;
    __shared__ bool     s_balance;

    const ThreadLayout t = LinearThreadLayout();

    __shared__ bool s_round_active;      // #134 per-round idle signal
    uint32_t backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
    uint32_t backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
    PollBackoff backoff = MakePollBackoff(backoff_base_ns);
    while (ShouldRun()) {
        if (t.linear_id == 0) s_round_active = false;
        __syncthreads();


        // SelfIdleChecker uses __syncthreads; all threads participate
        bool idle = SelfIdleChecker();

        if (t.linear_id == 0) s_balance = ActiveExpertBalance();
        __syncthreads();
        if (idle || s_balance) {
            // CoordRequestSeeker: all threads scan in parallel, ends with __syncthreads
            CoordRequestSeeker(&s_found_dev, &s_found_slot, &s_request_found, idle);

            if (t.linear_id == 0) {
                CoordGrantPoster(s_found_dev, s_found_slot, s_request_found);
                if (s_request_found) s_round_active = true;
            }
        }
        __syncthreads();

        backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
        backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
        PollBackoffSleep(backoff, !s_round_active, backoff_base_ns, backoff_max_ns,
                         NANOSLEEP_POLL_GROWTH);
    }
}


// ======================================
// CoordGrantTracker helpers
// ======================================

// ---- Segment-policy accessors (D5.8/D5.11): a type's establish / steady_or_retract policy
// drives how many external-readiness polls the Grant daemon runs per scan before yielding.
// Non-test types with no registered protocol fall back to sane defaults (burst establish,
// one-step retract) so the real ExpertShare path is covered even before a protocol lands.
__device__ CoordSegmentPolicy SegmentEstablish(CoordType type)
{
    uint32_t idx = (uint32_t)type;
    if (idx < MAX_COORD_TYPE && g_coord_proto_available[idx] != 0u)
        return g_coord_proto[idx].establish;
    return CoordSegmentPolicy{CoordRunMode::BurstToMilestone,
        CoordSegmentStop{(uint8_t)CR_FULFILLED, (uint8_t)CG_ACTIVE}, 64u, 0ull};
}

__device__ CoordSegmentPolicy SegmentSteadyOrRetract(CoordType type)
{
    uint32_t idx = (uint32_t)type;
    if (idx < MAX_COORD_TYPE && g_coord_proto_available[idx] != 0u)
        return g_coord_proto[idx].steady_or_retract;
    return CoordSegmentPolicy{CoordRunMode::OneReadyStep,
        CoordSegmentStop{COORD_STOP_NONE, COORD_STOP_NONE}, 1u, 0ull};
}

// Per-scan poll budget: OneReadyStep yields after a single readiness poll; BurstToMilestone
// polls up to max_steps toward the milestone before yielding (bounded, never a wedged block).
__device__ uint32_t SegmentPollBudget(const CoordSegmentPolicy& pol)
{
    if (pol.run_mode == CoordRunMode::OneReadyStep) return 1u;
    return pol.max_steps > 0u ? pol.max_steps : 1u;
}

// One-step-per-scan job drain (was a blocking while-loop): polls active jobs on the swap slot
// up to `budget` times, yielding to the tracker scan when not yet drained. Returns true when the
// swap slot has no active jobs, false to resume next scan (self re-arm).
__device__ bool JobDrainStep(uint32_t swap_slot, uint32_t budget)
{
    for (uint32_t k = 0; k < budget && ShouldRun(); k++) {
        if (d_config.local_sem->slots[swap_slot].n_act_job
                .load(cuda::memory_order_acquire) == 0) return true;
        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
    return d_config.local_sem->slots[swap_slot].n_act_job
               .load(cuda::memory_order_acquire) == 0;
}

__device__ void SwapStateActivator(CoordGrant& grant, CoordRequest& req, uint32_t swap_slot)
{
    // Only after confirmed memcpy: activate swap slot, advertise in router map, then
    // fulfil the request. Updating the map here (not in CoordGrantPoster) ensures the
    // DataFeeder only routes tokens here after FindExpertById will actually succeed.
    d_config.local_sem->slots[swap_slot].status.store(SE_ACTIVE,
        cuda::memory_order_release);
    d_config.router_map->expert_to_devices[grant.expert_id]
                                          [d_config.self_device_id] = 1u;
    __threadfence_system();
    printf("[CoordGrantTracker gpu%u] memcpy done for expert %u,"
        " router map updated, setting CR_FULFILLED\n",
        d_config.self_device_id, grant.expert_id);
    req.status.store(CR_FULFILLED, cuda::memory_order_release);
    ArmRequestBaton(d_config.peer_ready[grant.requester_device_id], req.urgency_layer,
                    (uint16_t)grant.cr_slot_idx, req.generation);
    // Transition grant to CG_ACTIVE: slot stays alive until the requester signals
    // retraction (CG_ACTIVE -> CG_REVOKED CAS). Do NOT clean or decrement count yet.
    grant.status.store(CG_ACTIVE, cuda::memory_order_release);
}

#ifdef TAPID_TEST_COORD
// Test-only finalize for CoordType::TestEcho. Same provider-owned transition as the real
// path (SE_ACTIVE -> CR_FULFILLED -> CG_ACTIVE) but skips the ExpertShare-specific router-map
// publish, since the dummy serves no real expert. Demonstrates that the state-machine
// advance is generic while the published side effects are per-type.
__device__ void TestEchoFinalize(CoordGrant& grant, CoordRequest& req, uint32_t swap_slot)
{
    d_config.local_sem->slots[swap_slot].status.store(SE_ACTIVE,
        cuda::memory_order_release);
    __threadfence_system();
    printf("[CoordGrantTracker gpu%u] TestEcho finalize, setting CR_FULFILLED\n",
        d_config.self_device_id);
    req.status.store(CR_FULFILLED, cuda::memory_order_release);
    ArmRequestBaton(d_config.peer_ready[grant.requester_device_id], req.urgency_layer,
                    (uint16_t)grant.cr_slot_idx, req.generation);
    grant.status.store(CG_ACTIVE, cuda::memory_order_release);
}
#endif

// Phase 4B device-finalize dispatch (Design Decision 2): after the host action's `done`
// handshake, the provider's CoordGrantTracker publishes the type-specific device-resident
// side effects and advances the state machine (CR_FULFILLED / CG_ACTIVE). The state
// transition stays provider-owned; only the published side effects vary by CoordType.
__device__ void FulfillFinalizeDispatch(CoordGrant& grant, CoordRequest& req, uint32_t swap_slot)
{
    uint32_t idx = (uint32_t)grant.type;
    if (idx < MAX_COORD_TYPE && g_grant_op_available[idx] != 0u &&
        g_grant_ops[idx].finalize != nullptr) {
        // Registered leaf publishes the type-specific side effects (router map / test marker)
        // and advances the state machine to CR_FULFILLED / CG_ACTIVE.
        g_grant_ops[idx].finalize(&grant, &req, swap_slot);
    } else {
        printf("[CoordGrantTracker gpu%u] missing GrantOP.finalize for coord type %u\n",
               d_config.self_device_id, idx);
        req.status.store(CR_FULFILLED, cuda::memory_order_release);
        grant.status.store(CG_ACTIVE, cuda::memory_order_release);
        return;
    }
    // Generic OneShot lifecycle reclaim (D5.7): the substrate reads g_coord_proto[type].lifecycle;
    // the type is NOT hardcoded. finalize has already published its side effects (incl. any
    // publish-before-reclaim marker) BEFORE this reclaim runs. Persistent types skip it.
    if (idx < MAX_COORD_TYPE && g_coord_proto_available[idx] != 0u &&
        g_coord_proto[idx].lifecycle == CoordLifecycle::OneShot) {
        d_config.local_sem->slots[swap_slot].status.store(SE_EMPTY, cuda::memory_order_release);
        req.status.store(CR_CANCELED, cuda::memory_order_release);
        ArmRequestBaton(d_config.peer_ready[grant.requester_device_id], req.urgency_layer,
                        (uint16_t)grant.cr_slot_idx, req.generation);
        __threadfence_system();
        grant.status.store(CG_EMPTY, cuda::memory_order_release);
        d_config.local_cgl->count.fetch_sub(1u, cuda::memory_order_release);
        printf("[CoordGrantTracker gpu%u] OneShot lifecycle reclaimed grant (type %u)\n",
            d_config.self_device_id, idx);
    }
}

// Substrate transport primitive (D5.6): a device-side peer store followed by a system-scope
// fence — the DirectWriteIntent execution path (no host round-trip). dst may be peer memory
// (P2P). Word-granular for the small coordination payloads exercised here; large expert-weight
// transport needs a parallel copy kernel (5b).
__device__ void FencedPeerStore(void* dst, const void* src, uint64_t bytes)
{
    uint64_t words = bytes / sizeof(uint32_t);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    for (uint64_t i = 0; i < words; i++) d[i] = s[i];
    __threadfence_system();
}

__device__ void FencedPeerCopyBlock(void* dst, const void* src, uint64_t bytes,
                                    const ThreadLayout& t, uint32_t* mismatch_counter)
{
    uint64_t words = bytes / sizeof(uint32_t);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    uint32_t local_mismatch = 0u;
    for (uint64_t i = t.linear_id; i < words; i += t.stride) {
        uint32_t v = s[i];
        d[i] = v;
        if (mismatch_counter != nullptr && d[i] != v) local_mismatch++;
    }
    if (mismatch_counter != nullptr && local_mismatch != 0u) {
        atomicAdd(mismatch_counter, local_mismatch);
    }
    __threadfence_system();
}

__device__ void CompleteDirectTransport(CoordGrant& grant, CoordRequest& req, uint32_t swap_slot)
{
#ifdef TAPID_TEST_COORD
    uint32_t cookie  = 0x00D12EC7u;   // "direct" marker
    uint32_t req_dev = grant.requester_device_id;
    if (req_dev < d_config.active_device_count && grant.cr_slot_idx < CR_QUEUE_CAPACITY) {
        CoordRequest& peer_req = d_config.peer_crq[req_dev]->slots[grant.cr_slot_idx];
        FencedPeerStore(&peer_req.user[1], &cookie, sizeof(uint32_t));  // P2P store into requester
    }
    if (d_config.rt_cfg != nullptr) d_config.rt_cfg->test_xport_direct_count++;
#endif
    printf("[CoordGrantTracker gpu%u] DirectWriteIntent transport (type %u)\n",
        d_config.self_device_id, (uint32_t)grant.type);
    FulfillFinalizeDispatch(grant, req, swap_slot);
}

// DirectWriteIntent transport: the provider writes straight into the claim-reserved destination
// via FencedPeerStore, then advances the state machine. Transport admission is the claim-reserved
// swap slot (never a data-plane ledger). For the synthetic test protocols the xfer block is empty
// (0 bytes); a small P2P cookie into the requester's record proves the peer store + fence landed.
__device__ void CoordDirectTransport(CoordGrant& grant, CoordRequest& req, uint32_t swap_slot)
{
    if (grant.xfer.bytes > 0u && grant.xfer.dst != nullptr && grant.xfer.src != nullptr) {
        FencedPeerStore(grant.xfer.dst, grant.xfer.src, grant.xfer.bytes);
    }
    CompleteDirectTransport(grant, req, swap_slot);
}

__device__ HostSignalRef EmitHostSignal(uint32_t signal_id, const void*, uint32_t)
{
    HostSignalRef bad{0xFFFFu, 0u};
    if (signal_id >= MAX_HOST_SIGNAL || d_config.local_haq == nullptr) return bad;
    // Reject an unregistered signal id explicitly (D5.13 boundary): publishing a cell no handler
    // will ever drain would wedge the emitter forever. Same error surface as a missing-entry lookup.
    if (g_host_signal_available[signal_id] == 0u) return bad;
    uint32_t tail = d_config.local_haq->tail.load(cuda::memory_order_acquire);
    uint32_t head = d_config.local_haq->head.load(cuda::memory_order_acquire);
    if (tail - head >= HOST_SIGNAL_QUEUE_CAPACITY) return bad;
    // HostActionQueue is cudaHostAllocMapped, so device atomic RMW is not legal on
    // systems without native host atomics (issue #88). This is an SPSC queue: the
    // Grant tracker thread-0 is the sole production producer, while the host only
    // observes metadata and publishes per-cell completion. Reserve by publication.
    uint32_t reserved = tail;
    d_config.local_haq->tail.store(tail + 1u, cuda::memory_order_release);
    uint32_t slot = reserved % HOST_SIGNAL_QUEUE_CAPACITY;
    HostSignalCell& cell = d_config.local_haq->slots[slot];
    cell.signal_id = signal_id;
    cell.generation++;
    cell.state.store(0u, cuda::memory_order_relaxed);
    __threadfence_system();
    uint32_t count = d_config.local_haq->count.load(cuda::memory_order_acquire);
    d_config.local_haq->count.store(count + 1u, cuda::memory_order_release);
    return HostSignalRef{(uint16_t)slot, cell.generation};
}

__device__ bool HostSignalDone(HostSignalRef ref)
{
    if (ref.cell >= HOST_SIGNAL_QUEUE_CAPACITY || d_config.local_haq == nullptr) return false;
    HostSignalCell& cell = d_config.local_haq->slots[ref.cell];
    if (cell.generation != ref.generation) return false;
    return cell.state.load(cuda::memory_order_acquire) == 2u;
}

// Reclaim a drained host-signal cell. The nonblocking Grant daemon completes grant slots in
// grant-list order, NOT in HMQ FIFO order, so advancing `head` per completion would jump it past
// an older still-pending cell — that cell then falls outside [head, tail), the emit capacity
// guard (count == tail - head) under-counts, and a later emit can wrap and reuse the pending
// slot, bumping its generation so the owner's HostSignalDone() never returns true (hang).
// Instead: mark this cell device-consumed (state=3) and advance head only over the contiguous
// run of consumed cells starting at head. HostActionQueue is mapped host memory, so update its
// SPSC metadata with load/store publication rather than device atomic RMW (issue #88). Publish
// count before head: a transient under-count only delays the host, whereas publishing head first
// could transiently make head+count exceed tail and expose an uncommitted cell.
__device__ void ReclaimHostSignal(uint16_t cell)
{
    if (d_config.local_haq == nullptr || cell >= HOST_SIGNAL_QUEUE_CAPACITY) return;
    d_config.local_haq->slots[cell].state.store(3u, cuda::memory_order_release);
    __threadfence_system();
    uint32_t h = d_config.local_haq->head.load(cuda::memory_order_acquire);
    uint32_t t = d_config.local_haq->tail.load(cuda::memory_order_acquire);
    while (h != t) {
        HostSignalCell& c = d_config.local_haq->slots[h % HOST_SIGNAL_QUEUE_CAPACITY];
        if (c.state.load(cuda::memory_order_acquire) != 3u) break;   // older cell still in flight
        h++;
    }
    d_config.local_haq->count.store(t - h, cuda::memory_order_release);
    d_config.local_haq->head.store(h, cuda::memory_order_release);
}

// D5.11 request baton arm (bitmap form): publish the generation epoch, then set the per-slot armed
// flag with release so the Request daemon observing the flag also sees the ref. Idempotent (a re-arm
// just re-sets the flag); safe for cross-device P2P (system atomics).
__device__ void ArmRequestBaton(CoordReadyQueues* rq, uint32_t layer, uint16_t slot,
                                uint32_t generation)
{
    if (rq == nullptr || layer >= COORD_URGENCY_LEVELS || slot >= CR_QUEUE_CAPACITY) return;
    CoordReadyLayer& L = rq->layer[layer];
    L.request_ready[slot] = CoordReadyRef{slot, generation};
    __threadfence_system();
    L.request_armed[slot].store(1u, cuda::memory_order_release);
    __threadfence_system();
}

// D5.11 baton arm (bitmap form): publish the generation epoch, then set the per-slot armed flag with
// release so the Grant daemon observing the flag also sees the ref. Forward and retract use separate
// channels. Idempotent (a re-arm just re-sets the flag); safe for cross-device P2P (system atomics).
__device__ void ArmGrantBaton(CoordReadyQueues* rq, uint32_t layer, uint16_t slot,
                              uint32_t generation, bool revoke)
{
    if (rq == nullptr || layer >= COORD_URGENCY_LEVELS || slot >= GRANT_LIST_CAPACITY) return;
    CoordReadyLayer& L = rq->layer[layer];
    if (revoke) {
        L.grant_revoke[slot] = CoordReadyRef{slot, generation};
        __threadfence_system();
        L.revoke_armed[slot].store(1u, cuda::memory_order_release);
    } else {
        L.grant_ready[slot] = CoordReadyRef{slot, generation};
        __threadfence_system();
        L.grant_armed[slot].store(1u, cuda::memory_order_release);
    }
    __threadfence_system();
}

// D5.11 request baton consume: the Request daemon drains its own ready set, clears before
// reading, validates generation against the local CRQ slot, and marks selected slots for this pass.
__device__ void ConsumeRequestBatons(uint8_t* s_need, uint32_t& ready_n)
{
    CoordReadyQueues* rq = d_config.local_ready;
    if (rq == nullptr) return;
    CoordRequestQueue* crq = d_config.peer_crq[d_config.self_device_id];
    for (uint32_t layer = 0; layer < COORD_URGENCY_LEVELS; layer++) {
        CoordReadyLayer& L = rq->layer[layer];
        for (uint32_t i = 0; i < CR_QUEUE_CAPACITY; i++) {
            // Atomically claim the armed bit. A load followed by store(0) loses a producer's
            // concurrent store(1) in the window between them—the exact CR_CANCELED -> cleanup
            // stall exercised by request-baton-authoritative with audit disabled.
            if (L.request_armed[i].exchange(0u, cuda::memory_order_acq_rel) == 0u) continue;
            CoordReadyRef ref = L.request_ready[i];
            if (ref.slot < CR_QUEUE_CAPACITY &&
                crq->slots[ref.slot].generation == ref.generation) {
                s_need[ref.slot] = 1u;
                ready_n++;
            }
        }
    }
}

// D5.11 baton consume: the Grant daemon drains its own ready set — clear each armed flag (release)
// BEFORE reading record state, validate the slot's generation against the armed epoch (drop a stale
// baton left by a prior occupant), and mark the slot needing processing this pass. Forward and
// retract are counted apart. `s_need[slot]` is the per-pass set the daemon processes as the fast
// lane (targeted); the bounded audit slice is the backstop for any dropped baton.
__device__ void ConsumeGrantBatons(uint8_t* s_need, uint32_t& ready_n, uint32_t& revoke_n)
{
    CoordReadyQueues* rq = d_config.local_ready;
    if (rq == nullptr) return;
    for (uint32_t layer = 0; layer < COORD_URGENCY_LEVELS; layer++) {
        CoordReadyLayer& L = rq->layer[layer];
        for (uint32_t i = 0; i < GRANT_LIST_CAPACITY; i++) {
            if (L.revoke_armed[i].exchange(0u, cuda::memory_order_acq_rel) != 0u) {
                CoordReadyRef ref = L.grant_revoke[i];
                if (ref.slot < GRANT_LIST_CAPACITY &&
                    d_config.local_cgl->slots[ref.slot].generation == ref.generation) {
                    s_need[ref.slot] = 1u; revoke_n++;
                }
            }
            if (L.grant_armed[i].exchange(0u, cuda::memory_order_acq_rel) != 0u) {
                CoordReadyRef ref = L.grant_ready[i];
                if (ref.slot < GRANT_LIST_CAPACITY &&
                    d_config.local_cgl->slots[ref.slot].generation == ref.generation) {
                    s_need[ref.slot] = 1u; ready_n++;
                }
            }
        }
    }
}

// D5.11 self-baton: re-arm a slot the daemon left in-progress (arm-exactly-one-successor = self, §3
// amendment) so it stays in the fast lane next pass instead of waiting on the bounded audit.
__device__ void ReArmGrantForward(uint32_t i)
{
    CoordGrant& g = d_config.local_cgl->slots[i];
    ArmGrantBaton(d_config.local_ready, g.urgency_layer, (uint16_t)i, g.generation, /*revoke=*/false);
}

// Emit-only transport step (D5.11): fills and publishes the host-signal DMA cell and returns the
// ref, WITHOUT blocking on completion. The Grant daemon persists the ref in the grant slot and
// polls HostSignalDone() one segment-burst per scan (nonblocking one-step-per-scan), so a DMA in
// flight on one grant slot no longer stalls the tracker's service of the other slots.
__device__ HostSignalRef EmitTransportSignal(CoordGrant& grant, CoordRequest& req,
                                             uint32_t req_dev, uint32_t swap_slot)
{
    uint32_t signal_id = (uint32_t)SignalId::ExpertShareDma;
#ifdef TAPID_TEST_COORD
    if (grant.type == CoordType::TestEcho || grant.type == CoordType::OneShotEcho ||
        grant.type == CoordType::LayerEcho || grant.type == CoordType::LayerOneShotEcho) {
        signal_id = (uint32_t)SignalId::TestEcho;
    }
#endif
    HostSignalRef ref = EmitHostSignal(signal_id, nullptr, 0u);
    if (ref.cell == 0xFFFFu) return ref;   // queue full / unregistered: caller retries next scan

    void* src_ptr = req.payload.expert_share.matrix;
    void* dst_ptr = (char*)d_config.local_sem->matrices + swap_slot * MATRIX_BYTES;

    HostSignalCell& instr = d_config.local_haq->slots[ref.cell];
    instr.type          = grant.type;
    instr.src           = src_ptr;
    instr.dst           = dst_ptr;
    instr.size          = MATRIX_BYTES;
    instr.src_gpu       = d_config.peer_gpu_ids[req_dev];
    instr.dst_gpu       = d_config.self_physical_gpu_id;
    instr.swap_slot_idx = swap_slot;
    instr.state.store(1u, cuda::memory_order_release);
    __threadfence_system();
    return ref;
}

// Completion tail (runs once HostSignalDone): reclaim the HMQ cell (FIFO-safe even out of ring
// order — see ReclaimHostSignal) and advance the state machine.
__device__ void CompleteTransportSignal(CoordGrant& grant, CoordRequest& req, uint32_t swap_slot)
{
    ReclaimHostSignal(grant.host_signal_cell);
    FulfillFinalizeDispatch(grant, req, swap_slot);
}

__device__ void CoordAbortHandler(CoordGrant& grant, CoordRequest& req, uint32_t swap_slot)
{
    // Provider aborted before memcpy; no router map entry was made.
    // Notify requester so TrackCoordRequest can clean the slot uniformly.
    d_config.local_sem->slots[swap_slot].status.store(SE_EMPTY,
        cuda::memory_order_release);
    req.status.store(CR_CANCELED, cuda::memory_order_release);
    ArmRequestBaton(d_config.peer_ready[grant.requester_device_id], req.urgency_layer,
                    (uint16_t)grant.cr_slot_idx, req.generation);
    __threadfence_system();
    grant.status.store(CG_EMPTY, cuda::memory_order_release);
    d_config.local_cgl->count.fetch_sub(1u, cuda::memory_order_release);
}

// Thread-0-only scoreboard scan. Returns true if this device has pending jobs.
// No __syncthreads or shared memory — safe to call from within the CoordGrantTracker scan.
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


// Phase 4B retraction-drain dispatch: the pre-release drain that flushes in-flight tokens
// is ExpertShare-specific (only it has a token stream feeding TokenInBuffer). Dispatch by
// CoordType so a type without a token stream does not block on a host drain ACK that the
// DrainTokenQueue thread only writes while processing a token batch for that expert.
// Returns true on completion, false if shutdown began during the (ExpertShare) wait.
__device__ bool RetractDrainDispatch(CoordGrant& grant)
{
    uint32_t idx = (uint32_t)grant.type;
    if (idx < MAX_COORD_TYPE && g_grant_op_available[idx] != 0u &&
        g_grant_ops[idx].retract_drain != nullptr) {
        return g_grant_ops[idx].retract_drain(&grant);
    }
    // No registered retract_drain: nothing to drain — proceed with reclaim.
    printf("[CoordGrantTracker gpu%u] missing GrantOP.retract_drain for coord type %u\n",
           d_config.self_device_id, idx);
    return true;
}


// Per-slot transport/retract sub-phase (D5.5/D5.11): the Grant daemon no longer blocks inside a
// single scan on host-DMA completion or drain/job readiness. Each grant slot carries a resumable
// sub-phase so an in-flight transport on one slot yields to the scan of the others (one-step-per-
// scan), re-arming on the next pass until its segment milestone is reached.
static constexpr uint32_t TXN_IDLE      = 0u;  // no in-flight transport/retract for this slot
static constexpr uint32_t TXN_HOSTWAIT  = 1u;  // host-signal DMA emitted; polling HostSignalDone
static constexpr uint32_t TXN_DRAINWAIT = 2u;  // retract: drain armed; polling the drain ack
static constexpr uint32_t TXN_JOBWAIT   = 3u;  // retract: polling active-job drain on the swap slot

// Advance one grant slot through its CG_* lifecycle (transport / finalize / drain / reclaim), one
// segment-step per pass. Returns true if the slot is still in-progress and needs revisiting (so the
// caller self-re-arms its baton), false if it is terminal (CG_EMPTY) or not yet visible this pass.
__device__ bool ProcessGrantSlot(uint32_t i, uint32_t* s_txn_phase, uint32_t* s_idle_iters,
                                 uint32_t* s_direct_slot)
{
    CoordGrant& grant = d_config.local_cgl->slots[i];
    CoordGrantStatus gs = grant.status.load(cuda::memory_order_acquire);
    if (gs == CG_EMPTY) { s_txn_phase[i] = TXN_IDLE; return false; }

    uint32_t req_dev   = grant.requester_device_id;
    uint32_t req_slot  = grant.cr_slot_idx;
    uint32_t swap_slot = grant.swap_slot_idx;

    // Guard: fields not yet visible (stale from prior slot reuse or cross-device coherence lag).
    // Revisit next pass — return in-progress so the baton keeps it in the fast lane.
    if (req_dev  >= d_config.active_device_count
            || req_slot  >= CR_QUEUE_CAPACITY
            || swap_slot >= N_MAX_SWAP_EXPERT) return true;

    CoordRequest& req = d_config.peer_crq[req_dev]->slots[req_slot];

    if (gs == CG_ACTIVE) {
        // Provider-initiated idle retraction: if no job has landed on this swap slot for
        // PROVIDER_IDLE_RETRACT_ITERS cycles, self-revoke so the requester is not the only path.
        SwapExpertSlot& slot = d_config.local_sem->slots[swap_slot];
        const bool demand_live = TrackedExpertDemand(req) &&
            (SourceExpertRows(req) != 0u ||
             d_config.drain_sig->expert_rows[grant.expert_id].load(cuda::memory_order_acquire) != 0u);
        if (slot.n_act_job.load(cuda::memory_order_acquire) == 0 && !demand_live) s_idle_iters[i]++;
        else                                                      s_idle_iters[i] = 0;
        if (s_idle_iters[i] >= d_config.rt_cfg->provider_idle_retract_iters) {
            CoordGrantStatus expected = CG_ACTIVE;
            if (grant.status.compare_exchange_strong(expected, CG_REVOKED,
                    cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
                ArmGrantBaton(d_config.local_ready, grant.urgency_layer, (uint16_t)i,
                              grant.generation, /*revoke=*/true);
                s_idle_iters[i] = 0;
            }
        }
        return true;   // ACTIVE keeps being watched for idle-retract
    } else if (gs == CG_PENDING) {
        // Requester hasn't confirmed yet; abort if we're no longer idle. Race with the requester's
        // CAS(CG_PENDING→CG_GRANTED) is safe: only one wins.
        if (TrackedExpertDemand(req) ? SourceExpertRows(req) == 0u : IsProviderBusy()) {
            CoordGrantStatus expected = CG_PENDING;
            grant.status.compare_exchange_strong(expected, CG_ABORTED,
                cuda::memory_order_acq_rel, cuda::memory_order_acquire);
        }
        return true;   // waiting for confirm / may abort — revisit
    } else if (gs == CG_GRANTED) {
        if (s_txn_phase[i] == TXN_IDLE) {
            if (TrackedExpertDemand(req) ? SourceExpertRows(req) == 0u : IsProviderBusy()) {
                CoordGrantStatus expected = CG_GRANTED;
                grant.status.compare_exchange_strong(expected, CG_ABORTED,
                    cuda::memory_order_acq_rel, cuda::memory_order_acquire);
            } else {
                // GrantOP.propose_transport (D5.6): DirectWriteIntent executes synchronously via the
                // device peer store; a host-signal TransportAction is emitted and polled per pass.
                uint32_t gidx = (uint32_t)grant.type;
                bool direct = false;
                if (gidx < MAX_COORD_TYPE && g_grant_op_available[gidx] != 0u &&
                    g_grant_ops[gidx].propose_transport != nullptr) {
                    direct = g_grant_ops[gidx].propose_transport(&grant, &req);
                }
                if (direct) {
                    if (grant.xfer.bytes >= (1u << 20) && grant.xfer.dst != nullptr &&
                        grant.xfer.src != nullptr && s_direct_slot != nullptr) {
                        if (*s_direct_slot == UINT32_MAX) {
                            *s_direct_slot = i;   // whole Grant-daemon block performs the large copy
                        }
                    } else {
                        CoordDirectTransport(grant, req, swap_slot);   // advances past CG_GRANTED
                    }
                } else {
                    HostSignalRef ref = EmitTransportSignal(grant, req, req_dev, swap_slot);
                    if (ref.cell != 0xFFFFu) {
                        if (TrackedExpertDemand(req)) d_config.rt_cfg->expert_share_transports++;
                        grant.host_signal_cell       = ref.cell;
                        grant.host_signal_generation = ref.generation;
                        s_txn_phase[i] = TXN_HOSTWAIT;
                    }
                    // else queue full: stay TXN_IDLE, retry emit next pass
                }
            }
        } else if (s_txn_phase[i] == TXN_HOSTWAIT) {
            // Poll host-DMA completion one establish-burst per pass; yield when not yet done.
            CoordSegmentPolicy est = SegmentEstablish(grant.type);
            uint32_t budget = SegmentPollBudget(est);
            HostSignalRef ref{(uint16_t)grant.host_signal_cell, grant.host_signal_generation};
            bool done = false;
            for (uint32_t k = 0; k < budget && ShouldRun(); k++) {
                if (HostSignalDone(ref)) { done = true; break; }
                __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
            }
            if (done) { CompleteTransportSignal(grant, req, swap_slot); s_txn_phase[i] = TXN_IDLE; }
        }
        return true;   // transport in progress — revisit
    } else if (gs == CG_ABORTED) {
        CoordAbortHandler(grant, req, swap_slot);   // -> CG_EMPTY
        s_txn_phase[i] = TXN_IDLE;
        return false;
    } else if (gs == CG_REVOKED) {
        // Retraction as a resumable segment (steady_or_retract), one step per pass across three
        // sub-phases; chained ifs let a fast drain flow through in one pass while a slow one yields.
        if (s_txn_phase[i] == TXN_IDLE) {
            d_config.router_map->expert_to_devices[grant.expert_id][d_config.self_device_id] = 0u;
            __threadfence_system();
            s_txn_phase[i] = TXN_DRAINWAIT;
        }
        if (s_txn_phase[i] == TXN_DRAINWAIT) {
            CoordSegmentPolicy pol = SegmentSteadyOrRetract(grant.type);
            uint32_t budget = SegmentPollBudget(pol);
            bool drained = false;
            for (uint32_t k = 0; k < budget && ShouldRun(); k++) {
                if (RetractDrainDispatch(grant)) { drained = true; break; }
                __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
            }
            if (drained) s_txn_phase[i] = TXN_JOBWAIT;
        }
        if (s_txn_phase[i] == TXN_JOBWAIT) {
            CoordSegmentPolicy pol = SegmentSteadyOrRetract(grant.type);
            if (JobDrainStep(swap_slot, SegmentPollBudget(pol))) {
                req.status.store(CR_CANCELED, cuda::memory_order_release);
                ArmRequestBaton(d_config.peer_ready[grant.requester_device_id], req.urgency_layer,
                                (uint16_t)grant.cr_slot_idx, req.generation);
                __threadfence_system();
                d_config.local_sem->slots[swap_slot].status.store(SE_STALE, cuda::memory_order_release);
                d_config.local_sem->slots[swap_slot].status.store(SE_EMPTY, cuda::memory_order_release);
                d_config.drain_sig->expert_drain[grant.expert_id].store(0u, cuda::memory_order_release);
                __threadfence_system();
                grant.status.store(CG_EMPTY, cuda::memory_order_release);
                d_config.local_cgl->count.fetch_sub(1u, cuda::memory_order_release);
                s_txn_phase[i] = TXN_IDLE;
                return false;   // reclaimed — terminal
            }
        }
        return true;   // drain in progress — revisit
    }
    return true;
}

// Block 5 (D5.11 authoritative baton). Normal progress is baton-driven: the daemon processes the
// slots handed to it (producers + self-re-arm), then a BOUNDED audit slice (round-robin cursor,
// `coord_grant_audit_budget` slots/pass; 0 = full pool) as the backstop for any dropped baton — so
// the durable pool is no longer FULLY scanned each pass when the budget is set below the pool size.
// A slot left in-progress is self-re-armed to stay in the fast lane. Transport (host memcpy done)
// and retract (drain ack, active-job drain) are polled one segment-burst per pass — never a wedged
// block — so servicing one slot no longer stalls the others.
__device__ void CoordGrantTracker()
{
    const ThreadLayout t = LinearThreadLayout();

    __shared__ uint32_t s_idle_iters[GRANT_LIST_CAPACITY];
    __shared__ uint32_t s_txn_phase[GRANT_LIST_CAPACITY];
    __shared__ uint8_t  s_need[GRANT_LIST_CAPACITY];
    __shared__ uint8_t  s_done[GRANT_LIST_CAPACITY];
    __shared__ uint32_t s_audit_cursor;
    __shared__ uint32_t s_direct_slot;
    if (t.linear_id == 0) {
        for (uint32_t i = 0; i < GRANT_LIST_CAPACITY; i++) { s_idle_iters[i] = 0; s_txn_phase[i] = TXN_IDLE; }
        s_audit_cursor = 0u;
    }
    __syncthreads();

    __shared__ bool s_round_active;      // #134 per-round idle signal
    uint32_t backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
    uint32_t backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
    PollBackoff backoff = MakePollBackoff(backoff_base_ns);
    while (ShouldRun()) {
        if (t.linear_id == 0) s_round_active = false;
        __syncthreads();


        if (t.linear_id == 0) {
            for (uint32_t i = 0; i < GRANT_LIST_CAPACITY; i++) { s_need[i] = 0u; s_done[i] = 0u; }
            s_direct_slot = UINT32_MAX;

            // Fast lane: consume the baton ready set (producers incl. cross-device requesters).
            uint32_t baton_ready = 0u, baton_revoke = 0u;
            ConsumeGrantBatons(s_need, baton_ready, baton_revoke);
#ifdef TAPID_TEST_COORD
            if (d_config.rt_cfg != nullptr && (baton_ready || baton_revoke)) {
                d_config.rt_cfg->test_baton_ready_consumed  += baton_ready;
                d_config.rt_cfg->test_baton_revoke_consumed += baton_revoke;
                __threadfence_system();
            }
#endif
            for (uint32_t i = 0; i < GRANT_LIST_CAPACITY; i++) {
                if (!s_need[i]) continue;
                bool in_progress = ProcessGrantSlot(i, s_txn_phase, s_idle_iters, &s_direct_slot);
                s_done[i] = 1u;
                s_round_active = true;
                if (in_progress) ReArmGrantForward(i);   // self-baton: stay in the fast lane
            }

            // Bounded audit slice: backstop for any dropped baton. Round-robin cursor. Config: 0 (or
            // >= pool) = full coverage every pass (safe default, identical to the old scan); UINT32_MAX
            // = audit OFF (baton-only, exercised by the baton-authoritative test); else that many slots.
            uint32_t raw = d_config.rt_cfg->coord_grant_audit_budget;
            uint32_t budget;
            if (raw == UINT32_MAX)                         budget = 0u;                     // audit off
            else if (raw == 0u || raw > GRANT_LIST_CAPACITY) budget = GRANT_LIST_CAPACITY;  // full
            else                                          budget = raw;                     // bounded slice
            for (uint32_t k = 0; k < budget; k++) {
                uint32_t i = (s_audit_cursor + k) % GRANT_LIST_CAPACITY;
                if (s_done[i]) continue;
                if (d_config.local_cgl->slots[i].status.load(cuda::memory_order_acquire) == CG_EMPTY) {
                    s_txn_phase[i] = TXN_IDLE; continue;
                }
                bool in_progress = ProcessGrantSlot(i, s_txn_phase, s_idle_iters, &s_direct_slot);
                s_done[i] = 1u;
                if (in_progress) ReArmGrantForward(i);   // pull a baton-less in-progress slot into the fast lane
            }
            s_audit_cursor = (s_audit_cursor + budget) % GRANT_LIST_CAPACITY;
        }
        __syncthreads();

        if (s_direct_slot != UINT32_MAX) {
            CoordGrant& grant = d_config.local_cgl->slots[s_direct_slot];
            CoordRequest& req = d_config.peer_crq[grant.requester_device_id]->slots[grant.cr_slot_idx];
#ifdef TAPID_TEST_COORD
            uint32_t* mismatch_counter = nullptr;
            if (d_config.rt_cfg != nullptr) {
                if (t.linear_id == 0) {
                    d_config.rt_cfg->test_xport_large_bytes = (uint32_t)grant.xfer.bytes;
                    d_config.rt_cfg->test_xport_large_mismatches = 0u;
                }
                mismatch_counter = &d_config.rt_cfg->test_xport_large_mismatches;
            }
#else
            uint32_t* mismatch_counter = nullptr;
#endif
            __syncthreads();
            FencedPeerCopyBlock(grant.xfer.dst, grant.xfer.src, grant.xfer.bytes, t, mismatch_counter);
            __syncthreads();
            if (t.linear_id == 0) {
                CompleteDirectTransport(grant, req, grant.swap_slot_idx);
                s_round_active = true;
            }
        }
        __syncthreads();

        backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
        backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
        PollBackoffSleep(backoff, !s_round_active, backoff_base_ns, backoff_max_ns,
                         NANOSLEEP_POLL_GROWTH);
    }
}


// ======================================
// SDK-authored coordination protocols (dogfood, D6.2)
//
// ExpertShare (and the test protocols) register their leaves + descriptor through the same
// REGISTER_COORD_* macros a developer would use — no daemon edits, no `grant.type ==` fallback.
// The four coordination daemons dispatch purely through g_request_ops / g_grant_ops /
// g_coord_proto. Leaves are plain __device__ functions matching the ABI in buffer_types.cuh.
// ======================================

// Shared swap-region leaves: ExpertShare and every test protocol migrate an expert into the
// SwapExpertMap, so they share can_take (reject a duplicate in-flight expert) and claim
// (reserve SE_EMPTY -> SE_MIGRATING). A protocol with no swap region would ship different leaves.
__device__ bool CoordSwapCanTake(const CoordRequest* req)
{
    uint32_t expert_id = req->expert_id;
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

__device__ uint32_t CoordSwapClaim(CoordRequest* req, uint32_t req_dev, uint32_t req_slot)
{
    for (uint32_t i = 0; i < N_MAX_SWAP_EXPERT; i++) {
        SwapExpertStatus se_expected = SE_EMPTY;
        if (d_config.local_sem->slots[i].status.compare_exchange_strong(
                se_expected, SE_MIGRATING,
                cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
            d_config.local_sem->slots[i].id                  = req->expert_id;
            d_config.local_sem->slots[i].requester_device_id = req_dev;
            d_config.local_sem->slots[i].cr_slot_idx         = req_slot;
            d_config.local_sem->slots[i].offset              = (uint64_t)i * MATRIX_BYTES;
            return i;
        }
    }
    return UINT32_MAX;
}

// ExpertShare finalize = the real router-map publish (SwapStateActivator); retract_drain = the
// token-stream drain handshake (issue #48: DrainTokenQueue acks even when idle).
__device__ void ExpertShareFinalizeLeaf(CoordGrant* grant, CoordRequest* req, uint32_t swap_slot)
{
    SwapStateActivator(*grant, *req, swap_slot);
}

// Resumable one-step-per-scan drain (D5.5/D5.11): no longer a blocking while-loop. The leaf is
// idempotent across scans — it arms the drain on the first call (expert_drain 0 -> 1), then on
// each later call reports whether DrainTokenQueue has acked (2). Returns true only when acked;
// false means "still draining, resume next scan" (NOT shutdown — the caller owns ShouldRun()).
// Issue #48 still holds: DrainTokenQueue acks pending expert_drain[] even when its queue is idle.
__device__ bool ExpertShareRetractDrainLeaf(CoordGrant* grant)
{
    auto& d = d_config.drain_sig->expert_drain[grant->expert_id];
    uint32_t v = d.load(cuda::memory_order_acquire);
    if (v == 2u) return true;            // acked: drain complete
    if (v == 0u) {                       // not yet armed: arm this scan, then yield
        d.store(1u, cuda::memory_order_release);
        __threadfence_system();
    }
    return false;                        // armed / draining: resume next scan
}

// ExpertShare proposes the host-mediated TransportAction by default (cudaMemcpyPeerAsync of the
// weight matrix). Test mode can force DirectWriteIntent to exercise the 256 MiB-scale device-side
// parallel copy path without changing production transport selection.
__device__ bool ProposeTransportHostAction(CoordGrant*, CoordRequest*)
{
#ifdef TAPID_TEST_COORD
    return d_config.rt_cfg != nullptr && d_config.rt_cfg->test_xport_direct == 2u;
#else
    return false;
#endif
}

REGISTER_REQUEST_OP(ExpertShareReq, CoordType::ExpertShare, nullptr, nullptr, nullptr);
REGISTER_GRANT_OP(ExpertShareGrant, CoordType::ExpertShare,
                  CoordSwapCanTake, CoordSwapClaim, ProposeTransportHostAction,
                  ExpertShareFinalizeLeaf, ExpertShareRetractDrainLeaf);
REGISTER_COORD_PROTOCOL(ExpertShareProto, CoordType::ExpertShare, (CoordProtocol{
    CoordLifecycle::Persistent,
    CoordSegmentPolicy{CoordRunMode::BurstToMilestone,
                       CoordSegmentStop{(uint8_t)CR_FULFILLED, (uint8_t)CG_ACTIVE}, 64u, 2000000ull},
    CoordSegmentPolicy{CoordRunMode::OneReadyStep,
                       CoordSegmentStop{COORD_STOP_NONE, COORD_STOP_NONE}, 1u, 0ull}}));

#ifdef TAPID_TEST_COORD
// Test protocols share swap leaves; finalize advances the state machine and (for OneShot) writes
// the publish-before-reclaim marker; the substrate does the generic OneShot reclaim afterward.
__device__ void TestEchoFinalizeLeaf(CoordGrant* grant, CoordRequest* req, uint32_t swap_slot)
{
    TestEchoFinalize(*grant, *req, swap_slot);   // SE_ACTIVE -> CR_FULFILLED -> CG_ACTIVE
    uint32_t idx = (uint32_t)grant->type;
    if (idx < MAX_COORD_TYPE && g_coord_proto_available[idx] != 0u &&
        g_coord_proto[idx].lifecycle == CoordLifecycle::OneShot && d_config.rt_cfg != nullptr) {
        d_config.rt_cfg->test_coord_marker[0] = req->user[0];   // echoed cookie
        d_config.rt_cfg->test_coord_marker[2] = grant->expert_id;
        d_config.rt_cfg->test_coord_marker[3] += 1u;            // reclaim count
        __threadfence_system();
        d_config.rt_cfg->test_coord_marker[1] = d_config.self_device_id + 1u;  // publish flag last
        __threadfence_system();
    }
}

__device__ bool TestEchoRetractDrainLeaf(CoordGrant*) { return true; }

// Test protocols propose DirectWriteIntent when the host arms test_xport_direct, so the probe can
// exercise the device peer-store transport path (their synthetic xfer is empty, so it's cheap).
__device__ bool TestProposeTransport(CoordGrant*, CoordRequest*)
{
    return d_config.rt_cfg != nullptr && d_config.rt_cfg->test_xport_direct != 0u;
}

#define TAPID_REGISTER_TEST_COORD(tag, type, lifecycle_val)                                  \
    REGISTER_REQUEST_OP(tag##Req, type, nullptr, nullptr, nullptr);                          \
    REGISTER_GRANT_OP(tag##Grant, type, CoordSwapCanTake, CoordSwapClaim, TestProposeTransport, \
                      TestEchoFinalizeLeaf, TestEchoRetractDrainLeaf);                       \
    REGISTER_COORD_PROTOCOL(tag##Proto, type, (CoordProtocol{                                \
        lifecycle_val,                                                                       \
        CoordSegmentPolicy{CoordRunMode::BurstToMilestone,                                   \
            CoordSegmentStop{(uint8_t)CR_FULFILLED, (uint8_t)CG_ACTIVE}, 64u, 2000000ull},   \
        CoordSegmentPolicy{CoordRunMode::OneReadyStep,                                       \
            CoordSegmentStop{COORD_STOP_NONE, COORD_STOP_NONE}, 1u, 0ull}}))

TAPID_REGISTER_TEST_COORD(TestEcho,         CoordType::TestEcho,         CoordLifecycle::Persistent);
TAPID_REGISTER_TEST_COORD(OneShotEcho,      CoordType::OneShotEcho,      CoordLifecycle::OneShot);
TAPID_REGISTER_TEST_COORD(LayerEcho,        CoordType::LayerEcho,        CoordLifecycle::Persistent);
TAPID_REGISTER_TEST_COORD(LayerOneShotEcho, CoordType::LayerOneShotEcho, CoordLifecycle::OneShot);
#endif
