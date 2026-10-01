#include "core/shared/auxiliary.cuh"
#include "core/shared/device_config.cuh"
#include "core/device_side/worker/workers.cuh"
#include "core/shared/sop_registry.cuh"   // WorkerDescFor descriptor metadata
#include "core/device_side/daemon/scheduler_daemons.cuh" // Termination (S4 shadow violation stop)
#include "core/device_side/daemon/graph_orchestration.cuh"
#include "core/device_side/daemon/scheduler_daemons.cuh"  // CleanupTail
#include "core/shared/wo_marks.cuh"   // W1 handoff marks (TAPID_WO_MARKS only)
#include "core/shared/sb_live_mask.cuh"  // live-ScoreBoard bitmask (TAPID_SB_LIVE_MASK only)

#ifdef TAPID_WO_MARKS
// W1 marks storage (measurement only). Read back by the pyshim through
// cudaGetSymbolAddress on a non-blocking stream; see include/core/shared/wo_marks.cuh.
__device__ tapid::wo::Marks g_wo_marks;

__device__ __forceinline__ uint32_t WoOff(uint64_t t, uint64_t base)
{
    if (t == 0u || t < base) return tapid::wo::kNone32;
    const uint64_t d = t - base;
    return d >= (uint64_t)tapid::wo::kNone32 ? tapid::wo::kNone32 - 1u : (uint32_t)d;
}

__device__ __forceinline__ uint16_t WoSat16(uint32_t v)
{
    return v > 0xFFFFu ? (uint16_t)0xFFFFu : (uint16_t)v;
}
#endif

extern __constant__ DeviceConfig d_config;

#ifdef TAPID_TEST_CORE_PROFILE
__device__ void CoreWorkerObserveIdle(uint32_t worker_id)
{
    CoreProfile* profile = d_config.core_profile;
    if (!CoreProfileEnabled(profile)) return;
    CoreWorkerProfile& worker = profile->workers[worker_id];
    if (profile->capture_start_ns != 0u && profile->capture_end_ns != 0u) {
        if (worker.tracker.state != CoreWorkerState::Inactive) {
            CoreStateClose(worker.tracker, worker.states, profile->capture_end_ns);
            worker.tracker.state = CoreWorkerState::Inactive;
            worker.tracker.entered_ns = 0u;
        }
        worker.last_retirement_ns = 0u;
        return;
    }
    if (!CoreProfileCaptureActive(profile)) return;
    const CoreWorkerState desired =
        profile->active_waitlist_jobs.load(cuda::memory_order_relaxed) != 0u
            ? CoreWorkerState::ReadyQueuesEmptyWaitListNonempty
            : CoreWorkerState::ReadyQueuesEmptyWaitListEmpty;
    if (worker.tracker.state != desired || worker.tracker.entered_ns == 0u) {
        CoreStateEnter(worker.tracker, worker.states, desired, TapidGlobalClockNs());
    }
}

__device__ uint64_t CoreWorkerOnDequeue(
    uint32_t worker_id, const Job& job, bool from_promotion)
{
    CoreProfile* profile = d_config.core_profile;
    if (!CoreProfileCaptureActive(profile)) return 0u;
    CoreWorkerProfile& worker = profile->workers[worker_id];
    CoreWorkerOpProfile& op = worker.op[(uint8_t)job.func_type];
    op.jobs_seen = CoreSaturatingAdd(op.jobs_seen, 1u);
    const bool sampled = (job.job_id % CORE_PROFILE_WORKER_SAMPLE_RATE) == 0u;
    const bool closes_empty_state =
        worker.tracker.state == CoreWorkerState::ReadyQueuesEmptyWaitListEmpty ||
        worker.tracker.state == CoreWorkerState::ReadyQueuesEmptyWaitListNonempty;
    if (!sampled && worker.last_retirement_ns == 0u && !closes_empty_state) {
        return 0u;
    }
    const uint64_t now_ns = TapidGlobalClockNs();
    if (worker.last_retirement_ns != 0u && now_ns >= worker.last_retirement_ns) {
        CoreDurationAdd(
            worker.op[worker.last_retired_func].retirement_to_next_dequeue,
            now_ns - worker.last_retirement_ns);
        worker.last_retirement_ns = 0u;
    }
    if (closes_empty_state) {
        CoreStateEnter(
            worker.tracker, worker.states, CoreWorkerState::Inactive, now_ns);
    }
    (void)from_promotion;
    return sampled ? now_ns : 0u;
}

__device__ uint64_t CoreWorkerOnDispatch(
    uint32_t worker_id, const Job& job, uint64_t dequeued_ns)
{
    CoreProfile* profile = d_config.core_profile;
    if (!CoreProfileCaptureActive(profile)) return 0u;

    // Issue #143 Phase 0: per-op device-wide concurrent CTA counter.
    // Increment for ALL jobs (not just sampled) so the peak reflects
    // true concurrency. Decremented in CoreWorkerOnBodyComplete.
    const uint8_t func = (uint8_t)job.func_type;
    if (func < CORE_PROFILE_FUNC_CAPACITY) {
        uint32_t v = profile->concurrent_ctas[func].fetch_add(
            1u, cuda::memory_order_relaxed) + 1u;
        atomicMax(reinterpret_cast<unsigned int*>(
                      &profile->peak_concurrent_ctas[func]),
                  v);
    }

    const uint64_t now = TapidGlobalClockNs();

    // Issue #172 PR1: claim this epoch's first body start exactly once with a
    // zero-to-timestamp CAS (reset by InitScoreboard).
    const uint16_t scoreboard_index = CoreLookupScoreboardIndex(profile, job.sb);
    if (scoreboard_index != UINT16_MAX && scoreboard_index < N_TOKEN_BUFFER) {
        CoreScoreboardProfile& scoreboard = profile->scoreboards[scoreboard_index];
        unsigned long long* slot = reinterpret_cast<unsigned long long*>(
            &scoreboard.first_job_start_ns);
        unsigned long long expected = 0ull;
        atomicCAS(slot, expected, (unsigned long long)now);
    }

    if (dequeued_ns == 0u) return 0u;
    CoreWorkerProfile& worker = profile->workers[worker_id];
    CoreWorkerOpProfile& op = worker.op[(uint8_t)job.func_type];
    CoreDurationAdd(op.dequeue_to_dispatch,
                    now >= dequeued_ns ? now - dequeued_ns : 0u);
    return now;
}

__device__ uint64_t CoreWorkerOnBodyComplete(
    uint32_t worker_id, const Job& job, uint64_t body_start_ns)
{
    CoreProfile* profile = d_config.core_profile;
    if (!CoreProfileCaptureActive(profile)) return 0u;

    // Issue #143 Phase 0: decrement the concurrent CTA counter.
    const uint8_t func = (uint8_t)job.func_type;
    if (func < CORE_PROFILE_FUNC_CAPACITY) {
        profile->concurrent_ctas[func].fetch_sub(
            1u, cuda::memory_order_relaxed);
    }

    const uint64_t now = TapidGlobalClockNs();

    // Issue #172 PR1: advance this epoch's last body end (atomic-max).
    const uint16_t scoreboard_index = CoreLookupScoreboardIndex(profile, job.sb);
    if (scoreboard_index != UINT16_MAX && scoreboard_index < N_TOKEN_BUFFER) {
        atomicMax(reinterpret_cast<unsigned long long*>(
                      &profile->scoreboards[scoreboard_index].last_job_end_ns),
                  now);
    }

    if (body_start_ns == 0u) return 0u;
    CoreWorkerProfile& worker = profile->workers[worker_id];
    CoreWorkerOpProfile& op = worker.op[(uint8_t)job.func_type];
    CoreDurationAdd(op.body, now >= body_start_ns ? now - body_start_ns : 0u);
    if (op.first_start_ns == 0u || body_start_ns < op.first_start_ns) {
        op.first_start_ns = body_start_ns;
    }
    if (now > op.last_end_ns) op.last_end_ns = now;
    const uint64_t rows = job.output_row_end - job.output_row_beg;
    const uint64_t cols = job.output_col_end - job.output_col_beg;
    op.output_elements = CoreSaturatingAdd(op.output_elements, rows * cols);
    op.mnk = CoreSaturatingAdd(op.mnk, rows * cols * (uint64_t)job.inner_dim);
    return now;
}

__device__ void CoreWorkerOnRetirement(
    uint32_t worker_id, const Job& job, uint64_t body_end_ns)
{
    CoreProfile* profile = d_config.core_profile;
    if (!CoreProfileCaptureActive(profile) || body_end_ns == 0u) return;
    const uint64_t now = TapidGlobalClockNs();
    CoreWorkerProfile& worker = profile->workers[worker_id];
    CoreDurationAdd(
        worker.op[(uint8_t)job.func_type].retirement,
        now >= body_end_ns ? now - body_end_ns : 0u);
    worker.last_retirement_ns = now;
    worker.last_retired_func = (uint8_t)job.func_type;
}

__device__ void CorePublishDependencyReady(const Job& job)
{
    CoreProfile* profile = d_config.core_profile;
    if (!CoreProfileCaptureActive(profile)) return;
    const uint16_t scoreboard_index = CoreLookupScoreboardIndex(profile, job.sb);
    if (scoreboard_index == UINT16_MAX || scoreboard_index >= N_TOKEN_BUFFER ||
        job.stage_idx >= MAX_PIPELINE_STAGES || job.job_id >= MAX_JOBS_PER_STAGE ||
        job.completion_row >= MAX_COMPLETION_ROW_GROUPS ||
        job.completion_col >= MAX_COMPLETION_COL_GROUPS) {
        return;
    }
    const unsigned long long now = (unsigned long long)TapidGlobalClockNs();
    CoreScoreboardProfile& scoreboard = profile->scoreboards[scoreboard_index];
    // Only the dependency declared by this completed stage can gate the next
    // stage. Publishing all four forms cost four global 64-bit atomics per job;
    // the Qwen SOPs use exactly one of RowStripe/FullBarrier at each boundary.
    switch (job.sb->stage_directive[job.stage_idx].dep) {
        case StageDependency::TileLocal:
            atomicMax((unsigned long long*)
                          &scoreboard.tile_ready_ns[job.stage_idx][job.job_id], now);
            break;
        case StageDependency::RowStripe:
            atomicMax((unsigned long long*)
                          &scoreboard.row_ready_ns[job.stage_idx][job.completion_row], now);
            break;
        case StageDependency::FullBarrier:
        default:
            atomicMax((unsigned long long*)
                          &scoreboard.stage_ready_ns[job.stage_idx], now);
            break;
    }
    __threadfence();
}
#endif

// HBM word only (#161). Every thread of every CTA evaluates this every round, so
// it must never touch host-mapped memory: the pinned stop_flag is the host's copy.
__device__ bool ShouldRun()
{
    return d_config.stop_word->load(cuda::memory_order_acquire) == 0;
}



// One atomic. The four per-stage completion counters this used to bump existed
// for the promoter's readiness test; the graph resolves dependencies through
// DynamicListState::deps instead, so they were being paid for on every job and
// read by nobody. The batch counter stays: CleanupTail's trigger is checked
// against it and SampleHealth samples it.
__device__ void MarkJobFinished(const Job& job)
{
#ifdef TAPID_TEST_CORE_PROFILE
    CorePublishDependencyReady(job);
#endif
    job.sb->n_jobs_finished.fetch_add(1u, cuda::memory_order_release);
}

// Step 4: semantic expert lookup left the worker — JobIssuer resolves weights
// via ResolveExpertWeightById (src/core/device_side/daemon/scheduler_daemons.cu) and stamps Job.wt[].
__device__ void PersistentCore(uint32_t worker_id)
{
    (*d_config.wsb)[worker_id].status.store(W_INITIALIZED, cuda::memory_order_release);
    const ThreadLayout t = LinearThreadLayout();
    __shared__ Job s_j;
    __shared__ tapid::graph::DynamicJob s_dynamic_job;
    __shared__ bool s_dequeued;
    __shared__ bool s_sop_complete;
    __shared__ uint32_t s_swap_slot;
#ifdef TAPID_TEST_CORE_PROFILE
    __shared__ bool s_from_promotion;
    __shared__ uint64_t s_dequeue_ns;
    __shared__ uint64_t s_body_start_ns;
    __shared__ uint64_t s_body_end_ns;
    uint32_t profile_idle_poll = 0u;
#endif
#ifdef TAPID_WO_MARKS
    // Thread-0 staging for one JobRec. Shared, not registers, so nothing new is
    // live across WorkerDispatch.
    __shared__ uint64_t s_wo_t_acq, s_wo_t_start, s_wo_t_end, s_wo_t_retire;
    __shared__ uint64_t s_wo_t_pub, s_wo_iter_end;
    __shared__ uint32_t s_wo_c_acq, s_wo_c_start, s_wo_c_end, s_wo_c_retire;
    __shared__ uint32_t s_wo_idx, s_wo_empty, s_wo_over, s_wo_pub_lo, s_wo_pub_n;
    __shared__ uint32_t s_wo_sb;
    __shared__ uint64_t s_wo_t_marked, s_wo_t_listdone, s_wo_t_clear, s_wo_t_total;
    __shared__ uint32_t s_wo_c_sweep, s_wo_c_fail;
    __shared__ uint32_t s_wo_c_top, s_wo_c_inuse, s_wo_c_pop, s_wo_c_fadd, s_wo_c_ptr0;
    if (t.linear_id == 0) {
        s_wo_idx = g_wo_marks.job_count[worker_id % tapid::wo::kWorkers];
        s_wo_empty = 0u;
        s_wo_over = 0u;
        s_wo_iter_end = WoNow();
    }
#endif

#ifdef TAPID_SB_LIVE_MASK
    uint32_t sb_sweep_count = 0u;
#endif
    uint32_t sb_rotation = d_config.sb_size == 0u
                               ? 0u : worker_id % (uint32_t)d_config.sb_size;

    // No idle sleep (#161 follow-up). An empty poll goes straight back to the
    // ScoreBoard sweep. The #130 backoff existed because every idle round paid a
    // host-mapped stop_flag acquire on all 256 threads, which stalled the whole
    // device; with ShouldRun() on an HBM word the round touches HBM only, and the
    // #161 A/B measured a 64 ns ceiling (backoff off) FASTER than 1 ms. Keep it that
    // way: nothing on this loop may read host-mapped memory, and a sleep here only
    // delays the worker's reaction to a newly unlocked list.
    while (ShouldRun()) {
        if (t.linear_id == 0) {
#ifdef TAPID_WO_MARKS
            const uint32_t wo_c_top = (uint32_t)clock64();
            uint32_t wo_c_inuse = 0u;
            uint32_t wo_c_ptr0 = 0u;
#endif
            (*d_config.wsb)[worker_id].status.store(W_FETCHING_JOB, cuda::memory_order_release);
            s_dequeued = false;
            s_sop_complete = false;
#ifdef TAPID_TEST_CORE_PROFILE
            s_from_promotion = false;
#endif
            const uint32_t n_sb = (uint32_t)d_config.sb_size;
            const uint32_t scan_start = sb_rotation;
#ifdef TAPID_SB_LIVE_MASK
            // Probe only boards whose live bit is set; every 64th sweep is a
            // full scan (see core/shared/sb_live_mask.cuh).
            const bool sb_full_scan = (sb_sweep_count++ & 63u) == 0u;
            const uint32_t sb_live = sb_full_scan ? 0xFFFFFFFFu : SbLiveLoad();
#endif
#ifdef TAPID_WO_MARKS
            tapid::graph::WoGraphInfo wo_acq{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            const uint32_t wo_c_sweep0 = (uint32_t)clock64();
            uint32_t wo_c_fail = 0u;
#endif
            for (uint32_t probe = 0u; probe < n_sb && !s_dequeued; probe++) {
                const uint32_t sb_idx = (scan_start + probe) % n_sb;
#ifdef TAPID_SB_LIVE_MASK
                // Skip a dead board before touching its pointer: after the
                // mask's acquire load the pointer table is not an L1 hit.
                if (((sb_live >> (sb_idx & 31u)) & 1u) == 0u) continue;
#endif
                ScoreBoard* sb = d_config.sb[sb_idx];
#ifdef TAPID_WO_MARKS
                // Branch on the loaded pointer, then read the clock with a memory
                // clobber: the stamp is ordered after this load, which itself waits
                // for the W_FETCHING_JOB release store's fence. With the live mask
                // the first pointer loaded is the first live board's.
                if (wo_c_ptr0 == 0u && sb != nullptr) {
                    uint64_t c_ = 0;
                    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory");
                    wo_c_ptr0 = (uint32_t)c_;
                }
#endif
                if (sb == nullptr ||
                    sb->in_use.load(cuda::memory_order_acquire) != 1u) {
                    continue;
                }
#ifdef TAPID_WO_MARKS
                const uint32_t wo_c_probe0 = (uint32_t)clock64();
                wo_c_inuse = wo_c_probe0;
#endif
                if (sb->dynamic_graph == nullptr ||
                    !tapid::graph::AcquireDynamicJob(
                        *sb->dynamic_graph, worker_id, &s_dynamic_job
#ifdef TAPID_WO_MARKS
                        , &wo_acq
#endif
                        )) {
#ifdef TAPID_WO_MARKS
                    wo_c_fail += (uint32_t)clock64() - wo_c_probe0;
#endif
                    continue;
                }
#ifdef TAPID_WO_MARKS
                s_wo_t_acq = WoNow();
                s_wo_c_acq = (uint32_t)clock64();
                s_wo_sb = sb_idx;
                s_wo_c_sweep = s_wo_c_acq - wo_c_sweep0;
                s_wo_c_fail = wo_c_fail;
                s_wo_c_top = wo_c_top;
                s_wo_c_inuse = wo_c_inuse;
                s_wo_c_pop = wo_acq.c_pop;
                s_wo_c_fadd = wo_acq.c_fadd;
                s_wo_c_ptr0 = wo_c_ptr0;
#endif
                if (d_config.node_rt == nullptr ||
                    sb_idx >= (uint32_t)d_config.sb_size ||
                    s_dynamic_job.group_idx >= d_config.node_rt[sb_idx].n_stages) {
                    printf("[gpu%u worker%u] graph derive failed for sb %u list %u tile %u\n",
                           d_config.self_device_id, worker_id, sb_idx,
                           s_dynamic_job.list_idx, s_dynamic_job.job_idx);
                    Termination(nullptr, D_ERROR, D_GRAPH_SHADOW_MISMATCH);
                    s_dequeued = false;
                    break;
                }
                const tapid::graph::DynamicGroupState& dynamic_group =
                    sb->dynamic_graph->groups[s_dynamic_job.group_idx];
                s_j = d_config.node_rt[sb_idx].proto[s_dynamic_job.group_idx];
                s_j.job_id =
                    (s_dynamic_job.list_idx - dynamic_group.list_base) *
                        dynamic_group.shape.jobs_per_row_tile +
                    s_dynamic_job.job_idx;
                s_j.output_row_beg = s_dynamic_job.rect.row_beg;
                s_j.output_row_end = s_dynamic_job.rect.row_end;
                s_j.output_col_beg = s_dynamic_job.rect.col_beg;
                s_j.output_col_end = s_dynamic_job.rect.col_end;
                s_j.completion_row =
                    (uint16_t)(s_dynamic_job.list_idx - dynamic_group.list_base);
                s_j.completion_col = (uint16_t)s_dynamic_job.job_idx;
                s_j.dependency_tile = 0u;
                s_j.dependency_row = 0u;
                s_j.dependency_col = 0u;
                sb_rotation = n_sb == 0u ? 0u : (sb_idx + 1u) % n_sb;
                s_dequeued = true;
            }
#ifdef TAPID_WO_MARKS
            if (!s_dequeued) {
                if (wo_acq.overshoot != 0u) s_wo_over++;
                else s_wo_empty++;
            }
#endif
#ifdef TAPID_TEST_CORE_PROFILE
            if (!s_dequeued) {
                // Preserve a cheap runtime-Off control while still noticing a
                // newly armed capture within a bounded number of idle polls.
                if ((profile_idle_poll++ & 63u) == 0u) {
                    CoreWorkerObserveIdle(worker_id);
                }
            }
#endif
            if (s_dequeued) {
#ifdef TAPID_TEST_CORE_PROFILE
                s_dequeue_ns = CoreWorkerOnDequeue(
                    worker_id, s_j, s_from_promotion);
#endif
                // Step 4: operands are pre-stamped by JobIssuer/JobDecoder. The
                // worker wrapper materializes TileCtx and invokes bodies; it never
                // performs semantic expert-map lookup.
                s_swap_slot = s_j.weight_swap_slot;
                if (s_j.n_wt > 0u && s_j.wt[0] == nullptr) {
                    printf("[gpu%u worker%u] WorkerOP weight not available for func %u\n",
                        d_config.self_device_id, worker_id, (uint32_t)s_j.func_type);
                    s_dequeued = false;
                }
            }
        }

        __syncthreads();
        if (!s_dequeued) continue;

        if (t.linear_id == 0) {
            (*d_config.wsb)[worker_id].status.store(W_JOB_FETCHED, cuda::memory_order_release);
            s_j.sb->active_workers[worker_id] = 1;
            __threadfence();
#ifdef TAPID_TEST_CORE_PROFILE
            s_body_start_ns = CoreWorkerOnDispatch(worker_id, s_j, s_dequeue_ns);
#endif
#ifdef TAPID_WO_MARKS
            s_wo_c_start = (uint32_t)clock64();
            s_wo_t_start = WoNow();
#endif
        }
        bool job_done = WorkerDispatch(s_j.func_type, &s_j, t);
        const bool all_job_done = __syncthreads_and(job_done);
#ifdef TAPID_WO_MARKS
        if (t.linear_id == 0) {
            s_wo_t_end = WoNow();
            s_wo_c_end = (uint32_t)clock64();
        }
#endif
#ifdef TAPID_TEST_CORE_PROFILE
        if (t.linear_id == 0) {
            s_body_end_ns = CoreWorkerOnBodyComplete(
                worker_id, s_j, s_body_start_ns);
        }
#endif
        if (!all_job_done) {
            if (t.linear_id == 0) {
                (*d_config.wsb)[worker_id].status.store(W_ERROR, cuda::memory_order_release);
                (*d_config.wsb)[worker_id].return_code.store(W_FAILED_TO_FINISH_A_JOB, cuda::memory_order_release);
                s_j.sb->active_workers[worker_id] = 0;
            }
            return;
        }
        __syncthreads();
        if (t.linear_id == 0) {
            // Step 4.5 (#30): a WriteRemote job's payload/sidecar stores went to PEER
            // memory. Make them system-visible BEFORE completion accounting, so the SBW's
            // acquire of n_jobs_finished + its own system fence orders the remote B_READY
            // flip after every routed row has landed.
            // 5a substrate pull-forward (2026-07-07): a LocalScatter job's per-key stores
            // went to a LOCAL slab at per-key offsets (the regroup). Same store+fence
            // discipline as FencedPeerStore — system-fence before completion so the
            // scattered rows are visible before the SBW B_READY flip (a later remote
            // reader via P2P, or a local next stage, sees a consistent scatter).
            if (s_j.out_mode == OutMode::WriteRemote ||
                s_j.out_mode == OutMode::LocalScatter) {
                __threadfence_system();
            }
            (*d_config.wsb)[worker_id].status.store(W_JOB_DONE, cuda::memory_order_release);
            MarkJobFinished(s_j);
#ifdef TAPID_WO_MARKS
            s_wo_t_marked = WoNow();
#endif
            // S6: exactly one CTA per batch gets SopComplete, and it owns the
            // ordered cleanup. Broadcast the verdict so the whole CTA can run
            // it — the 68 MiB BufferCleaner inside must stay parallel.
#ifdef TAPID_WO_MARKS
            tapid::graph::WoGraphInfo wo_ret{0u, 0xFFFFFFFFu, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#endif
            s_sop_complete = s_j.sb->dynamic_graph != nullptr &&
                tapid::graph::RetireDynamicJob(
                    *s_j.sb->dynamic_graph, s_dynamic_job
#ifdef TAPID_WO_MARKS
                    , &wo_ret
#endif
                    );
#ifdef TAPID_WO_MARKS
            s_wo_t_pub = wo_ret.pub_ns;
            s_wo_pub_lo = wo_ret.pub_lo;
            s_wo_pub_n = wo_ret.pub_n;
            s_wo_t_listdone = wo_ret.listdone_ns;
            s_wo_t_clear = wo_ret.clear_ns;
            s_wo_t_total = wo_ret.total_ns;
#endif
            // Release the claim HERE, while this board is still ours. Doing it
            // after CleanupTail would write into a board the issuer may already
            // have re-claimed, and the claim's only remaining consumer is the
            // watchdog's "a worker is executing a body" test — which a board
            // that has reached finished == expected is no longer subject to.
            __threadfence();
            s_j.sb->active_workers[worker_id] = 0;
            (*d_config.wsb)[worker_id].heartbeat.fetch_add(1u, cuda::memory_order_release);
            if (s_swap_slot != JOB_WEIGHT_SWAP_NONE) {
                d_config.local_sem->slots[s_swap_slot].n_act_job
                    .fetch_sub(1u, cuda::memory_order_release);
            }
#ifdef TAPID_TEST_CORE_PROFILE
            CoreWorkerOnRetirement(worker_id, s_j, s_body_end_ns);
#endif
#ifdef TAPID_WO_MARKS
            s_wo_c_retire = (uint32_t)clock64();
            s_wo_t_retire = WoNow();
#endif
        }
        __syncthreads();
        if (s_sop_complete) {
            CleanupTail(s_j.sb, t);
        }
#ifdef TAPID_WO_MARKS
        if (t.linear_id == 0) {
            const uint64_t now = WoNow();
            const uint64_t base = s_wo_t_acq;
            tapid::wo::JobRec r;
            r.t_acq = base;
            r.d_start = WoOff(s_wo_t_start, base);
            r.d_end = WoOff(s_wo_t_end, base);
            r.d_retire = WoOff(s_wo_t_retire, base);
            r.d_pub = WoOff(s_wo_t_pub, base);
            r.d_cleanup_end = s_sop_complete ? WoOff(now, base) : tapid::wo::kNone32;
            r.d_idle = base >= s_wo_iter_end
                           ? (uint32_t)min(base - s_wo_iter_end,
                                           (uint64_t)tapid::wo::kNone32 - 1u)
                           : 0u;
            r.cyc_acq_start = s_wo_c_start - s_wo_c_acq;
            r.cyc_end_retire = s_wo_c_retire - s_wo_c_end;
            r.sb = (uint16_t)s_wo_sb;
            r.group = (uint16_t)s_dynamic_job.group_idx;
            r.list = (uint16_t)s_dynamic_job.list_idx;
            r.job = (uint16_t)s_dynamic_job.job_idx;
            r.pub_lo = (uint16_t)s_wo_pub_lo;
            r.pub_n = (uint16_t)s_wo_pub_n;
            r.n_empty = WoSat16(s_wo_empty);
            r.n_overshoot = WoSat16(s_wo_over);
            r.d_marked = WoOff(s_wo_t_marked, base);
            r.d_listdone = WoOff(s_wo_t_listdone, base);
            r.d_clear = WoOff(s_wo_t_clear, base);
            r.d_total = WoOff(s_wo_t_total, base);
            r.cyc_sweep = s_wo_c_sweep;
            r.cyc_sweep_fail = s_wo_c_fail;
            r.cyc_top_inuse = s_wo_c_inuse - s_wo_c_top;
            r.cyc_inuse_pop = s_wo_c_pop - s_wo_c_inuse;
            r.cyc_pop_fadd = s_wo_c_fadd - s_wo_c_pop;
            r.cyc_fadd_acq = s_wo_c_acq - s_wo_c_fadd;
            r.cyc_top_ptr0 = s_wo_c_ptr0 != 0u ? s_wo_c_ptr0 - s_wo_c_top : 0u;
            r._pad[0] = 0u;
            r._pad[1] = 0u;
            r._pad[2] = 0u;
            const uint32_t w = worker_id % tapid::wo::kWorkers;
            const uint32_t slot = s_wo_idx % tapid::wo::kJobCap;
            const uint4* src = reinterpret_cast<const uint4*>(&r);
            uint4* dst = reinterpret_cast<uint4*>(&g_wo_marks.job[w][slot]);
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
            dst[4] = src[4];
            dst[5] = src[5];
            dst[6] = src[6];
            s_wo_idx++;
            g_wo_marks.job_count[w] = s_wo_idx;
            s_wo_empty = 0u;
            s_wo_over = 0u;
            s_wo_iter_end = now;
        }
#endif
        __syncthreads();
    }
    if (t.linear_id == 0) {
        (*d_config.wsb)[worker_id].status.store(W_RETURNED, cuda::memory_order_release);
        (*d_config.wsb)[worker_id].return_code.store(W_END_BY_STOP_FLAG, cuda::memory_order_release);
    }
}
