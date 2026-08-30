#include "auxiliary.cuh"
#include "device_config.cuh"
#include "workers.cuh"
#include "sop_registry.cuh"   // WorkerDescFor descriptor metadata
#include "scheduler_daemons.cuh" // Termination (S4 shadow violation stop)
#include "graph_orchestration.cuh"
#include "scheduler_daemons.cuh"  // CleanupTail

extern __constant__ DeviceConfig d_config;

#ifdef TAPID_TEST_CORE_PROFILE
__device__ void CoreWorkerAcknowledgeReset(
    uint32_t& reset_epoch_seen, uint64_t& capture_seen,
    bool& fleet_idle_member)
{
    CoreProfile* profile = d_config.core_profile;
    if (profile == nullptr) return;
    const uint32_t epoch = profile->reset_epoch.load(cuda::memory_order_acquire);
    if (epoch == reset_epoch_seen) return;
    // Everything this worker wrote to the old sidecar precedes its ack. The
    // host does not replace the blob until all production workers acknowledge.
    __threadfence();
    reset_epoch_seen = epoch;
    capture_seen = 0u;
    fleet_idle_member = true;
    profile->reset_acks.fetch_add(1u, cuda::memory_order_release);
}

__device__ void CoreWorkerObserveIdle(
    uint32_t worker_id, uint64_t& capture_seen, bool& fleet_idle_member)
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
    if (capture_seen != profile->capture_start_ns) {
        capture_seen = profile->capture_start_ns;
        fleet_idle_member = true;
    }
    const CoreWorkerState desired =
        profile->active_waitlist_jobs.load(cuda::memory_order_relaxed) != 0u
            ? CoreWorkerState::ReadyQueuesEmptyWaitListNonempty
            : CoreWorkerState::ReadyQueuesEmptyWaitListEmpty;
    uint64_t now_ns = 0u;
    if (!fleet_idle_member) {
        now_ns = TapidGlobalClockNs();
        CoreFleetIdleEnter(profile, now_ns);
        fleet_idle_member = true;
    }
    if (worker.tracker.state != desired || worker.tracker.entered_ns == 0u) {
        if (now_ns == 0u) now_ns = TapidGlobalClockNs();
        CoreStateEnter(worker.tracker, worker.states, desired, now_ns);
    }
}

__device__ uint64_t CoreWorkerOnDequeue(
    uint32_t worker_id, const Job& job, bool from_promotion,
    uint64_t& capture_seen, bool& fleet_idle_member)
{
    CoreProfile* profile = d_config.core_profile;
    if (!CoreProfileCaptureActive(profile)) return 0u;
    CoreWorkerProfile& worker = profile->workers[worker_id];
    if (capture_seen != profile->capture_start_ns) {
        capture_seen = profile->capture_start_ns;
        fleet_idle_member = true;
    }
    CoreWorkerOpProfile& op = worker.op[(uint8_t)job.func_type];
    op.jobs_seen = CoreSaturatingAdd(op.jobs_seen, 1u);
    const bool sampled = (job.job_id % CORE_PROFILE_WORKER_SAMPLE_RATE) == 0u;
    const bool closes_empty_state =
        worker.tracker.state == CoreWorkerState::ReadyQueuesEmptyWaitListEmpty ||
        worker.tracker.state == CoreWorkerState::ReadyQueuesEmptyWaitListNonempty;
    const bool leaves_idle_fleet = fleet_idle_member;
    if (!sampled && worker.last_retirement_ns == 0u && !closes_empty_state &&
        !leaves_idle_fleet) {
        return 0u;
    }
    const uint64_t now_ns = TapidGlobalClockNs();
    if (leaves_idle_fleet) {
        CoreFleetIdleLeave(profile, now_ns);
        fleet_idle_member = false;
    }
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
    uint32_t worker_id, const Job& job, uint64_t dequeued_ns,
    bool* dispatch_counted, uint16_t* scoreboard_index)
{
    *dispatch_counted = false;
    *scoreboard_index = UINT16_MAX;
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
        *dispatch_counted = true;
    }
    const uint16_t found_scoreboard = CoreLookupScoreboardIndex(profile, job.sb);
    if (found_scoreboard != UINT16_MAX && found_scoreboard < N_TOKEN_BUFFER) {
        CoreScoreboardWorkerEnter(profile->scoreboards[found_scoreboard]);
        *scoreboard_index = found_scoreboard;
    }

    if (dequeued_ns == 0u) return 0u;
    const uint64_t now = TapidGlobalClockNs();
    CoreWorkerProfile& worker = profile->workers[worker_id];
    CoreWorkerOpProfile& op = worker.op[(uint8_t)job.func_type];
    CoreDurationAdd(op.dequeue_to_dispatch,
                    now >= dequeued_ns ? now - dequeued_ns : 0u);
    return now;
}

__device__ uint64_t CoreWorkerOnBodyComplete(
    uint32_t worker_id, const Job& job, uint64_t body_start_ns,
    bool dispatch_counted, uint16_t scoreboard_index)
{
    CoreProfile* profile = d_config.core_profile;
    if (profile == nullptr) return 0u;

    // Balance the exact dispatch that produced this token even if capture end
    // or mode Off was published while the body was running. Reset waits for
    // every worker acknowledgement before replacing these counters.
    const uint8_t func = (uint8_t)job.func_type;
    if (dispatch_counted && func < CORE_PROFILE_FUNC_CAPACITY) {
        profile->concurrent_ctas[func].fetch_sub(
            1u, cuda::memory_order_relaxed);
    }
    if (scoreboard_index != UINT16_MAX && scoreboard_index < N_TOKEN_BUFFER) {
        CoreScoreboardWorkerLeave(profile->scoreboards[scoreboard_index]);
    }

    if (!CoreProfileCaptureActive(profile) || body_start_ns == 0u) return 0u;
    const uint64_t now = TapidGlobalClockNs();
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
        case StageDependency::CrossStripe:
            atomicMax((unsigned long long*)
                          &scoreboard.row_ready_ns[job.stage_idx][job.completion_row], now);
            atomicMax((unsigned long long*)
                          &scoreboard.col_ready_ns[job.stage_idx][job.completion_col], now);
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

__device__ bool ShouldRun()
{
    return d_config.stop_flag->load(cuda::memory_order_acquire) == 0;
}



// ---- S4: shadow completion-driven scheduling ------------------------------
// Written only on a violation, then printed once. A trace ring entry per job
// would change the very timing this is trying to validate.
__device__ uint32_t g_graph_retire_violations = 0u;
__device__ uint32_t g_graph_retire_reported = 0u;

// Runs AFTER MarkJobFinished, so the legacy counters already include this job.
// Two properties are checked, and they are exactly the two that have to hold
// before S5 can delete the promoter:
//   1. the graph's unlocked set is a SUPERSET of what the promoter actually
//      promoted — every job the legacy path ran must belong to a list the
//      graph had already unlocked (deps == 0). A job running on a still-locked
//      list would mean the graph is stricter than the promoter and S5 would
//      deadlock.
//   2. the graph's SOP-completion transition lands on the same job as the
//      ScoreBoardWatcher's — when RetireJob says SopComplete, the legacy
//      counters must read finished == expected.
// S5a proved DeriveJob reproduced the queue-stamped Job exactly, on every job
// of every gate — that is what justified deleting the queues. The check retired
// with S5b, when the job a worker runs BECAME DeriveJob's output: re-deriving
// at completion then compares a job to itself, and the only thing it can still
// observe is the node prototype being rewritten between acquisition and
// completion. That is harmless (the worker executes from its own copy of the
// Job) and, since S6 made cleanup immediate instead of poll-latency-bound, it
// is also common. The retire shadow below is kept: it is not tautological.



__device__ tapid::graph::Retire ShadowRetireJob(
    const Job& job, uint32_t list_idx, tapid::graph::WorkerCtx& w)
{
    ScoreBoard* sb = job.sb;
    if (sb == nullptr) return tapid::graph::Retire::Continue;
    tapid::graph::GraphInstance& inst = sb->graph;
    if (inst.n_lists == 0u || inst.epoch_id != sb->epoch_id)
        return tapid::graph::Retire::Continue;

    if (list_idx >= inst.n_lists) return tapid::graph::Retire::Continue;

    const uint32_t deps_before =
        inst.lists[list_idx].deps.load(cuda::memory_order_acquire);
    const uint32_t finished_before =
        inst.lists[list_idx].n_jobs_finished.load(cuda::memory_order_relaxed);

    const tapid::graph::Retire verdict =
        tapid::graph::RetireJob(sb, d_config.graph, list_idx, w);

    const uint32_t legacy_finished = sb->n_jobs_finished.load(cuda::memory_order_acquire);
    const uint32_t legacy_expected = sb->n_jobs_expected.load(cuda::memory_order_acquire);
    const bool unlocked_ok = (deps_before == 0u);
    const bool overrun_ok = (finished_before < inst.lists[list_idx].n_jobs_expected);
    const bool completion_ok =
        (verdict != tapid::graph::Retire::SopComplete) ||
        (legacy_finished == legacy_expected);

    if (unlocked_ok && overrun_ok && completion_ok) return verdict;

    atomicAdd(&g_graph_retire_violations, 1u);
    if (atomicCAS(&g_graph_retire_reported, 0u, 1u) == 0u) {
        printf("[gpu%u] graph retire shadow violation: epoch %d pc %u list %u "
               "tmpl %u stage %u row %u deps %u->%u list_fin %u/%u "
               "legacy_fin %u/%u verdict %u\n",
               d_config.self_device_id, sb->epoch_id, inst.pc, list_idx,
               (uint32_t)inst.lists[list_idx].tmpl_id, (uint32_t)job.stage_idx,
               (uint32_t)job.completion_row, deps_before,
               inst.lists[list_idx].deps.load(cuda::memory_order_relaxed),
               inst.lists[list_idx].n_jobs_finished.load(cuda::memory_order_relaxed),
               inst.lists[list_idx].n_jobs_expected,
               legacy_finished, legacy_expected, (uint32_t)verdict);
    }
    Termination(nullptr, D_ERROR, D_GRAPH_SHADOW_MISMATCH);
    return verdict;
}

// One atomic. The four per-stage completion counters this used to bump existed
// for the promoter's readiness test; the graph resolves dependencies through
// DependencyList::deps instead, so they were being paid for on every job and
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
// via ResolveExpertWeightById (src/scheduler_daemons.cu) and stamps Job.wt[].
__device__ void PersistentCore(uint32_t worker_id)
{
    (*d_config.wsb)[worker_id].status.store(W_INITIALIZED, cuda::memory_order_release);
    const ThreadLayout t = LinearThreadLayout();
    __shared__ Job s_j;
    __shared__ bool s_dequeued;
    __shared__ bool s_sop_complete;
    // Untyped: the wrapper carries a weight ADDRESS, it does not read weights (#71).
    __shared__ void* expert_head;
    __shared__ uint32_t s_swap_slot;
#ifdef TAPID_TEST_CORE_PROFILE
    __shared__ bool s_from_promotion;
    __shared__ uint64_t s_dequeue_ns;
    __shared__ uint64_t s_body_start_ns;
    __shared__ uint64_t s_body_end_ns;
    __shared__ bool s_profile_dispatch_counted;
    __shared__ uint16_t s_profile_scoreboard_index;
    uint32_t profile_idle_poll = 0u;
    uint32_t profile_reset_epoch_seen = 0u;
    uint64_t profile_capture_seen = 0u;
    bool profile_fleet_idle_member = true;
#endif

    tapid::graph::WorkerCtx wctx{};
    uint32_t wctx_sb_idx = UINT32_MAX;
    uint32_t claimed_list = tapid::graph::kInvalidTmplId;
    uint32_t sb_rotation = d_config.sb_size == 0u
                               ? 0u : worker_id % (uint32_t)d_config.sb_size;

    // Issue #130 idle-poll backoff. Only thread 0 polls and sleeps, so this is a
    // thread-0 register; the other threads carry a harmless copy.
    //
    // base/cap are cached rather than re-read per poll: they live in HBM-resident
    // RuntimeConfig, and pulling two more words on every empty poll would add to the
    // exact L2 traffic this change exists to remove. They are refreshed on the sleep
    // path, which already costs at least base_ns -- so an UPDATE_CONFIG retune lands
    // after at most one empty poll, which is all the tuning path needs.
    uint32_t backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
    uint32_t backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
    PollBackoff backoff = MakePollBackoff(backoff_base_ns);

    while (ShouldRun()) {
        if (t.linear_id == 0) {
            (*d_config.wsb)[worker_id].status.store(W_FETCHING_JOB, cuda::memory_order_release);
            s_dequeued = false;
            s_sop_complete = false;
#ifdef TAPID_TEST_CORE_PROFILE
            s_from_promotion = false;
#endif
            claimed_list = tapid::graph::kInvalidTmplId;
            const uint32_t n_sb = (uint32_t)d_config.sb_size;
            bool graph_source_live = false;
            // RetireJob's succ[0] hand-off stays work-first: while it is live,
            // revisit that board before rotating across the rest.  Otherwise
            // start at a worker-rotated board so the idle fleet does not herd
            // onto sb[0].
            const uint32_t scan_start =
                (wctx.current_list != nullptr && wctx_sb_idx < n_sb)
                    ? wctx_sb_idx : sb_rotation;
            for (uint32_t probe = 0u; probe < n_sb && !s_dequeued; probe++) {
                const uint32_t sb_idx = (scan_start + probe) % n_sb;
                ScoreBoard* sb = d_config.sb[sb_idx];
                if (sb == nullptr ||
                    sb->in_use.load(cuda::memory_order_acquire) != 1u) {
                    continue;
                }
                uint32_t list = 0u, tile = 0u;
                if (!tapid::graph::AcquireJob(
                        sb, d_config.graph, worker_id, wctx, &list, &tile)) {
                    wctx_sb_idx = sb_idx;
                    for (uint32_t sw = 0u;
                         sw < tapid::graph::kFrontierSummaryWords; ++sw) {
                        graph_source_live |=
                            sb->graph.frontier.summary[sw].load(
                                cuda::memory_order_acquire) != 0u;
                    }
                    continue;
                }
                if (d_config.node_rt == nullptr ||
                    sb_idx >= (uint32_t)d_config.sb_size ||
                    !tapid::graph::DeriveJob(
                        sb, d_config.graph, &d_config.node_rt[sb_idx],
                        list, tile, &s_j)) {
                    printf("[gpu%u worker%u] graph derive failed for sb %u list %u tile %u\n",
                           d_config.self_device_id, worker_id, sb_idx, list, tile);
                    Termination(nullptr, D_ERROR, D_GRAPH_SHADOW_MISMATCH);
                    wctx.current_list = nullptr;
                    s_dequeued = false;
                    break;
                }
                claimed_list = list;
                wctx_sb_idx = sb_idx;
                sb_rotation = n_sb == 0u ? 0u : (sb_idx + 1u) % n_sb;
                s_dequeued = true;
            }
            if (!s_dequeued) {
#ifdef TAPID_TEST_CORE_PROFILE
                // Reset acknowledgement is sampled because reset is a rare,
                // host-driven quiescent operation. Idle membership is not:
                // the first empty sweep after a dequeue must enter immediately,
                // and the local member bit makes every later poll a no-op.
                if ((profile_idle_poll++ & 63u) == 0u) {
                    CoreWorkerAcknowledgeReset(
                        profile_reset_epoch_seen, profile_capture_seen,
                        profile_fleet_idle_member);
                }
                if (!profile_fleet_idle_member) {
                    CoreWorkerObserveIdle(
                        worker_id, profile_capture_seen,
                        profile_fleet_idle_member);
                }
#endif
                backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
                backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
                // #134 one-source rule: grow only after a full ScoreBoard sweep
                // yielded no graph job.  The sleep/reset cadence is otherwise
                // unchanged from the queue path.
                const bool idle_round = !graph_source_live;
                PollBackoffSleep(backoff, idle_round, backoff_base_ns,
                                 backoff_max_ns, NANOSLEEP_POLL_GROWTH);
            }
            if (s_dequeued) {
                // Work is flowing again: drop straight back to the tight cadence. A
                // ramp-down here would leave a worker sleeping through the burst that
                // just woke it.
                PollBackoffReset(backoff, backoff_base_ns);
#ifdef TAPID_TEST_CORE_PROFILE
                s_dequeue_ns = CoreWorkerOnDequeue(
                    worker_id, s_j, s_from_promotion, profile_capture_seen,
                    profile_fleet_idle_member);
#endif
                // Step 4: operands are pre-stamped by JobIssuer/JobDecoder. The
                // worker wrapper materializes TileCtx and invokes bodies; it never
                // performs semantic expert-map lookup.
                expert_head = (s_j.n_wt > 0u)
                                  ? const_cast<void*>(static_cast<const void*>(s_j.wt[0]))
                                  : nullptr;
                s_swap_slot = s_j.weight_swap_slot;
                if (s_j.n_wt > 0u && expert_head == nullptr) {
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
            s_body_start_ns = CoreWorkerOnDispatch(
                worker_id, s_j, s_dequeue_ns, &s_profile_dispatch_counted,
                &s_profile_scoreboard_index);
#endif
        }
        bool job_done = WorkerDispatch(s_j.func_type, &s_j, expert_head, t);
        const bool all_job_done = __syncthreads_and(job_done);
#ifdef TAPID_TEST_CORE_PROFILE
        if (t.linear_id == 0) {
            s_body_end_ns = CoreWorkerOnBodyComplete(
                worker_id, s_j, s_body_start_ns, s_profile_dispatch_counted,
                s_profile_scoreboard_index);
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
            // S6: exactly one CTA per batch gets SopComplete, and it owns the
            // ordered cleanup. Broadcast the verdict so the whole CTA can run
            // it — the 68 MiB BufferCleaner inside must stay parallel.
            s_sop_complete =
                ShadowRetireJob(s_j, claimed_list, wctx) ==
                tapid::graph::Retire::SopComplete;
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
        }
        __syncthreads();
        if (s_sop_complete) {
#ifdef TAPID_TEST_CORE_PROFILE
            if (t.linear_id == 0) {
                CoreWorkerObserveIdle(
                    worker_id, profile_capture_seen,
                    profile_fleet_idle_member);
            }
#endif
            CleanupTail(s_j.sb, t);
        }
        __syncthreads();
    }
    if (t.linear_id == 0) {
        (*d_config.wsb)[worker_id].status.store(W_RETURNED, cuda::memory_order_release);
        (*d_config.wsb)[worker_id].return_code.store(W_END_BY_STOP_FLAG, cuda::memory_order_release);
    }
}
