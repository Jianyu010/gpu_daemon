#include "auxiliary.cuh"
#include "device_config.cuh"
#include "workers.cuh"
#include "sop_registry.cuh"   // WorkerDescFor descriptor metadata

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

    if (dequeued_ns == 0u) return 0u;
    const uint64_t now = TapidGlobalClockNs();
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

    if (body_start_ns == 0u) return 0u;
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
    switch (job.sb->stage_snapshot[job.stage_idx].dep) {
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

__device__ bool try_dequeue(JobQueue* jq, Job& j, uint64_t retry_limit)
{
	uint32_t head, tail;
    uint32_t n_retry = 0;
    while (ShouldRun() && n_retry <= retry_limit) {
        head = jq->head.load(cuda::memory_order_relaxed);
        tail = jq->tail.load(cuda::memory_order_acquire);
        if (head >= tail) {
            n_retry++;
            __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
            continue;
        }
        uint32_t slot = head % jq->capacity;

        Slot &temp = jq->slots[slot];
        __threadfence();

        if (jq->head.compare_exchange_strong(head, head + 1,
            cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
            while (ShouldRun() && temp.ready.load(cuda::memory_order_acquire) == 0) {
                __nanosleep(d_config.rt_cfg->nanosleep_slot_wait_ns);
            }
            if (!ShouldRun()) return false;
            j = temp.job;
            jq->count.fetch_sub(1u, cuda::memory_order_release);
            temp.ready.store(0u, cuda::memory_order_release);
            __threadfence();
            return true;
        }
        n_retry++;
    }
    return false;
}

// Returns PollOutcome, not bool (#134): Empty and Contended are different signals to the
// idle-poll backoff. See the enum in workers.cuh for why.
__device__ PollOutcome try_dequeue_once(
    JobQueue* jq, Job& j
#ifdef TAPID_TEST_CORE_PROFILE
    , CoreQueueKind profile_queue_kind, uint32_t profile_worker_id
#endif
)
{
    uint32_t head = jq->head.load(cuda::memory_order_relaxed);
    uint32_t tail = jq->tail.load(cuda::memory_order_acquire);
    if (head >= tail) {
        return PollOutcome::Empty;
    }

    uint32_t slot = head % jq->capacity;
    Slot &temp = jq->slots[slot];
    if (temp.ready.load(cuda::memory_order_acquire) == 0) {
        // head < tail, so a job IS pending here -- the producer just has not published it
        // yet. Live queue, not an idle one.
        return PollOutcome::Contended;
    }

    if (jq->head.compare_exchange_strong(head, head + 1,
        cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
        while (ShouldRun() && temp.ready.load(cuda::memory_order_acquire) == 0) {
            __nanosleep(d_config.rt_cfg->nanosleep_slot_wait_ns);
        }
        // Shutdown: report Contended rather than Empty. The queue was not empty, and on the
        // way out the delay should not be the thing that slows the drain.
        if (!ShouldRun()) return PollOutcome::Contended;
        j = temp.job;
        const uint32_t old_count = jq->count.fetch_sub(
            1u, cuda::memory_order_release);
        temp.ready.store(0u, cuda::memory_order_release);
        __threadfence();
#ifdef TAPID_TEST_CORE_PROFILE
        if (old_count == 1u && CoreProfileCaptureActive(d_config.core_profile) &&
            d_config.core_profile->mode.load(cuda::memory_order_relaxed) ==
                (uint32_t)CoreProfileMode::SampledEvents) {
            CoreEmitEvent(
                d_config.core_profile,
                profile_queue_kind == CoreQueueKind::JobQueue
                    ? CoreProfileEventType::JobQueueBecameEmpty
                    : CoreProfileEventType::PromotionQueueBecameEmpty,
                TapidGlobalClockNs(), 0u, profile_worker_id,
                (uint16_t)j.stage_idx);
        }
#endif
        return PollOutcome::Dequeued;
    }
    // CAS lost: a peer worker took this slot. The queue is live.
    return PollOutcome::Contended;
}

__device__ void MarkJobFinished(const Job& job)
{
    ScoreBoard* sb = job.sb;
    const uint32_t stage = job.stage_idx;
    const uint32_t tile_id = job.job_id;
    const uint32_t row = job.completion_row;
    const uint32_t col = job.completion_col;
    const uint32_t word = tile_id / 32u;
    const uint32_t mask = 1u << (tile_id % 32u);

#ifdef TAPID_TEST_CORE_PROFILE
    CorePublishDependencyReady(job);
#endif
    sb->stage_tile_done[stage][word].fetch_or(mask, cuda::memory_order_release);
    sb->stage_row_finished[stage][row].fetch_add(1u, cuda::memory_order_release);
    sb->stage_col_finished[stage][col].fetch_add(1u, cuda::memory_order_release);
    sb->stage_jobs_finished[stage].fetch_add(1u, cuda::memory_order_release);
    // V2 dependency graph (design_V2_depgraph.md): per-level progress. The
    // worker whose fetch_add takes L2 to L1 is the LAST of this level; it sets
    // the monotonic L3 done flag (0->1 exactly once, uniqueness by fetch_add
    // arbitration), fences, then bumps gen -- the V2 readiness signal the other
    // workers' local graph caches invalidate on. A level with L1==0 is trivially
    // done (LevelReady treats it so) and no worker ever finishes one of its
    // jobs, so L3 stays 0 -- correct.
    const uint32_t l1 = sb->graph.l1[stage];
    const uint32_t l2_prev = sb->graph.l2[stage].fetch_add(
        1u, cuda::memory_order_release);
    if (l1 != 0u && l2_prev + 1u == l1) {
        __threadfence();
        sb->graph.l3[stage].store(1u, cuda::memory_order_release);
        __threadfence();
        sb->gen.fetch_add(1u, cuda::memory_order_release);
    }
    // Completion gen signal (design_total.md 完成): the worker whose fetch_add
    // takes n_jobs_finished to n_jobs_published is the LAST of this board's
    // batch. It fences (all prior per-job completion stores become system
    // visible) then bumps gen -- board-level readers (SBW reaper / cache layer)
    // can then version the finished batch without re-scanning every counter.
    const uint32_t fin_prev = sb->n_jobs_finished.fetch_add(
        1u, cuda::memory_order_release);
    const uint32_t pub = sb->n_jobs_published.load(cuda::memory_order_acquire);
    if (pub != 0u && fin_prev + 1u == pub) {
        __threadfence();
        sb->gen.fetch_add(1u, cuda::memory_order_release);
    }
}

// Step 4: semantic expert lookup left the worker — JobIssuer resolves weights
// via ResolveExpertWeightById (src/scheduler_daemons.cu) and stamps Job.wt[].

// 切口3 cache (design_SB.md 门表): one cached slice of a ScoreBoard's activity
// view, invalidated only by the board's gen epoch. Lives in the worker's local
// space (L1/registers); the common empty-poll hot path never re-reads the HBM
// counters while the owning board's gen is stable. N_SCORE_BOARD == N_TOKEN_BUFFER
// (< 32) so this stays well inside a kernel's per-thread local budget.
struct WorkerGateEntry
{
    uint32_t gen;
    uint32_t in_use;
    uint32_t pub;
    uint32_t fin;
    // V2 dependency graph (design_V2_depgraph.md): cached L3 done-flag snapshot
    // (one word per level, reloaded alongside in_use/pub/fin on a gen change).
    // L3 is monotonic 0->1, so a cached 1 is always exact; a cached 0 may be
    // stale-LOW and triggers one live re-read in LevelReady (never a
    // false-promote). L4 parents are static per batch and read from HBM.
    uint32_t l3[MAX_PIPELINE_STAGES];
};

// V2 readiness (design_V2_depgraph.md): level L is ready iff EVERY parent
// level's L3 done-flag is set -- AND over the graph, no dependency-type
// interpretation. A parent with L1==0 is trivially done (no jobs). level >=
// n_levels is unreachable (real jobs carry stage_idx < n_stages) and treated
// ready. `cached_l3` is the gate-table snapshot: cached 1 is trusted (L3
// monotonic); cached 0 live-re-reads once before failing the check.
__device__ bool LevelReady(const ScoreBoard* sb, const uint32_t* cached_l3,
                           uint32_t level)
{
    if (level >= sb->graph.n_levels) return true;
    for (uint32_t p = 0u; p < MAX_GRAPH_PARENTS; p++) {
        const uint32_t parent = sb->graph.l4[level][p];
        if (parent == INVALID_LEVEL) break;
        if (sb->graph.l1[parent] == 0u) continue;   // trivially done
        if (cached_l3[parent] != 0u) continue;      // cached 1 == exact
        if (sb->graph.l3[parent].load(cuda::memory_order_acquire) == 0u) {
            return false;                            // live miss: not ready
        }
    }
    return true;
}

__device__ void PersistentCore(uint32_t worker_id)
{
    (*d_config.wsb)[worker_id].status.store(W_INITIALIZED, cuda::memory_order_release);
    const ThreadLayout t = LinearThreadLayout();
    __shared__ Job s_j;
    __shared__ bool s_dequeued;
    // Untyped: the wrapper carries a weight ADDRESS, it does not read weights (#71).
    __shared__ void* expert_head;
    __shared__ uint32_t s_swap_slot;
#ifdef TAPID_TEST_CORE_PROFILE
    __shared__ bool s_from_promotion;
    __shared__ uint64_t s_dequeue_ns;
    __shared__ uint64_t s_body_start_ns;
    __shared__ uint64_t s_body_end_ns;
    uint32_t profile_idle_poll = 0u;
#endif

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

    // Endpoint-swap (design_SB.md / design_workers.md): this worker no longer
    // drains the global per-worker rings (d_config.pq/jq). It moors to an active
    // ScoreBoard and consumes its own pre-filled queue sb->q[worker_id] --
    // single-consumer by contract. `cur_sb` is the index of the board this worker
    // is currently moored to, or -1 when idle (no active board found yet).
    int32_t cur_sb = -1;
    // Local gate table (切口3 cache). Only thread 0 reads/writes it, so it is a
    // plain per-thread array; zero-initialized so the first gen compares miss.
    WorkerGateEntry gate[N_SCORE_BOARD] = {};

    while (ShouldRun()) {
        if (t.linear_id == 0) {
            (*d_config.wsb)[worker_id].status.store(W_FETCHING_JOB, cuda::memory_order_release);
            s_dequeued = false;
#ifdef TAPID_TEST_CORE_PROFILE
            s_from_promotion = true;   // all jobs now come from a ScoreBoard queue
#endif
            // Worker mooring via a private L1 gate table (design_SB.md 门表,
            // 切口3 cache). Each board's {gen,in_use,pub,fin} is cached locally.
            // gen is the single invalidation yardstick: it only advances at the
            // three producer signals (启动/完成/退场), each fenced, so an
            // unchanged gen means in_use/pub are unchanged and fin can only be
            // stale-LOW. Hence a cached "no work" is always correct; a stale
            // "has work" only costs one empty dequeue. The gate table is a HINT
            // -- try_dequeue below gives the authoritative empty/contended call.
            //
            // Truth table for the cached slice (never false-promote stop):
            //   in_use/pub: unchanged while gen is stable (they move only at
            //               gen-bumping signals).
            //   fin:        monotonically up, may lag real within an epoch
            //               (only the LAST finisher bumps gen). A stale-LOW fin
            //               can flip pub>fin TRUE for an actually drained board
            //               (harmless empty poll), never FALSE for a live one.
            if (cur_sb < 0) {
                // Floating: scan the board table for an active board with work.
                cur_sb = -1;
                for (int32_t s = 0;
                     cur_sb < 0 && s < (int32_t)d_config.sb_size; s++) {
                    ScoreBoard* sb = d_config.sb[s];
                    const uint32_t g = sb->gen.load(cuda::memory_order_acquire);
                    if (gate[s].gen != g) {
                        gate[s].gen = g;
                        gate[s].in_use = sb->in_use.load(cuda::memory_order_acquire);
                        gate[s].pub = sb->n_jobs_published.load(
                            cuda::memory_order_acquire);
                        gate[s].fin = sb->n_jobs_finished.load(
                            cuda::memory_order_acquire);
                        // V2: whole L3 snapshot reloads with the epoch (each L3
                        // set bumps gen). Coalesced-ish; 16 words, rare.
                        for (uint32_t li = 0u; li < MAX_PIPELINE_STAGES; li++) {
                            gate[s].l3[li] = sb->graph.l3[li].load(
                                cuda::memory_order_acquire);
                        }
                    }
                    if (gate[s].in_use != 0u && gate[s].pub > gate[s].fin)
                        cur_sb = s;   // a board with unfinished work
                }
            } else {
                // Moored: keep moored while our cached slice still says live.
                // If it went inactive, fall through to a re-scan next round.
                ScoreBoard* sb = d_config.sb[cur_sb];
                const uint32_t g = sb->gen.load(cuda::memory_order_acquire);
                if (gate[cur_sb].gen != g) {
                    gate[cur_sb].gen = g;
                    gate[cur_sb].in_use = sb->in_use.load(cuda::memory_order_acquire);
                    gate[cur_sb].pub = sb->n_jobs_published.load(
                        cuda::memory_order_acquire);
                    gate[cur_sb].fin = sb->n_jobs_finished.load(
                        cuda::memory_order_acquire);
                    for (uint32_t li = 0u; li < MAX_PIPELINE_STAGES; li++) {
                        gate[cur_sb].l3[li] = sb->graph.l3[li].load(
                            cuda::memory_order_acquire);
                    }
                }
                if (gate[cur_sb].in_use == 0u ||
                    gate[cur_sb].pub <= gate[cur_sb].fin) {
                    cur_sb = -1;   // board drained/inactive -- re-scan next round
                }
            }

            // Moored to an active board: consume OUR queue on it. Re-poll the same
            // queue until empty (the board's counter sweep for other workers keeps
            // going; this worker only ever touches q[worker_id]).
            PollOutcome q_out = PollOutcome::Empty;
            if (cur_sb >= 0) {
                ScoreBoard* sb = d_config.sb[cur_sb];
                JobQueue* jq = sb->q[worker_id];
                // V2 dependency gate (design_V2_depgraph.md): each per-worker
                // queue is stage-ordered (JI prefils stage 0..n-1), so the head
                // job is the lowest level pending in THIS queue. If its level's
                // parents are not all done (AND of parent L3), HOLD -- do not
                // dequeue, so the job stays put for a later round (no push-back
                // needed; the worker is the single consumer). The live check
                // only runs on a cached miss (LevelReady); try_dequeue_once
                // stays the authoritative empty/contended call. Holding reads
                // as a non-idle round (q_out = Contended) so the poll delay
                // stays at base and does not back off while a dependency is
                // still clearing.
                const uint32_t head = jq->head.load(cuda::memory_order_relaxed);
                const uint32_t tail = jq->tail.load(cuda::memory_order_acquire);
                if (head < tail) {
                    const Slot& head_slot = jq->slots[head % jq->capacity];
                    if (head_slot.ready.load(cuda::memory_order_acquire) == 0u) {
                        q_out = PollOutcome::Contended;   // mid-publish; live queue
                    } else if (!LevelReady(
                                   sb, gate[cur_sb].l3,
                                   (uint32_t)head_slot.job.stage_idx)) {
                        q_out = PollOutcome::Contended;   // parent L3 not set
                    } else {
                        q_out = try_dequeue_once(
                            jq, s_j
#ifdef TAPID_TEST_CORE_PROFILE
                            , CoreQueueKind::JobQueue, worker_id
#endif
                            );
                        s_dequeued = (q_out == PollOutcome::Dequeued);
                    }
                }
            }
            if (!s_dequeued) {
#ifdef TAPID_TEST_CORE_PROFILE
                // Preserve a cheap runtime-Off control while still noticing a
                // newly armed capture within a bounded number of idle polls.
                if ((profile_idle_poll++ & 63u) == 0u) {
                    CoreWorkerObserveIdle(worker_id);
                }
#endif
                backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
                backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
                // Activity rule (endpoint-swap): the delay grows only after a
                // genuinely empty round. A Contended outcome -- a slot mid-publish,
                // one a peer worker just took, or our moored queue is live -- means
                // the queue is busy, and backing off up to 1 ms on a live queue is
                // the regression this mechanism exists to avoid. We may be unmooored
                // (cur_sb==-1, nothing active yet): that is a true idle round.
                const bool idle_round =
                    (q_out == PollOutcome::Empty) || (cur_sb < 0);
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
                    worker_id, s_j, s_from_promotion);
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
            s_body_start_ns = CoreWorkerOnDispatch(worker_id, s_j, s_dequeue_ns);
#endif
        }
        bool job_done = WorkerDispatch(s_j.func_type, &s_j, expert_head, t);
        const bool all_job_done = __syncthreads_and(job_done);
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
            s_j.sb->active_workers[worker_id] = 0;
            MarkJobFinished(s_j);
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
    }
    if (t.linear_id == 0) {
        (*d_config.wsb)[worker_id].status.store(W_RETURNED, cuda::memory_order_release);
        (*d_config.wsb)[worker_id].return_code.store(W_END_BY_STOP_FLAG, cuda::memory_order_release);
    }
}
