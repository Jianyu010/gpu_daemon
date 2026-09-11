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

// Issue #130: per-claim-slot metadata that rides beside the batched Job in SMEM.
// Each entry is an independent, self-owning work unit — it registers its OWN
// scoreboard / swap-slot / function / weight-head. A batch may span several
// ScoreBoards legally because every slot carries its own sb_p.
struct WorkerBatchMeta {
    ScoreBoard* sb_p;         // owning scoreboard for this slot (cross-SB batches legal)
    uint32_t    swap_slot;    // JOB_WEIGHT_SWAP_NONE unless a swap weight was stamped
    FuncType    func;         // cached dispatch key (mirrors s_jobs[k].func_type)
    void*       expert_head;  // weight head resolved from wt[0], or nullptr
    bool        valid;        // false => filtered at claim (n_wt>0 but no weight); skipped
#ifdef TAPID_TEST_CORE_PROFILE
    bool     s_from_promotion;  // queue kind, for dequeue accounting
    uint64_t s_dequeue_ns;
    uint64_t s_body_start_ns;
    uint64_t s_body_end_ns;
#endif
};

// Issue #130, phase 1 (claim): thread 0 counts the contiguous ready prefix of up
// to `max_n` jobs in [head, tail) (M1) and advances head by that count in ONE CAS
// (M2). It does NOT copy or clear — both need a __syncthreads so the Job copy can
// be parallelized across the CTA (phase 2), then the queue is released (phase 3).
// Stores the pre-advance head into *out_head and the claimed count into *out_n.
//
// Returns PollOutcome, not a bare count (#134): the idle-poll backoff must know
// whether the claim came up empty because the queue is GENUINELY drained (Empty)
// or because the head slot is still mid-publish / the head CAS lost (Contended —
// queue is live, do not grow the idle delay). head >= tail is the only Empty;
// anything else that yields n==0 is Contended.
__device__ PollOutcome claim_prefix(JobQueue* jq, uint32_t max_n,
    uint32_t& out_head, uint32_t& out_n)
{
    const uint32_t head = jq->head.load(cuda::memory_order_relaxed);
    const uint32_t tail = jq->tail.load(cuda::memory_order_acquire);
    if (head >= tail) { out_head = head; out_n = 0u; return PollOutcome::Empty; }

    // M1: count the contiguous ready prefix within [head, tail), capped at max_n.
    uint32_t avail = tail - head;
    if (avail > max_n) avail = max_n;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < avail; i++) {
        const uint32_t slot = (head + i) % jq->capacity;
        if (jq->slots[slot].ready.load(cuda::memory_order_acquire) == 0u) {
            break;  // contiguous ready prefix ends
        }
        n++;
    }
    if (n == 0u) {
        // head < tail but the head slot is not published yet: queue is live, not idle.
        out_head = head; out_n = 0u;
        return PollOutcome::Contended;
    }

    // M2: claim the whole prefix with a single head advance. head is owned by the
    // sole consumer thread (W0), so the CAS never contends and always succeeds.
    uint32_t expected = head;
    if (!jq->head.compare_exchange_strong(expected, head + n,
        cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
        out_head = head;
        out_n = 0u;
        return PollOutcome::Contended;  // defensive only; single-consumer head ownership
    }
    out_head = head;
    out_n = n;
    return PollOutcome::Dequeued;
}

// Issue #130, phase 3 (release): thread 0, after the parallel Job copy has been
// synchronized, decrements the queue count once for the batch (M5) and returns
// every claimed slot to the producer immediately (M4 ready=0) — not "when the
// batch runs". The __syncthreads in the caller guarantees the M3 copies (done by
// all threads) complete before this runs.
__device__ void release_claimed(
    JobQueue* jq, uint32_t head, uint32_t n
#ifdef TAPID_TEST_CORE_PROFILE
    , bool from_promotion, uint32_t worker_id, uint16_t stage
#endif
)
{
    // M3 (parallel copy) is already visible block-wide via __syncthreads. A device
    // fence orders the ready-clear store after the copy reads so the producer —
    // which only reuses a slot once ready==0 — never overwrites a Job still being
    // drained (design §5 M4-after-M3 discipline).
    __threadfence();

    // M5 then M4: decrement the queue-level count once for the batch and return
    // every claimed slot to the producer immediately.
    const uint32_t old_count = jq->count.fetch_sub(n, cuda::memory_order_release);
    for (uint32_t k = 0u; k < n; k++) {
        const uint32_t slot = (head + k) % jq->capacity;
        jq->slots[slot].ready.store(0u, cuda::memory_order_release);
    }
    __threadfence();

#ifdef TAPID_TEST_CORE_PROFILE
    // BecameEmpty is detected by the ACTUAL count after the batch subtraction
    // (old_count == n), not by a pre-decrement boundary — a batch must not skip
    // the old_count==1 BecameEmpty event for a trailing single-job drain.
    if (old_count == n &&
        CoreProfileCaptureActive(d_config.core_profile) &&
        d_config.core_profile->mode.load(cuda::memory_order_relaxed) ==
            (uint32_t)CoreProfileMode::SampledEvents) {
        CoreEmitEvent(d_config.core_profile,
            from_promotion ? CoreProfileEventType::PromotionQueueBecameEmpty
                           : CoreProfileEventType::JobQueueBecameEmpty,
            TapidGlobalClockNs(), 0u, worker_id, stage);
    }
#endif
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
    sb->n_jobs_finished.fetch_add(1u, cuda::memory_order_release);
}

// Step 4: semantic expert lookup left the worker — JobIssuer resolves weights
// via ResolveExpertWeightById (src/scheduler_daemons.cu) and stamps Job.wt[].
// Issue #130 (merged onto upstream #134): worker consumption is batched
// (claim_prefix + parallel M3 copy + release_claimed) but execution remains one
// Job per full-CTA co-op — the batch only amortizes the dequeue round-trips; every
// Job is dispatched and accounted exactly like the single-Job path. The idle-poll
// backoff (#134, PollOutcome empty-vs-contended) is preserved: it grows only after
// BOTH queues come back genuinely Empty, and resets the instant a batch wins.
__device__ void PersistentCore(uint32_t worker_id)
{
    (*d_config.wsb)[worker_id].status.store(W_INITIALIZED, cuda::memory_order_release);
    const ThreadLayout t = LinearThreadLayout();
    // Issue #130 SMEM batch cache + claim bookkeeping: K sizes the cache
    // (config.cuh). The whole CTA reads s_jobs/s_meta after __syncthreads
    // broadcasts; thread 0 holds claim/release authority (head CAS + M4/M5);
    // threads 0..n-1 write s_jobs in parallel during the M3 copy. Independent
    // of the GEMM sA/sB static shared, so occupancy is unchanged (≈18.5KB
    // total < 48KB static cap).
    __shared__ Job s_jobs[WORKER_BATCH_K];
    __shared__ WorkerBatchMeta s_meta[WORKER_BATCH_K];
    __shared__ uint32_t s_batch_n;
    __shared__ uint32_t s_claim_head;      // pre-advance head (base of claimed window)
    __shared__ JobQueue* s_claim_queue;    // which queue this batch came from
#ifdef TAPID_TEST_CORE_PROFILE
    __shared__ bool s_claim_from_promotion;
    uint32_t profile_idle_poll = 0u;
#endif

    // Issue #130 idle-poll backoff (#134). Only thread 0 polls and sleeps, so this is a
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
            // G4 asymmetric drain: PromotionQueue gets priority and drains in bulk
            // (K_pq = WORKER_BATCH_K). Only when pq yielded nothing do we claim a
            // single stage-0 job (K_jq = WORKER_BATCH_K_JQ). After every batch — a jq
            // batch included — the loop returns here and re-checks pq, so a promoted
            // job is held by at most one stage-0 job, preserving the priority bound
            // the old single-claim path had (issue #130 review feedback).
            PollOutcome pq_out = claim_prefix(
                d_config.pq[worker_id], WORKER_BATCH_K, s_claim_head, s_batch_n);
            s_claim_queue = d_config.pq[worker_id];
#ifdef TAPID_TEST_CORE_PROFILE
            s_claim_from_promotion = true;
#endif
            // jq is only consulted when pq did not hand over a job; when it did, the
            // round is already active and jq's state cannot change the decision.
            PollOutcome jq_out = PollOutcome::Empty;
            if (pq_out != PollOutcome::Dequeued) {
                jq_out = claim_prefix(
                    d_config.jq[worker_id], WORKER_BATCH_K_JQ, s_claim_head, s_batch_n);
                s_claim_queue = d_config.jq[worker_id];
#ifdef TAPID_TEST_CORE_PROFILE
                s_claim_from_promotion = false;
#endif
            }
            if (s_batch_n == 0u) {
#ifdef TAPID_TEST_CORE_PROFILE
                // Preserve a cheap runtime-Off control while still noticing a
                // newly armed capture within a bounded number of idle polls.
                if ((profile_idle_poll++ & 63u) == 0u) {
                    CoreWorkerObserveIdle(worker_id);
                }
#endif
                backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
                backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
                // #134 two-queue activity rule: the delay grows only after a full sweep
                // of BOTH queues came back genuinely empty. A Contended outcome on
                // either -- a slot mid-publish, or one a peer worker just took -- means
                // the queue is live, and backing off up to 1 ms on a live queue is the
                // regression this whole mechanism exists to avoid. The SMEM batch cache
                // is a per-wake scratch: it is reclaimed by the next successful claim.
                const bool idle_round = (pq_out == PollOutcome::Empty &&
                                         jq_out == PollOutcome::Empty);
                PollBackoffSleep(backoff, idle_round, backoff_base_ns,
                                 backoff_max_ns, NANOSLEEP_POLL_GROWTH);
            }
            if (s_batch_n != 0u) {
                // Work is flowing again: drop straight back to the tight cadence. A
                // ramp-down here would leave a worker sleeping through the burst that
                // just woke it.
                PollBackoffReset(backoff, backoff_base_ns);
            }
        }

        __syncthreads();  // broadcast claim bookkeeping
        if (s_batch_n == 0u) continue;

        // M3 (parallel copy): one thread per claimed Job. Each thread does its OWN
        // acquire load of its slot's ready so the producer's Job writes (A1/A2/A3)
        // are visible to THAT thread — thread 0's M1 count does not order the others.
        // No ready is cleared here, so the producer cannot overwrite yet; that is
        // deferred to release_claimed below.
        if (t.linear_id < s_batch_n) {
            const uint32_t slot =
                (s_claim_head + t.linear_id) % s_claim_queue->capacity;
            const Slot& src = s_claim_queue->slots[slot];
            src.ready.load(cuda::memory_order_acquire);   // M1 per-thread
            s_jobs[t.linear_id] = src.job;
        }
        __syncthreads();

        if (t.linear_id == 0) {
            // Per-slot metadata from the now-shared s_jobs (cross-SB batches are legal
            // because each slot registers its own sb_p), plus the profile dequeue hook.
            for (uint32_t k = 0u; k < s_batch_n; k++) {
                const Job& job = s_jobs[k];
                s_meta[k].sb_p        = job.sb;
                s_meta[k].swap_slot   = job.weight_swap_slot;
                s_meta[k].func        = job.func_type;
                s_meta[k].expert_head =
                    (job.n_wt > 0u)
                        ? const_cast<void*>(static_cast<const void*>(job.wt[0]))
                        : nullptr;
                // Filter an empty expert_head at claim time (design §8); the loop
                // still iterates every slot so block-uniformity (#127) holds.
                s_meta[k].valid =
                    !(job.n_wt > 0u && s_meta[k].expert_head == nullptr);
#ifdef TAPID_TEST_CORE_PROFILE
                s_meta[k].s_from_promotion = s_claim_from_promotion;
                s_meta[k].s_dequeue_ns     = 0u;
                if (s_meta[k].valid) {
                    s_meta[k].s_dequeue_ns = CoreWorkerOnDequeue(
                        worker_id, s_jobs[k], s_claim_from_promotion);
                }
#endif
            }
            // M4/M5: return the claimed slots to the producer NOW (not "when the
            // batch runs"). The __syncthreads above guarantees the parallel M3 copy
            // is complete before ready is cleared.
            release_claimed(s_claim_queue, s_claim_head, s_batch_n
#ifdef TAPID_TEST_CORE_PROFILE
                , s_claim_from_promotion, worker_id, (uint16_t)s_jobs[0].stage_idx
#endif
                );
        }
        __syncthreads();

        // wsb is batch-scoped (design §6): W_JOB_FETCHED once at batch start,
        // W_JOB_DONE once at batch end, heartbeat per individual Job.
        if (t.linear_id == 0) {
            (*d_config.wsb)[worker_id].status.store(W_JOB_FETCHED, cuda::memory_order_release);
        }
        __syncthreads();

        // Execute the claimed Jobs one-by-one, each exactly like a single Job
        // (whole CTA co-op), with a full barrier between Jobs and at the batch
        // edges so the loop is block-uniform (#127). No new thread-level
        // parallelism is introduced — the 89 workers are already the parallel unit.
        for (uint32_t k = 0u; k < s_batch_n; k++) {
            if (t.linear_id == 0) {
                if (s_meta[k].valid) {
                    // active_workers is set per-Job at dispatch time (not per-batch),
                    // so a batch spanning N ScoreBoards cannot cross-pollute done.
                    s_meta[k].sb_p->active_workers[worker_id] = 1;
                    __threadfence();
#ifdef TAPID_TEST_CORE_PROFILE
                    s_meta[k].s_body_start_ns = CoreWorkerOnDispatch(
                        worker_id, s_jobs[k], s_meta[k].s_dequeue_ns);
#endif
                }
            }
            __syncthreads();  // barrier before the body (block-uniform, #127)

            bool job_done;
            if (s_meta[k].valid) {
                job_done = WorkerDispatch(
                    s_jobs[k].func_type, &s_jobs[k], s_meta[k].expert_head, t);
            } else {
                // Filtered empty-expert_head job (claimed but dropped): no-op so the
                // whole CTA stays uniform.
                job_done = true;
            }
            const bool all_job_done = __syncthreads_and(job_done);
#ifdef TAPID_TEST_CORE_PROFILE
            if (t.linear_id == 0) {
                s_meta[k].s_body_end_ns = CoreWorkerOnBodyComplete(
                    worker_id, s_jobs[k], s_meta[k].s_body_start_ns);
            }
#endif
            if (!all_job_done) {
                // Fatal (design §9): terminate the WHOLE batch immediately. The
                // dropped/misbehaving Job's active is cleared here; the batch-tail
                // Jobs after k were never started (ready already cleared + count
                // already decremented) and are simply abandoned — fatal means global
                // power-down, no reverse accounting, no drain.
                if (t.linear_id == 0) {
                    (*d_config.wsb)[worker_id].status.store(W_ERROR, cuda::memory_order_release);
                    (*d_config.wsb)[worker_id].return_code.store(W_FAILED_TO_FINISH_A_JOB, cuda::memory_order_release);
                    if (s_meta[k].valid) s_meta[k].sb_p->active_workers[worker_id] = 0;
                }
                return;
            }
            __syncthreads();

            if (t.linear_id == 0 && s_meta[k].valid) {
                // Step 4.5 (#30): a WriteRemote job's payload/sidecar stores went to PEER
                // memory. Make them system-visible BEFORE completion accounting, so the SBW's
                // acquire of n_jobs_finished + its own system fence orders the remote B_READY
                // flip after every routed row has landed.
                // 5a substrate pull-forward (2026-07-07): a LocalScatter job's per-key stores
                // went to a LOCAL slab at per-key offsets (the regroup). Same store+fence
                // discipline as FencedPeerStore — system-fence before completion so the
                // scattered rows are visible before the SBW B_READY flip (a later remote
                // reader via P2P, or a local next stage, sees a consistent scatter).
                if (s_jobs[k].out_mode == OutMode::WriteRemote ||
                    s_jobs[k].out_mode == OutMode::LocalScatter) {
                    __threadfence_system();
                }
                // Per-Job accounting, exactly like the single-Job path: MarkJobFinished,
                // heartbeat, and the swap-slot n_act_job decrement all happen now, per
                // Job, independently owned by s_meta[k].sb_p. SBW advances per Job and
                // never waits for a batch tail.
                //
                // Issue #130 contract (scheduler_daemons.cu lines 3331-3332): active_workers
                // must be CLEARED BEFORE the atomic increment. CheckJobDoneWithDebug reads
                // "n_jobs_finished count vs active_workers set" — if we cleared after (or
                // skipped the clear on the normal path as the original batch rewrite did),
                // the counters say done while active_workers is still non-zero, which trips
                // that invariant and poisons the scoreboard. It is cleared per-Job here
                // (not per-batch) because a batch may span multiple ScoreBoards; each slot
                // clears only its own entry.
                s_meta[k].sb_p->active_workers[worker_id] = 0;
                MarkJobFinished(s_jobs[k]);
                (*d_config.wsb)[worker_id].heartbeat.fetch_add(1u, cuda::memory_order_release);
                if (s_meta[k].swap_slot != JOB_WEIGHT_SWAP_NONE) {
                    d_config.local_sem->slots[s_meta[k].swap_slot].n_act_job
                        .fetch_sub(1u, cuda::memory_order_release);
                }
#ifdef TAPID_TEST_CORE_PROFILE
                CoreWorkerOnRetirement(worker_id, s_jobs[k], s_meta[k].s_body_end_ns);
#endif
            }
            __syncthreads();  // barrier between k and k+1 (#127)
        }

        if (t.linear_id == 0) {
            (*d_config.wsb)[worker_id].status.store(W_JOB_DONE, cuda::memory_order_release);
        }
        __syncthreads();
    }
    if (t.linear_id == 0) {
        (*d_config.wsb)[worker_id].status.store(W_RETURNED, cuda::memory_order_release);
        (*d_config.wsb)[worker_id].return_code.store(W_END_BY_STOP_FLAG, cuda::memory_order_release);
    }
}
