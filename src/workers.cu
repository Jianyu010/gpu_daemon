#include "auxiliary.cuh"
#include "device_config.cuh"
#include "workers.cuh"
#include "sop_registry.cuh"   // WorkerDescFor descriptor metadata
#include "scheduler_daemons.cuh" // Termination (S4 shadow violation stop)
#include "graph_orchestration.cuh"
#include "scheduler_daemons.cuh"  // CleanupTail
#include "kernels/gemm_chain_tile.cuh"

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

    // The shadow's unlocked-deps check assumes the classic per-list deps model:
    // every executed job must belong to a list with deps == 0. Under the layer
    // barrier a job legitimately runs on a list whose deps are still > 0 (the
    // barrier owns release, not deps), so the check would report a violation
    // and terminate a healthy run. The layer path is validated by the bench's
    // bit-identical result check instead.
    if ((inst.flags & tapid::graph::kInstanceLayerBarrier) != 0u)
        return tapid::graph::RetireJob(sb, d_config.graph, list_idx, w);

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

// OPTION B (L4 layer static share): a worker CTA that just bound a stage walks
// its WHOLE static share [begin, end) with an L3-style barrier-free uniform
// loop — per-tile DeriveJob followed by the stage's real op body via
// WorkerDispatch, and NO thread0 fetch / broadcast / rendezvous in between. For
// pure-GEMM stages (the Tier-1 Gemm builtin / the chained-GEMM bench op) the
// body IS the exact gemm_chain::Tile the standalone baselines run; every fused
// qwen27b op (RmsNorm, GdnScan, GateNorm, OutProjAccum, ...) dispatches its own
// WorkerOP body instead — a raw Tile on those would read a [K,N] matrix that
// does not exist (RmsNorm's weight is a [1,N] scale) and OOB the context. A
// body's internal __syncthreads() keeps the 256-thread block within-tile
// coherent; there is no sync BETWEEN tiles, exactly like the fused L3 kernel's
// `for (t = blockIdx.x; t < total; t += gridDim.x) Tile(...)`. Only the
// stage-boundary arrival barrier remains — tripped on the next AcquireJob by
// the caller setting stride_next = stride_end, which makes the existing
// exhaustion branch signal arrival (so no cross-TU SignalStageArrival is
// exported from graph_orchestration).
//
// Layer fast DeriveJob: under the layer invariant every tile's Job differs from
// the stage prototype ONLY in the row/col bounds — the colouring binds the
// in/out/wt slab slots per STAGE (graph_builder.cuh SlabColorGraphNode), so the
// pointers and strides are stage-uniform, and DecodeRect2D on the global tile
// is pure arithmetic. Deriving the stage-constant half once into shared memory
// skips the per-tile function-pointer decode + 128B Job copy. Gated on the
// stage plan agreeing with the uniform-C stride mapping; anything else keeps
// the exact per-tile DeriveJob path below.
struct LayerDeriveCache {
    const float* in;
    const float* wt;
    float* out;
    uint32_t input_stride;
    uint32_t weight_stride;
    uint32_t output_stride;
    uint32_t inner_dim;
    uint32_t completion_cols;   // plan completion_cols == per-list job count C
    uint32_t tile_rows;         // plan tile_rows / tile_cols
    uint32_t tile_cols;
    uint32_t rows;              // stage runtime rows/cols (clamp the last tile)
    uint32_t cols;
};

__device__ void RunLayerStaticLoop(
    const ThreadLayout& t, uint32_t worker_id, ScoreBoard* sb, uint32_t sb_idx,
    uint32_t stage, uint32_t begin, uint32_t end)
{
    extern __shared__ float smem[];
    const tapid::graph::GraphInstance& inst = sb->graph;
    const uint32_t off = inst.stage_list_off[stage];
    // Uniform C was checked by InitBatch: global tile tt maps to (off + tt/C,
    // tt % C), which DeriveJob's global_tile = row_group*C + tile reproduces.
    const uint32_t c = inst.lists[off].n_jobs_expected;
    const uint32_t step = (uint32_t)N_WORKERS_PER_DEVICE;   // scheme-0 stride

    // The layer-fast shortcut runs a raw gemm_chain::Tile, which is ONLY the
    // right body for a stage whose op IS a dense GEMM: the Tier-1 Gemm builtin,
    // or the chained-GEMM bench op (id 100) whose body wraps Tile verbatim
    // (tests/gemm_chain/gemm_chain_workerop.cu). Every other stage — RmsNorm
    // (per-channel [1,N] scale, NOT a [K,N] matrix), GdnScan, GateNorm,
    // OutProjAccum, ... — must dispatch its real WorkerOP body below. Raw-Tiling
    // those reads the weights at [K,N] where no such matrix exists: an OOB
    // access that aborts the whole context, which the host reads only as a
    // silent hang (it polls flags, never the launch error).
    const bool is_pure_gemm =
        d_config.node_rt != nullptr &&
        stage < d_config.node_rt[sb_idx].n_stages &&
        (d_config.node_rt[sb_idx].proto[stage].func_type == FuncType::Gemm ||
         (uint32_t)d_config.node_rt[sb_idx].proto[stage].func_type == 100u);

    const bool fast_path =
        is_pure_gemm &&
        d_config.node_rt != nullptr &&
        stage < d_config.node_rt[sb_idx].n_stages &&
        d_config.node_rt[sb_idx].stage[stage].plan.completion_cols == c &&
        d_config.node_rt[sb_idx].stage[stage].plan.completion_cols != 0u &&
        d_config.node_rt[sb_idx].stage[stage].plan.tile_rows != 0u &&
        d_config.node_rt[sb_idx].stage[stage].plan.tile_cols != 0u;

    if (fast_path) {
        __shared__ LayerDeriveCache s;
        if (t.linear_id == 0u) {
            const Job& proto = d_config.node_rt[sb_idx].proto[stage];
            const tapid::graph::StageRuntime& sr = d_config.node_rt[sb_idx].stage[stage];
            s.in = static_cast<const float*>(proto.in[0]);
            s.wt = static_cast<const float*>(proto.wt[0]);
            s.out = static_cast<float*>(proto.output);
            s.input_stride = proto.input_stride;
            s.weight_stride = proto.weight_stride;
            s.output_stride = proto.output_stride;
            s.inner_dim = proto.inner_dim;
            s.completion_cols = sr.plan.completion_cols;
            s.tile_rows = sr.plan.tile_rows;
            s.tile_cols = sr.plan.tile_cols;
            s.rows = sr.rows;
            s.cols = sr.cols;
        }
        __syncthreads();
        for (uint32_t tt = begin; tt < end; tt += step) {
            // DecodeRect2D verbatim: row_group = tile / completion_cols,
            // col_group = tile % completion_cols, bounds clamped to the stage
            // extent (exact multiples in the bench, so no clamp in practice).
            const uint32_t row_group = tt / s.completion_cols;
            const uint32_t col_group = tt % s.completion_cols;
            const uint32_t row_beg = row_group * s.tile_rows;
            const uint32_t row_lim = row_beg + s.tile_rows;
            const uint32_t row_end = row_lim < s.rows ? row_lim : s.rows;
            const uint32_t col_beg = col_group * s.tile_cols;
            const uint32_t col_lim = col_beg + s.tile_cols;
            const uint32_t col_end = col_lim < s.cols ? col_lim : s.cols;
            if (row_beg >= row_end || col_beg >= col_end) continue;  // empty tile
            const gemm_chain::TileArgs a{
                s.in, s.wt, s.out,
                s.input_stride, s.weight_stride, s.output_stride, s.inner_dim,
                row_beg, row_end, col_beg, col_end};
            gemm_chain::Tile(a, smem, t.linear_id);
        }
        return;
    }

    // Real-op dispatch: DeriveJob stamps the per-tile Job exactly as the
    // classic queue path does, then WorkerDispatch runs the stage's registered
    // body with the whole CTA. The layer barrier removes only the per-tile
    // rendezvous (the classic per-list n_jobs_finished sync), never the op.
    Job tmp;                       // reused across the share; DeriveJob rewrites it
    for (uint32_t tt = begin; tt < end; tt += step) {
        const uint32_t list = off + tt / c;
        const uint32_t tile = tt % c;
        if (!tapid::graph::DeriveJob(sb, d_config.graph, &d_config.node_rt[sb_idx],
                                     list, tile, &tmp)) {
            if (t.linear_id == 0u) {
                printf("[gpu%u worker%u] static derive failed sb %u list %u tile %u\n",
                       d_config.self_device_id, worker_id, sb_idx, list, tile);
            }
            return;
        }
        void* const expert_head = (tmp.n_wt > 0u)
            ? const_cast<void*>(static_cast<const void*>(tmp.wt[0]))
            : nullptr;
        if (!WorkerDispatch(tmp.func_type, &tmp, expert_head, t)) {
            if (t.linear_id == 0u) {
                printf("[gpu%u worker%u] static dispatch failed sb %u list %u "
                       "tile %u func %u\n",
                       d_config.self_device_id, worker_id, sb_idx, list, tile,
                       (uint32_t)tmp.func_type);
            }
            return;
        }
    }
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
    // Board for the layer-barrier completion: the arrival path (AcquireJob)
    // has no Job to carry the board, so the CTA verdict must remember which
    // ScoreBoard the final-stage last arriver just finished.
    __shared__ ScoreBoard* s_sop_sb;
    // OPTION B (layer static share): thread-0 sets s_run_static when AcquireJob's
    // layer BIND handed back share_ready, and the CTA runs the barrier-free
    // static loop for that bound stage/share before re-probing.
    __shared__ bool s_run_static;
    __shared__ ScoreBoard* s_static_sb;
    __shared__ uint32_t s_static_sb_idx;
    __shared__ uint32_t s_static_stage;
    __shared__ uint32_t s_static_begin;
    __shared__ uint32_t s_static_end;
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
            s_run_static = false;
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
                    // L4 layer barrier: this worker was the last arriver of the
                    // final stage — the batch is done. Stop probing (this or
                    // any other board) so the completion path runs this round;
                    // dequeuing work elsewhere would defer the cleanup.
                    if (wctx.node_complete) break;
                    // OPTION B: the layer BIND sized the share and returned
                    // share_ready. Stop probing this board and signal the CTA to
                    // run the barrier-free static loop this round; the next
                    // round trips the arrival via stride_next = stride_end.
                    if (wctx.share_ready) {
                        // Consume the one-shot bind latch: it is set once by
                        // AcquireJob's layer BIND, and only cleared here. Leaving
                        // it set would re-arm s_run_static on every later probe
                        // and re-run the same stale stage-0 share forever, never
                        // advancing to the next stage or completing the batch.
                        wctx.share_ready = false;
                        s_run_static = true;
                        s_static_sb = sb;
                        s_static_sb_idx = sb_idx;
                        s_static_stage = (uint32_t)wctx.stride_stage;
                        s_static_begin = wctx.stride_base;
                        s_static_end = wctx.stride_end;
                        break;
                    }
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
            // OPTION B static share: thread-0 already queued the CTA-wide loop
            // (s_run_static). Skip the idle sleep so the static pass starts
            // immediately after __syncthreads, not at most 1ms late.
            if (!s_dequeued && !s_run_static) {
                // L4 layer-barrier completion: the final stage's last arriver
                // set wctx.node_complete inside AcquireJob. Promote it to the
                // CTA verdict and skip the idle backoff — sleeping before the
                // syncthreads would delay the cleanup (and the host's
                // completion) by up to the full backoff window.
                if (wctx.node_complete) {
                    s_sop_complete = true;
                    s_sop_sb = wctx.current_sb;
                    wctx.node_complete = false;
                } else {
#ifdef TAPID_TEST_CORE_PROFILE
                // Preserve a cheap runtime-Off control while still noticing a
                // newly armed capture within a bounded number of idle polls.
                if ((profile_idle_poll++ & 63u) == 0u) {
                    CoreWorkerObserveIdle(worker_id);
                }
#endif
                backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
                backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
                // #134 one-source rule: grow only after a full ScoreBoard sweep
                // yielded no graph job.  The sleep/reset cadence is otherwise
                // unchanged from the queue path.
                //
                // L4 layer-barrier: a worker parked at the arrival barrier
                // (stride_next == kStrideArrived) has no claimable work and
                // waits on the next stage's release. With the single-word gate
                // the wait's probe is one acquire of stage_seq, so the proven
                // saturating 1ms backoff (the #130/#134 fix that took L4 from
                // ~8e9 loads/s flat polling to 257.9ms) applies unchanged: the
                // parked fleet sleeps, and the re-probe binds the released
                // stage on wake. A flat 10us poll here was a measured
                // regression (L4 steady 198 -> 591ms) — the wake costs a full
                // CTA round, not just one load, so it must stay sparse.
                const bool idle_round =
                    !graph_source_live ||
                    wctx.stride_next == tapid::graph::kStrideArrived;
                PollBackoffSleep(backoff, idle_round, backoff_base_ns,
                                 backoff_max_ns, NANOSLEEP_POLL_GROWTH);
                }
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
        // OPTION B (layer static share): thread-0 handed back a bound stage via
        // share_ready. All 256 threads run the ONE barrier-free share loop (each
        // tile's Tile() syncs itself, L3-style, no per-tile rendezvous), then
        // the caller points stride_next at stride_end so the next AcquireJob
        // trips the existing exhaustion/arrival branch. Arrival never happens
        // here -- it is deferred a round, keeping this CTA-wide path uniform.
        if (s_run_static) {
            RunLayerStaticLoop(t, worker_id, s_static_sb, s_static_sb_idx,
                               s_static_stage, s_static_begin, s_static_end);
            __syncthreads();
            if (t.linear_id == 0) {
                wctx.stride_next = wctx.stride_end;   // arm the arrival branch
                s_run_static = false;
            }
            __syncthreads();
            continue;
        }
        if (!s_dequeued) {
            // L4 layer-barrier completion (the final stage's last arriver runs
            // the batch cleanup here, exactly once, instead of through a
            // per-tile node counter in RetireJob). The 413 barrier above
            // already fenced thread-0's promotion of s_sop_complete, so the
            // whole CTA reads it coherently; run the same parallel cleaner.
            if (s_sop_complete) {
                CleanupTail(s_sop_sb, t);
            }
            __syncthreads();
            continue;
        }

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
            // L4 sync layer: n_jobs_finished is pinned ONCE by the final-stage
            // last arriver (SignalStageArrival, graph_orchestration.cu). The
            // generic per-tile fetch_add here would be a redundant RMW in layer
            // mode — ~86x48xstages contended atomics on one count line, none
            // read for a decision. Skip it; the arrival barrier owns completion.
            if ((s_j.sb->graph.flags & tapid::graph::kInstanceLayerBarrier) == 0u) {
                MarkJobFinished(s_j);
            }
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
            CleanupTail(s_j.sb, t);
        }
        __syncthreads();
    }
    if (t.linear_id == 0) {
        (*d_config.wsb)[worker_id].status.store(W_RETURNED, cuda::memory_order_release);
        (*d_config.wsb)[worker_id].return_code.store(W_END_BY_STOP_FLAG, cuda::memory_order_release);
    }
}
