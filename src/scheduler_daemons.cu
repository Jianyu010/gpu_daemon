#include "buffer_types.cuh"
#include "scheduler_daemons.cuh"
#include "device_config.cuh"
#include "data_substrate.cuh"
#include "tapid/weights.cuh"  // DenseWeightStageRoleSlot — union-safe role read
#include "sop_registry.cuh"    // Step 3: SopFor + closed tile-strategy hook ids
#include "auxiliary.cuh"        // TapidGlobalClockNs (issue #122 probe)
#include "graph_orchestration.cuh"  // S1 shadow graph instantiation

extern __constant__ DeviceConfig d_config;

__device__ void ScoreBoardResetter(ScoreBoard* sb);

#ifdef TAPID_TEST_PIPELINE_TRACE
// Gate-B trace emit (test-only; IMPLEMENT_step2 §25). One fetch_add on the shared ring index
// gives the cross-daemon issue/complete/budget ORDER the Mode T/L assertion needs.
__device__ void EmitPipelineTrace(
    TraceEvent ev, uint8_t source_pool, uint8_t sink_pool, uint8_t reserved_n,
    uint32_t source_dblock, uint32_t sink_dblock, uint32_t pc, uint32_t pc_out,
    uint32_t batch_id, uint32_t reserve_peak, uint32_t free_before, uint32_t free_after,
    uint16_t node_kind = 0xFFFFu, uint16_t layer_idx = 0xFFFFu,
    uint8_t src_device = 0xFFu, uint8_t dst_device = 0xFFu)
{
    IssueTraceRing* tr = d_config.trace;
    if (tr == nullptr) return;
    uint32_t r = tr->idx.fetch_add(1u, cuda::memory_order_relaxed);
    IssueTraceRecord& rec = tr->recs[r % N_TRACE];
    rec.round         = r;
    rec.event         = ev;
    rec.source_pool   = source_pool;
    rec.sink_pool     = sink_pool;
    rec.reserved_n    = reserved_n;
    rec.source_dblock = source_dblock;
    rec.sink_dblock   = sink_dblock;
    rec.pc            = pc;
    rec.pc_out        = pc_out;
    rec.batch_id      = batch_id;
    rec.reserve_peak  = reserve_peak;
    rec.free_before   = free_before;
    rec.free_after    = free_after;
    rec.node_kind     = node_kind;
    rec.layer_idx     = layer_idx;
    rec.src_device    = src_device;   // Step 4.5 lineage (issue #32)
    rec.dst_device    = dst_device;
    rec.clock_ns      = TapidGlobalClockNs();   // issue #122 latency probe
    rec.sm_clock      = TapidSmClock();         // issue #122 CTA descheduling probe
    __threadfence();
}
#define TAPID_TRACE(...) EmitPipelineTrace(__VA_ARGS__)
#else
#define TAPID_TRACE(...) ((void)0)
#endif

// Weight element size (issue #71). Now a lookup: the local expert map carries the dtype its
// matrices are stored in. One call site for the size means adding a dtype is a loader change,
// not an audit of every pointer expression below. The swap pool shares the local pool's dtype
// -- a migrated expert is a copy of a peer's matrix, so a divergence there would mean the two
// devices disagree about the weight format, which the deployment does not allow.
__device__ __forceinline__ DType WeightDType()
{
    return (d_config.local_eml != nullptr) ? d_config.local_eml->dtype : DType::F32;
}
__device__ __forceinline__ uint32_t WeightElemBytes()
{
    return DTypeBytes(WeightDType());
}

// Returns an UNTYPED weight head (#71): the two maps below store their offsets in DIFFERENT
// units, and that difference is invisible once both are float* arithmetic.
//   ExpertMapLocal.offsets[]  -- ELEMENTS (was `em->matrices + offsets[i]`, float* arithmetic)
//   SwapExpertMap.slot.offset -- BYTES    (was already an explicit char* cast)
// Only the element-unit one scales with the weight dtype. Getting this wrong is quieter than
// the peer-slab case: a BF16 expert head lands at twice its true offset and the job computes
// on another expert's weights, with no fault anywhere.
__device__ void* ResolveExpertWeightById(const uint32_t expert_id, uint16_t* out_swap_slot)
{
    *out_swap_slot = JOB_WEIGHT_SWAP_NONE;
    ExpertMapLocal* em = d_config.local_eml;
    if (em == nullptr) return nullptr;
    // An UNBOUND pool holds EXPERT_ID_UNBOUND in every id slot, so no real
    // expert matches and this falls through to nullptr — the JobDecoder's
    // existing "expert not found" stamp failure. Never a head into a null base.
    #pragma unroll
    for (int i = 0; i < N_LOCAL_EXPERT_PER_DEVICE; i++) {
        if (em->ids[i] == expert_id) {
            return (char*)em->matrices + (uint64_t)em->offsets[i] * WeightElemBytes();
        }
    }

    SwapExpertMap* sem = d_config.local_sem;
    for (int i = 0; i < (int)N_MAX_SWAP_EXPERT; i++) {
        if (sem->slots[i].status.load(cuda::memory_order_acquire) == SE_ACTIVE &&
            sem->slots[i].id == expert_id) {
            sem->slots[i].n_act_job.fetch_add(1u, cuda::memory_order_relaxed);
            *out_swap_slot = (uint16_t)i;
            return (char*)sem->matrices + sem->slots[i].offset;   // already a byte offset
        }
    }
    return nullptr;
}

__device__ uint64_t WorkerWeightStrideElements(
    const tapid::KernelDescriptor* desc, const StageDirective& stage, uint32_t rows)
{
    if (desc == nullptr) return 0u;
    if (desc->weight_layout == tapid::WeightLayoutRule::ExpertMatrix) {
        return (uint64_t)EXPERT_DIM_0 * (uint64_t)EXPERT_DIM_1;
    }
    const uint32_t k_in = (stage.params.gemm.tile_k != 0u)
                              ? stage.params.gemm.tile_k
                              : (uint32_t)EXPERT_DIM_0;
    const tapid::KernelExtent ext = tapid::ApplyDimRule(*desc, stage.params, rows, k_in);
    return (uint64_t)ext.inner_K * (uint64_t)ext.cols;
}

__device__ tapid::KernelExtent ComputeStageExtent(
    const StageDirective& stage, uint32_t default_rows, uint32_t default_cols)
{
    WorkerDescLookup dl = WorkerDescFor(stage.func);
    if (!dl.available) {
        return tapid::KernelExtent{default_rows, default_cols, default_cols};
    }
    const uint32_t k_in = (stage.params.gemm.tile_k != 0u)
                              ? stage.params.gemm.tile_k
                              : default_cols;
    tapid::KernelExtent ext = tapid::ApplyDimRule(*dl.desc, stage.params, default_rows, k_in);
    if (ext.rows == 0u) ext.rows = default_rows;
    if (ext.cols == 0u) ext.cols = default_cols;
    if (ext.inner_K == 0u) ext.inner_K = default_cols;
    return ext;
}

__device__ bool DecodedTileFitsPlan(
    const tapid::DecodedTile& tile, uint32_t rows, uint32_t cols,
    const tapid::StageTilePlan& plan,
    const tapid::StageTilePlan* previous,
    const StageDirective* previous_stage)
{
    if (tile.row_beg >= tile.row_end || tile.col_beg >= tile.col_end ||
        tile.row_end > rows || tile.col_end > cols ||
        tile.completion_row >= plan.completion_rows ||
        tile.completion_col >= plan.completion_cols) {
        return false;
    }
    return previous == nullptr || previous_stage == nullptr ||
           tapid::DependencyKeysInPlan(previous_stage->dep, *previous, tile);
}

template<typename T>
__device__ T* FetchBuffer(
    T* buf[],
    size_t buf_size,
    BufferStatus old_status,
    BufferStatus new_status,
    uint32_t* cursor    // nullable; non-null enables round-robin across calls
)
{
    uint32_t buffer_idx = (cursor != nullptr) ? *cursor : 0;

    // The substrate selects the claim protocol by memory domain: terminal metadata uses
    // its single-writer mapped-host handoff; HBM work blocks retain multi-writer CAS.
    while (ShouldRun()) {
        T* this_buffer = buf[buffer_idx];

        if (SubstrateTryClaimStatus(this_buffer, old_status, new_status)) {
            if (cursor != nullptr) {
                *cursor = (buffer_idx + 1) % buf_size;
            }
            return this_buffer;
        }
        buffer_idx = (buffer_idx + 1) % buf_size;
    }
    return nullptr;
}

__device__ ScoreBoard* FetchScoreBoard()
{
    uint32_t sb_idx = 0;
    while (ShouldRun()) {
        ScoreBoard* this_sb = d_config.sb[sb_idx];
        if (this_sb->in_use.load(cuda::memory_order_acquire) == 0) {
            return this_sb;
        }
        sb_idx = (sb_idx + 1) % d_config.sb_size;
        if (sb_idx == 0) {
            __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
        }
    }
    return nullptr;
}

__device__ bool AllScoreBoardsIdle()
{
    for (size_t i = 0; i < d_config.sb_size; i++) {
        if (d_config.sb[i]->in_use.load(cuda::memory_order_acquire) != 0) {
            return false;
        }
    }
    return true;
}

__device__ ScoreBoard* FetchScoreBoardForPipeline(uint32_t n_stages)
{
    if (n_stages <= 1u) {
        return FetchScoreBoard();
    }

    while (ShouldRun()) {
        if (AllScoreBoardsIdle()) {
            ScoreBoard* sb = d_config.sb[0];
            if (sb->in_use.load(cuda::memory_order_acquire) == 0) {
                return sb;
            }
        }
        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
    return nullptr;
}

__device__ bool enqueue_to_ring(
    const Job& j, uint64_t retry_limit, JobQueue* jq
#ifdef TAPID_TEST_CORE_PROFILE
    , CoreEnqueueProbe* profile_probe = nullptr,
    CoreQueueKind profile_queue_kind = CoreQueueKind::JobQueue,
    uint32_t profile_queue_id = UINT32_MAX
#endif
)
{
	uint32_t head, tail;
    uint32_t n_retry = 0;
#ifdef TAPID_TEST_CORE_PROFILE
    const bool profile_on = profile_probe != nullptr &&
        CoreProfileCaptureActive(d_config.core_profile);
    uint64_t queue_full_start = 0u;
    if (profile_on) profile_probe->attempted++;
#endif
    while (ShouldRun() && n_retry <= retry_limit) {
        head = jq->head.load(cuda::memory_order_acquire);
        tail = jq->tail.load(cuda::memory_order_acquire);
        if (tail - head >= jq->capacity) {
#ifdef TAPID_TEST_CORE_PROFILE
            if (profile_on) {
                profile_probe->queue_full_retries++;
                if (queue_full_start == 0u) queue_full_start = TapidGlobalClockNs();
            }
#endif
            n_retry++;
            __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
            continue;
        }
#ifdef TAPID_TEST_CORE_PROFILE
        if (profile_on && queue_full_start != 0u) {
            profile_probe->queue_full_ns += TapidGlobalClockNs() - queue_full_start;
            queue_full_start = 0u;
        }
#endif

        uint32_t slot = tail % jq->capacity;

        if (jq->tail.compare_exchange_strong(tail, tail + 1,
            cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
#ifdef TAPID_TEST_CORE_PROFILE
            uint64_t slot_wait_start = 0u;
#endif
            while (ShouldRun() &&
                   jq->slots[slot].ready.load(cuda::memory_order_acquire) == 1) {
#ifdef TAPID_TEST_CORE_PROFILE
                if (profile_on) {
                    profile_probe->slot_contention_retries++;
                    if (slot_wait_start == 0u) slot_wait_start = TapidGlobalClockNs();
                }
#endif
                __nanosleep(d_config.rt_cfg->nanosleep_slot_wait_ns);
            }
            if (!ShouldRun()) return false;
#ifdef TAPID_TEST_CORE_PROFILE
            if (profile_on && slot_wait_start != 0u) {
                profile_probe->slot_contention_ns +=
                    TapidGlobalClockNs() - slot_wait_start;
            }
#endif
            jq->slots[slot].job = j;
            const uint32_t old_count = jq->count.fetch_add(
                1u, cuda::memory_order_release);
            __threadfence();
            jq->slots[slot].ready.store(1u, cuda::memory_order_release);
#ifdef TAPID_TEST_CORE_PROFILE
            if (profile_on) {
                profile_probe->published++;
                if (old_count == 0u) {
                    CoreEmitEvent(
                        d_config.core_profile,
                        profile_queue_kind == CoreQueueKind::JobQueue
                            ? CoreProfileEventType::JobQueueBecameNonempty
                            : CoreProfileEventType::PromotionQueueBecameNonempty,
                        TapidGlobalClockNs(), 0u, profile_queue_id,
                        (uint16_t)j.stage_idx);
                }
            }
#endif
            return true;
        }
#ifdef TAPID_TEST_CORE_PROFILE
        if (profile_on) profile_probe->slot_contention_retries++;
#endif
        n_retry++;
    }
#ifdef TAPID_TEST_CORE_PROFILE
    if (profile_on && queue_full_start != 0u) {
        profile_probe->queue_full_ns += TapidGlobalClockNs() - queue_full_start;
    }
#endif
    return false;
}

__device__ bool try_enqueue(
    const Job& j, ScoreBoard* sb, uint64_t retry_limit, JobQueue* jq
#ifdef TAPID_TEST_CORE_PROFILE
    , CoreEnqueueProbe* profile_probe, uint32_t profile_queue_id
#endif
)
{
    if (enqueue_to_ring(j, retry_limit, jq
#ifdef TAPID_TEST_CORE_PROFILE
                        , profile_probe, CoreQueueKind::JobQueue, profile_queue_id
#endif
                        )) {
        sb->n_jobs_published.fetch_add(1u, cuda::memory_order_release);
        return true;
    }
    return false;
}

__device__ bool try_enqueue_without_publish(
    const Job& j, uint64_t retry_limit, JobQueue* jq
#ifdef TAPID_TEST_CORE_PROFILE
    , CoreEnqueueProbe* profile_probe, uint32_t profile_queue_id
#endif
)
{
    return enqueue_to_ring(j, retry_limit, jq
#ifdef TAPID_TEST_CORE_PROFILE
                           , profile_probe, CoreQueueKind::PromotionQueue,
                           profile_queue_id
#endif
                           );
}

__device__ bool try_enqueue_waiting(
    const Job& j, ScoreBoard* sb, uint64_t retry_limit
#ifdef TAPID_TEST_CORE_PROFILE
    , CoreEnqueueProbe* profile_probe = nullptr
#endif
)
{
    JobWaitingList* wl = &sb->waiting_list;
    uint32_t n_retry = 0;
#ifdef TAPID_TEST_CORE_PROFILE
    const bool profile_on = profile_probe != nullptr &&
        CoreProfileCaptureActive(d_config.core_profile);
    uint64_t waitlist_full_start = 0u;
    if (profile_on) profile_probe->attempted++;
#endif
    while (ShouldRun() && n_retry <= retry_limit) {
        if (wl->count.load(cuda::memory_order_acquire) >= wl->capacity) {
#ifdef TAPID_TEST_CORE_PROFILE
            if (profile_on) {
                profile_probe->waitlist_full_retries++;
                if (waitlist_full_start == 0u) waitlist_full_start = TapidGlobalClockNs();
            }
#endif
            n_retry++;
            __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
            continue;
        }
#ifdef TAPID_TEST_CORE_PROFILE
        if (profile_on && waitlist_full_start != 0u) {
            profile_probe->waitlist_full_ns +=
                TapidGlobalClockNs() - waitlist_full_start;
            waitlist_full_start = 0u;
        }
        const uint64_t slot_scan_start = profile_on ? TapidGlobalClockNs() : 0u;
#endif

        const uint32_t ticket = wl->tail.fetch_add(1u, cuda::memory_order_acq_rel);
        uint32_t slot = 0u;
        uint32_t failed_probes = 0u;
        if (TryClaimWaitListSlot(wl, ticket, &slot, &failed_probes)) {
            wl->slots[slot].job = j;
            StoreWaitKey(&wl->keys[slot], WaitKey::FromJob(j));
            __threadfence();
            const uint32_t old_count = wl->count.fetch_add(
                1u, cuda::memory_order_release);
            sb->n_jobs_published.fetch_add(1u, cuda::memory_order_release);
            wl->slots[slot].ready.store(1u, cuda::memory_order_release);
            WaitListSetOccupied(wl, slot);
#ifdef TAPID_TEST_CORE_PROFILE
            if (profile_on) {
                profile_probe->slot_contention_retries += failed_probes;
                profile_probe->published++;
                profile_probe->slot_contention_ns +=
                    TapidGlobalClockNs() - slot_scan_start;
                d_config.core_profile->active_waitlist_jobs.fetch_add(
                    1u, cuda::memory_order_relaxed);
                if (old_count == 0u) {
                    CoreEmitEvent(
                        d_config.core_profile,
                        CoreProfileEventType::WaitListBecameNonempty,
                        TapidGlobalClockNs(), 0u, (uint32_t)j.sb->epoch_id,
                        (uint16_t)j.stage_idx);
                }
            }
#endif
            return true;
        }
#ifdef TAPID_TEST_CORE_PROFILE
        if (profile_on) {
            profile_probe->slot_contention_retries += failed_probes;
            profile_probe->slot_contention_ns += TapidGlobalClockNs() - slot_scan_start;
        }
#endif
        n_retry++;
        __nanosleep(d_config.rt_cfg->nanosleep_slot_wait_ns);
    }
#ifdef TAPID_TEST_CORE_PROFILE
    if (profile_on && waitlist_full_start != 0u) {
        profile_probe->waitlist_full_ns +=
            TapidGlobalClockNs() - waitlist_full_start;
    }
#endif
    return false;
}

// D2.10a: target rotation is issue-scoped, not tile-identity scoped. The
// ScoreBoard snapshot keeps stage-1+ promotion aligned with stage-0 enqueue.
__device__ uint32_t WorkerQueueTarget(const Job& job)
{
    const uint32_t base = (job.sb != nullptr) ? job.sb->worker_base_ind : 0u;
    return (job.job_id + base) % N_WORKERS_PER_DEVICE;
}

// Token metadata compatibility policy (Task 14):
// func_type and directive_type on the DataBlock (BlockClass::Legacy) are debug/compatibility
// fallback fields. Priority rule: pipeline descriptor wins when pipeline != nullptr
// && n_stages > 0; these token fields are used only when the pipeline pointer is null
// (startup before any set_pipeline call). InitOutBuffer propagates them so the output
// buffer reflects the token's original intent; JobIssuer overwrites with the descriptor
// snapshot when one is available, and reads them back as fallback otherwise.
__device__ uint32_t InitOutBuffer(DataBlock* ti, DataBlock* to)
{
    int32_t epoch_id = ti->epoch_id;
    to->epoch_id       = epoch_id;
    to->expert_id      = ti->expert_id;
    to->token_col_n    = ti->token_col_n;
    to->token_row_n    = ti->token_row_n;
    to->dtype          = ti->dtype;   // #71: dtype travels the advance, like TokenId
    to->func_type      = ti->func_type;
    to->directive_type = ti->directive_type;
    to->request_id     = ti->request_id;
    to->count.store(0u, cuda::memory_order_release);
    if (to->valid != nullptr) {
        const uint32_t n = min(to->token_row_n, to->n_rows_meta);
        for (uint32_t r = 0; r < n; r++) to->valid[r] = 0u;
    }
    // Issue #38: TokenId TRAVELS with the row (D1.8). Row-preserving copy for the linear
    // SingleSink advance; route/regroup permutations go through emit_row / MoveRow instead.
    if (ti->token_id != nullptr && to->token_id != nullptr) {
        const uint32_t n = min(min(ti->token_row_n, ti->n_rows_meta), to->n_rows_meta);
        for (uint32_t r = 0; r < n; r++) to->token_id[r] = ti->token_id[r];
    }
    __threadfence();

    return epoch_id;
}

struct PipelineSnapshot {
    uint32_t n_stages;
    StageDirective stages[MAX_PIPELINE_STAGES];
};

__device__ bool ReadPipelineSnapshot(PipelineSnapshot& snapshot)
{
    PipelineDescriptor* pipeline = d_config.pipeline;
    if (pipeline == nullptr) {
        snapshot.n_stages = 0;
        return false;
    }

    while (ShouldRun()) {
        uint32_t v1 = pipeline->version.load(cuda::memory_order_acquire);
        if (v1 & 1u) {
            __nanosleep(d_config.rt_cfg->nanosleep_slot_wait_ns);
            continue;
        }

        uint32_t n_stages = pipeline->n_stages;
        if (n_stages > MAX_PIPELINE_STAGES) {
            snapshot.n_stages = 0;
            return false;
        }

        snapshot.n_stages = n_stages;
        for (uint32_t i = 0; i < n_stages; i++) {
            snapshot.stages[i] = pipeline->stages[i];
        }
        __threadfence_system();

        uint32_t v2 = pipeline->version.load(cuda::memory_order_acquire);
        if (v1 == v2 && ((v2 & 1u) == 0u)) {
            return n_stages > 0;
        }
    }

    snapshot.n_stages = 0;
    return false;
}

// Step 2 — resolve one program step under the SAME seqlock as ReadPipelineSnapshot, but O(1)
// (no whole-array copy). Returns false if no program is loaded, pc is out of range, or the
// version is torn. DESIGN_step2 §6.3 / IMPLEMENT_step2 §D.3.
__device__ bool ReadProgramStep(uint32_t pc, Step& out)
{
    PipelineProgram* prog = d_config.program;
    if (prog == nullptr) return false;

    while (ShouldRun()) {
        uint32_t v1 = prog->version.load(cuda::memory_order_acquire);
        if (v1 & 1u) {
            __nanosleep(d_config.rt_cfg->nanosleep_slot_wait_ns);
            continue;
        }
        uint32_t n = prog->n_steps;
        if (pc >= n) return false;
        Step s = prog->steps[pc];
        __threadfence_system();
        uint32_t v2 = prog->version.load(cuda::memory_order_acquire);
        if (v1 == v2 && ((v2 & 1u) == 0u)) {
            out = s;
            return true;
        }
    }
    return false;
}

struct PipelineFrontier {
    DataBlock* block;
    BlockRef ref;
    bool program_path;
    bool entry_source;
    bool budget_admitted;
    uint32_t reserve_peak;
    Step step;
};

__device__ BlockRef MakeBlockRef(DataBlock* blk)
{
    BlockRef ref{};
    if (blk != nullptr) {
        ref.device_id  = d_config.self_device_id;
        ref.pool_id    = blk->pool_id;
        ref.dblock_id  = blk->dblock_id;
        ref.row_id     = 0u;
        ref.slot_epoch = blk->slot_epoch;
    }
    return ref;
}

__device__ bool ProgramLoaded()
{
    PipelineProgram* prog = d_config.program;
    return prog != nullptr && prog->n_steps > 0u;
}

__device__ bool TryClaimReadyBlock(DataBlock* blk)
{
    return SubstrateTryClaimStatus(blk, B_READY, B_INUSE);
}

__device__ DataBlock* BlockFromRef(const BlockRef& ref)
{
    if (ref.pool_id == POOL_WORK && ref.dblock_id < d_config.work_pool_size) {
        return d_config.work_pool[ref.dblock_id];
    }
    if (ref.pool_id == POOL_TERMINAL && ref.dblock_id < d_config.term_in_size) {
        return d_config.term_in[ref.dblock_id];
    }
    return nullptr;
}

__device__ bool TryClaimBlockOnce(
    DataBlock** pool,
    size_t pool_size,
    BufferStatus old_status,
    BufferStatus new_status,
    DataBlock** out)
{
    *out = nullptr;
    for (size_t i = 0; i < pool_size; i++) {
        DataBlock* blk = pool[i];
        if (blk == nullptr) continue;
        // Step 4.5 (#30/#31): reception-ring slots are sender-fed — never claimable as
        // local sinks/spares. They re-enter circulation only via the READY-frontier scan.
        if (blk->recv_src_device != 0xFFFFFFFFu) continue;
        if (SubstrateTryClaimStatus(blk, old_status, new_status)) {
            *out = blk;
            return true;
        }
    }
    return false;
}

__device__ bool TryClaimCleanBlock(
    DataBlock** pool,
    size_t pool_size,
    BufferStatus new_status,
    DataBlock** out)
{
    return TryClaimBlockOnce(pool, pool_size, B_CLEANED, new_status, out);
}

__device__ bool TryReserveWorkBudget(uint32_t amount, uint32_t* free_before = nullptr)
{
    if (free_before != nullptr) *free_before = 0xFFFFFFFFu;
    if (amount == 0u) return true;
    auto* free_counter = d_config.work_pool_free;
    if (free_counter == nullptr) return true;

    uint32_t old = free_counter->load(cuda::memory_order_acquire);
    while (old >= amount) {
        if (free_counter->compare_exchange_weak(
                old, old - amount,
                cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
            if (free_before != nullptr) *free_before = old;
            return true;
        }
    }
    return false;
}

// Returns the counter value BEFORE the add (0xFFFFFFFF when no counter / zero amount),
// so trace emit points can record free_before/free_after without a second load.
__device__ uint32_t ReturnWorkBudget(uint32_t amount)
{
    if (amount != 0u && d_config.work_pool_free != nullptr) {
        return d_config.work_pool_free->fetch_add(amount, cuda::memory_order_acq_rel);
    }
    return 0xFFFFFFFFu;
}

__device__ bool ReadProgramReservePeak(uint32_t pc, uint32_t& out)
{
    PipelineProgram* prog = d_config.program;
    if (prog == nullptr) return false;

    while (ShouldRun()) {
        uint32_t v1 = prog->version.load(cuda::memory_order_acquire);
        if (v1 & 1u) {
            __nanosleep(d_config.rt_cfg->nanosleep_slot_wait_ns);
            continue;
        }
        uint32_t n = prog->n_steps;
        if (pc >= n) return false;
        uint32_t reserve = prog->reserve_peak[pc];
        __threadfence_system();
        uint32_t v2 = prog->version.load(cuda::memory_order_acquire);
        if (v1 == v2 && ((v2 & 1u) == 0u)) {
            out = reserve;
            return reserve > 0u;
        }
    }
    return false;
}

__device__ uint32_t SopFanoutCount(const SOP* sop)
{
    if (sop == nullptr || sop->fanout != FanoutRule::BulkByDevice) return 1u;
    // Issue #63: BulkByDevice fan-out spans the LAUNCHED topology, not the
    // compiled capacity.
    const uint32_t active = d_config.active_device_count;
    uint32_t n = (sop->combine_rule.expected_static != 0u)
                     ? (uint32_t)sop->combine_rule.expected_static
                     : active;
    return (n > active) ? active : n;
}

__device__ uint32_t SopGatherSourceCount(const SOP* sop)
{
    if (sop == nullptr || sop->fetch != FetchRule::GatherByKeyWindow) return 1u;
    // #34: the per-sequence window recipe consumes contributions ON ARRIVAL — one source
    // per issue, no K-whole-block barrier (that barrier is exactly what parked ring slots).
    if (sop->has_combine != 0u && sop->combine_rule.emit == EmitRule::EmitPerSequence) {
        return 1u;
    }
    uint32_t n = (sop->combine_rule.expected_static != 0u)
                     ? (uint32_t)sop->combine_rule.expected_static
                     : 1u;
    return (n > (uint32_t)MAX_JOB_INPUTS) ? (uint32_t)MAX_JOB_INPUTS : n;
}

// ---- Step 4.5 cross-device reception rings (issues #30/#31) ----
// Destination mask convention for BulkByDevice SOPs: stage[0].params.gemm.split_k is a
// logical-device bitmask (bit d => device d is a fan-out destination). 0 = Tier-1 local
// fan-out (recv table = local reserved slabs, slot-indexed) — unchanged behavior.
__device__ uint32_t SopFanoutDeviceMask(const SOP* sop)
{
    if (sop == nullptr || sop->fanout != FanoutRule::BulkByDevice) return 0u;
    return sop->stage[0].params.gemm.split_k;
}

// Sender-local ring mirror: claims issued to each destination device's ring (this device's
// dedicated ring ON the receiver). Single writer = JobIssuer thread 0. Credit = ring depth
// minus (claimed - receiver's release count, read over P2P — plain load, zero remote RMW).
__device__ uint32_t g_recv_claimed[MAX_DEVICES];

__device__ bool PeerRingHasCredit(uint32_t dst)
{
    auto* released_arr = d_config.peer_recv_released[dst];
    if (released_arr == nullptr) return false;
    // Issue #45: PER-SLOT credit. Claim i lands in slot i%depth; that exact slot must
    // have been released i/depth times (its epoch fully recycled) — a ring-wide count
    // can be satisfied by a DIFFERENT slot when consumption is out of order.
    const uint32_t i = g_recv_claimed[dst];
    const uint32_t slot = i % (uint32_t)N_RECV_RING_DEPTH;
    const uint32_t cell = d_config.self_device_id * (uint32_t)N_RECV_RING_DEPTH + slot;
    const uint32_t released = released_arr[cell].load(cuda::memory_order_acquire);
    // Slot i%depth has been used floor(i/depth) times before this claim; every prior
    // use must have completed its release for the slot to be free.
    return released >= i / (uint32_t)N_RECV_RING_DEPTH;
}

// Commit one ring claim on device dst: returns the peer descriptor (P2P pointer, metadata
// writes only) and the logical ref the workers use for single-shot payload/sidecar decode.
// slot_epoch is sender-computable: each slot's epoch bumps exactly once per release, and
// claims round-robin the ring, so claim i carries epoch floor(i / depth).
__device__ DataBlock* ClaimPeerRecvSlot(uint32_t dst, BlockRef* ref_out)
{
    const uint32_t self = d_config.self_device_id;
    const uint32_t i = g_recv_claimed[dst]++;
    const uint32_t slot = i % (uint32_t)N_RECV_RING_DEPTH;
    const uint32_t ring_idx = self * (uint32_t)N_RECV_RING_DEPTH + slot;
    DataBlock* peer = d_config.peer_recv_block[dst][ring_idx];
    ref_out->device_id  = dst;
    ref_out->pool_id    = POOL_WORK;
    ref_out->dblock_id  = (uint32_t)N_WORK_SLABS + ring_idx;
    ref_out->row_id     = 0u;
    ref_out->slot_epoch = i / (uint32_t)N_RECV_RING_DEPTH;
    return peer;
}

// Sender-side peer descriptor publication (#31): plain P2P field writes; NO remote atomics
// beyond the final system-scope status stores. The receiver-side count/valid state was
// reset by the receiver at release, so this writes only what travels with the batch.
__device__ void InitRemoteOutBuffer(DataBlock* ti, DataBlock* to, uint32_t pc_out)
{
    to->epoch_id       = ti->epoch_id;
    to->expert_id      = ti->expert_id;
    to->token_col_n    = ti->token_col_n;
    to->token_row_n    = ti->token_row_n;
    to->dtype          = ti->dtype;   // #71: dtype travels the advance, like TokenId
    to->func_type      = ti->func_type;
    to->directive_type = ti->directive_type;
    to->request_id     = ti->request_id;
    to->bound_sb       = nullptr;             // receiver owns it via land-!=-run admission
    to->pc             = pc_out;
    Step s;
    if (ReadProgramStep(pc_out, s)) {         // same program on every device (SetProgram)
        to->block_class = s.node_kind;
        to->layer_idx   = s.layer_idx;
    }
    to->status.store(B_FILLING, cuda::memory_order_release);
    __threadfence_system();
}

// Receiver-side ring release: zero the consumed occupancy prefix, recycle the descriptor,
// and bump the per-sender release counter so the sender's local mirror regains credit.
__device__ void RecvReleaseSlab(DataBlock* blk)
{
    if (blk == nullptr || blk->recv_src_device == 0xFFFFFFFFu) return;
    if (blk->valid != nullptr) {
        const uint32_t n = min(blk->token_row_n, blk->n_rows_meta);
        for (uint32_t r = 0; r < n; r++) blk->valid[r] = 0u;
    }
    blk->count.store(0u, cuda::memory_order_release);
    const uint32_t cell = blk->dblock_id - (uint32_t)N_WORK_SLABS;  // == src*depth + slot
    SubstrateReleaseToCleaned(blk);
    if (d_config.recv_released != nullptr && cell < (uint32_t)MAX_RECV_SLABS) {
        d_config.recv_released[cell].fetch_add(1u, cuda::memory_order_release);
    }
}

// ---- Step 4.5 #34: combine-window substrate (ReadyEmitSelector realization) ----
// One active window per combine pc per device. The window sink is a RETAINED work slab
// (Step-2 §5.9 retained sink): consume-on-arrival accumulates each landed contribution
// block into it (arrival released to its reception ring immediately — rings free early),
// and per-sequence cohorts emit the moment ready_rows == TokenId.seq_rows — never a
// whole-block fire (D3.6 discriminant). Bookkeeping is JobIssuer-thread-0-owned; SBW only
// clears the in-flight flag at batch completion (single-writer split, #41 discipline).

static const uint32_t MAX_COMBINE_WINDOWS = 2;
static const uint32_t MAX_WINDOW_SEQS     = 8;
enum : uint32_t { WIN_FREE = 0, WIN_CONSUME = 1, WIN_EMIT = 2 };

struct CombineWindow {
    uint32_t   pc;                       // INVALID_PC = closed
    DataBlock* sink;                     // retained window sink (work slab, off-ledger)
    uint32_t   cursor;                   // rows placed (seq bases allocated from here)
    uint32_t   n_seqs;
    uint32_t   n_emitted;
    // in_flight: WIN_CONSUME/WIN_EMIT set by JobIssuer at issue; cleared to WIN_FREE by
    // SBW when the corresponding batch completes (device-scope handshake).
    cuda::atomic<uint32_t, cuda::thread_scope_device> in_flight;
    uint64_t   seq_ids[MAX_WINDOW_SEQS];
    uint32_t   seq_base[MAX_WINDOW_SEQS];
    uint32_t   seq_rows[MAX_WINDOW_SEQS];
    uint32_t   seq_ready[MAX_WINDOW_SEQS];   // rows with arrived == expected
    uint8_t    seq_emitted[MAX_WINDOW_SEQS];
};

__device__ CombineWindow g_windows[MAX_COMBINE_WINDOWS];
__device__ uint32_t g_windows_init = 0u;   // zero-init'd module load; pc 0 is a valid pc!

__device__ void InitCombineWindowsOnce()
{
    if (g_windows_init != 0u) return;
    for (uint32_t w = 0; w < MAX_COMBINE_WINDOWS; w++) {
        g_windows[w].pc = INVALID_PC;
        g_windows[w].sink = nullptr;
        g_windows[w].in_flight.store(WIN_FREE, cuda::memory_order_relaxed);
    }
    g_windows_init = 1u;
}

__device__ CombineWindow* FindWindow(uint32_t pc)
{
    for (uint32_t w = 0; w < MAX_COMBINE_WINDOWS; w++) {
        if (g_windows[w].pc == pc) return &g_windows[w];
    }
    return nullptr;
}

// Open (or find) the window for a combine pc. Charges 1 work-budget unit and claims a
// clean local slab as the retained sink. nullptr = no slot/budget/slab right now (retry).
__device__ CombineWindow* OpenCombineWindow(uint32_t pc)
{
    CombineWindow* win = FindWindow(pc);
    if (win != nullptr) return win;
    CombineWindow* free_slot = nullptr;
    for (uint32_t w = 0; w < MAX_COMBINE_WINDOWS; w++) {
        if (g_windows[w].pc == INVALID_PC) { free_slot = &g_windows[w]; break; }
    }
    if (free_slot == nullptr) return nullptr;
    if (!TryReserveWorkBudget(1u)) return nullptr;
    DataBlock* sink = nullptr;
    if (!TryClaimCleanBlock(d_config.work_pool, d_config.work_pool_size, B_FILLING, &sink)) {
        ReturnWorkBudget(1u);
        return nullptr;
    }
    sink->retained_sink = 1u;
    sink->bound_sb = nullptr;
    sink->token_col_n = 0u;
    sink->token_row_n = 0u;
    sink->pc = pc;                 // the window LIVES at the combine pc (emit re-resolves it)
    sink->request_id = 0u;
    free_slot->pc = pc;
    free_slot->sink = sink;
    free_slot->cursor = 0u;
    free_slot->n_seqs = 0u;
    free_slot->n_emitted = 0u;
    free_slot->in_flight.store(WIN_FREE, cuda::memory_order_release);
    return free_slot;
}

__device__ void CloseCombineWindow(CombineWindow* win)
{
    if (win == nullptr || win->sink == nullptr) return;
    win->sink->retained_sink = 0u;
    SubstrateReleaseToCleaned(win->sink);
    ReturnWorkBudget(1u);
    win->pc = INVALID_PC;
    win->sink = nullptr;
}

// ---- Step 3 substrate pull-forward (2026-07-07): PINNED held-source lease registry ----
//
// A Pinned source is a work-pool block claimed as B_INUSE and held across multiple SOP
// firings (the lease outlives any single batch's scoreboard, like the #34 retained window
// sink). The substrate primitive (SubstrateClaimPinned/SubstrateReleasePinned) lives in
// data_substrate.cuh; THIS registry is the per-pc "held across firings" tracking + the
// budget-charged open/close. OpenPinnedSource is idempotent — a second issue of the same
// pc returns the existing slot (the lease is held, slabs reused, no re-claim) — which is
// exactly the "across firings" semantic. ClosePinnedSource is the explicit release (a
// real residual client would call it at the data-dependent close; the 5a synthetic gate
// drives it directly). No kernel, no routing knowledge. PINNED is entirely 5a substrate.
// The struct + MAX_PINNED_SLOTS live in scheduler_daemons.cuh so tests can inspect slots.

__device__ PinnedSourceSlot g_pinned_sources[MAX_PINNED_SLOTS];
__device__ uint32_t g_pinned_init = 0u;   // zero-init'd module load; pc 0 is a valid pc!

__device__ void InitPinnedSourcesOnce()
{
    if (g_pinned_init != 0u) return;
    for (uint32_t i = 0; i < MAX_PINNED_SLOTS; i++) {
        g_pinned_sources[i].pc = INVALID_PC;
        g_pinned_sources[i].n_pinned = 0u;
    }
    g_pinned_init = 1u;
}

__device__ PinnedSourceSlot* FindPinnedSource(uint32_t pc)
{
    for (uint32_t i = 0; i < MAX_PINNED_SLOTS; i++) {
        if (g_pinned_sources[i].pc == pc) return &g_pinned_sources[i];
    }
    return nullptr;
}

// Open (or find) the pinned source set for a pc. Idempotent: a second call for the same
// pc returns the existing slot (the lease is held across firings — no re-claim). Charges
// n_pinned work-budget units on the FIRST open only. Returns nullptr on no free slot,
// budget shortfall, or pool shortfall (caller retries). All-or-nothing slab claim: on a
// partial claim, releases the partial set and returns the budget.
__device__ PinnedSourceSlot* OpenPinnedSource(uint32_t pc, uint32_t n_pinned)
{
    InitPinnedSourcesOnce();
    PinnedSourceSlot* existing = FindPinnedSource(pc);
    if (existing != nullptr) return existing;   // idempotent reuse — the "across firings" gate
    if (n_pinned == 0u) return nullptr;
    PinnedSourceSlot* free_slot = nullptr;
    for (uint32_t i = 0; i < MAX_PINNED_SLOTS; i++) {
        if (g_pinned_sources[i].pc == INVALID_PC) { free_slot = &g_pinned_sources[i]; break; }
    }
    if (free_slot == nullptr) return nullptr;
    if (!TryReserveWorkBudget(n_pinned)) return nullptr;
    for (uint32_t i = 0; i < n_pinned; i++) free_slot->slabs[i] = nullptr;
    uint32_t claimed = 0u;
    for (size_t i = 0; i < d_config.work_pool_size && claimed < n_pinned; i++) {
        DataBlock* blk = nullptr;
        if (SubstrateClaimPinned(d_config.work_pool, d_config.work_pool_size, &blk)) {
            free_slot->slabs[claimed++] = blk;
        } else {
            break;   // pool exhausted before satisfying n_pinned
        }
    }
    if (claimed < n_pinned) {
        for (uint32_t i = 0; i < claimed; i++) SubstrateReleasePinned(free_slot->slabs[i]);
        ReturnWorkBudget(n_pinned);
        return nullptr;
    }
    free_slot->pc = pc;
    free_slot->n_pinned = n_pinned;
    return free_slot;
}

// Release a pinned source set (the explicit close). Releases every held slab and returns
// the n_pinned budget units. Idempotent over a pc with no open slot.
__device__ void ClosePinnedSource(uint32_t pc)
{
    PinnedSourceSlot* slot = FindPinnedSource(pc);
    if (slot == nullptr) return;
    const uint32_t n = slot->n_pinned;
    for (uint32_t i = 0; i < n; i++) {
        SubstrateReleasePinned(slot->slabs[i]);
        slot->slabs[i] = nullptr;
    }
    slot->pc = INVALID_PC;
    slot->n_pinned = 0u;
    if (n > 0u) ReturnWorkBudget(n);
}

// Consume-time placement (JobIssuer thread 0; serialized by in_flight). Stamps the
// arrival's DestRoute with the window destination (batch_id = seq_base + pos; kv_loc:
// 0 = first branch STOREs, 1 = later branches ACCUMULATE) and updates the window's
// per-row ContribCount + per-seq ready counters. Returns false on window overflow.
__device__ bool PlaceArrivalRows(
    CombineWindow* win, DataBlock* arrival, uint32_t output_cols, uint16_t k_static)
{
    if (win->sink->token_col_n == 0u) {
        win->sink->token_col_n = output_cols;
    } else if (win->sink->token_col_n != output_cols) {
        return false;
    }
    const uint32_t n = min(arrival->token_row_n, arrival->n_rows_meta);
    for (uint32_t r = 0; r < n; r++) {
        const TokenId tok = arrival->token_id[r];
        int s = -1;
        for (uint32_t i = 0; i < win->n_seqs; i++) {
            if (win->seq_ids[i] == tok.seq_id) { s = (int)i; break; }
        }
        if (s < 0) {
            if (win->n_seqs >= MAX_WINDOW_SEQS) return false;
            if (tok.seq_rows == 0u) return false;
            const uint32_t rows = tok.seq_rows;
            if (win->cursor + rows > win->sink->n_rows_meta) return false;
            s = (int)win->n_seqs;
            win->seq_ids[s]     = tok.seq_id;
            win->seq_base[s]    = win->cursor;
            win->seq_rows[s]    = rows;
            win->seq_ready[s]   = 0u;
            win->seq_emitted[s] = 0u;
            // The window sink is a recycled work slab — scrub the sequence's row range
            // (stale ContribCount from a previous life would corrupt the arrival math).
            for (uint32_t z = win->cursor; z < win->cursor + rows; z++) {
                win->sink->contrib_count[z] = ContribCount{0u, 0u};
            }
            win->cursor += rows;
            win->n_seqs++;
        }
        const uint32_t dest = win->seq_base[s] + tok.pos;
        ContribCount cc = win->sink->contrib_count[dest];
        if (cc.expected == 0u) {
            // First contribution for this row. The combine's DECLARED static k is the
            // authority in this slice: the travelling contrib stamp reflects the LAST
            // hop's fan-out (a k=1 return leg would understate the join width). The
            // travelling value becomes authoritative with M3 dynamic counts (5b).
            const uint16_t exp = (k_static != 0u)
                                     ? k_static
                                     : ((arrival->contrib_count != nullptr)
                                            ? arrival->contrib_count[r].expected
                                            : 1u);
            cc.expected = (exp != 0u) ? exp : 1u;
            cc.arrived  = 0u;
            win->sink->token_id[dest] = tok;
        }
        DestRoute route{};
        route.batch_id = dest;
        route.kv_loc   = (cc.arrived == 0u) ? 0u : 1u;   // store vs accumulate
        arrival->dest_route[r] = route;
        cc.arrived++;
        win->sink->contrib_count[dest] = cc;
        if (cc.arrived == cc.expected) win->seq_ready[s]++;
    }
    if (win->cursor > win->sink->token_row_n) win->sink->token_row_n = win->cursor;
#ifdef TAPID_TEST_PIPELINE_TRACE
    // Rate-limited window-state debug: fine for the Step-4.5 gates; a real 5b per-seq
    // workload would otherwise print once per contribution block.
    {
        static __device__ uint32_t s_place_log = 0u;
        if ((s_place_log++ % 64u) < 8u) {
            printf("[gpu%u] win pc=%u consumed req=%llu rows=%u -> nseqs=%u",
                   d_config.self_device_id, win->pc,
                   (unsigned long long)arrival->request_id, n, win->n_seqs);
            for (uint32_t i = 0; i < win->n_seqs; i++) {
                printf(" [seq %llu ready %u/%u%s]", (unsigned long long)win->seq_ids[i],
                       win->seq_ready[i], win->seq_rows[i],
                       win->seq_emitted[i] ? " EMITTED" : "");
            }
            printf("\n");
        }
    }
#endif
    return true;
}

// Emit-time cohort stamping (JobIssuer thread 0). The cohort is contiguous
// [base, base+rows) by pos-placement; window DestRoute maps it to a dense emit block
// (kv_loc = 1 marks cohort rows for the EmitCohort body; everything else 0).
__device__ void StampEmitCohort(CombineWindow* win, uint32_t s)
{
    const uint32_t base = win->seq_base[s];
    const uint32_t rows = win->seq_rows[s];
    for (uint32_t r = 0; r < win->cursor; r++) {
        DestRoute route{};
        const bool cohort = (r >= base) && (r < base + rows);
        route.batch_id = cohort ? (r - base) : 0u;
        route.kv_loc   = cohort ? 1u : 0u;
        win->sink->dest_route[r] = route;
    }
}

// Selector scan: first ready-and-unemitted sequence, or -1.
__device__ int FindReadyCohort(const CombineWindow* win)
{
    for (uint32_t s = 0; s < win->n_seqs; s++) {
        if (!win->seq_emitted[s] && win->seq_ready[s] == win->seq_rows[s]) return (int)s;
    }
    return -1;
}

// True when the JobIssuer's window pre-scan has work (a cohort to emit, or a drained
// window to close). The BLOCKING frontier scan must bail out on this — otherwise the
// issuer sits inside FetchHighestPcReady with nothing READY while a ready cohort
// starves (the pre-scan only runs between claim attempts).
__device__ bool CombineWindowHasWork()
{
    if (g_windows_init == 0u) return false;
    for (uint32_t w = 0; w < MAX_COMBINE_WINDOWS; w++) {
        const CombineWindow* win = &g_windows[w];
        if (win->pc == INVALID_PC) continue;
        if (win->in_flight.load(cuda::memory_order_acquire) != WIN_FREE) continue;
        if (win->n_seqs > 0u && win->n_emitted == win->n_seqs) return true;   // close
        if (FindReadyCohort(win) >= 0) return true;                           // emit
    }
    return false;
}

__device__ bool SameGatherKey(const DataBlock* a, const DataBlock* b)
{
    return a != nullptr && b != nullptr &&
           a->pc == b->pc &&
           a->request_id == b->request_id;
}

__device__ uint32_t CountReadySameGatherKey(
    const DataBlock* key,
    DataBlock** pool_a, size_t n_a,
    DataBlock** pool_b, size_t n_b)
{
    uint32_t n = 0u;
    for (size_t i = 0; i < n_a; i++) {
        DataBlock* blk = pool_a[i];
        if (blk != nullptr &&
            blk->status.load(cuda::memory_order_acquire) == B_READY &&
            SameGatherKey(key, blk)) {
            n++;
        }
    }
    for (size_t i = 0; i < n_b; i++) {
        DataBlock* blk = pool_b[i];
        if (blk != nullptr &&
            blk->status.load(cuda::memory_order_acquire) == B_READY &&
            SameGatherKey(key, blk)) {
            n++;
        }
    }
    return n;
}

__device__ bool FetchCandidateReady(
    DataBlock* blk,
    DataBlock** pool_a, size_t n_a,
    DataBlock** pool_b, size_t n_b)
{
    if (blk == nullptr) return false;
    Step step;
    if (!ReadProgramStep(blk->pc, step)) return true;
    SopLookup lk = SopFor(step.node_kind);
    if (!lk.available) return true;
    const uint32_t need = SopGatherSourceCount(lk.sop);
    if (need <= 1u) return true;
    return CountReadySameGatherKey(blk, pool_a, n_a, pool_b, n_b) >= need;
}

__device__ void ResetReservedSet(ReservedSet& rs)
{
    for (uint32_t i = 0; i < M_MAX; i++) {
        rs.slab[i] = BlockRef{};
        rs.role[i] = (uint8_t)ReservedRole::Empty;
        rs.active[i] = 0u;
    }
    rs.n = 0u;
    rs.direction = 0u;
    rs.reserve_peak = 0u;
}

__device__ bool AddReservedBlock(ReservedSet& rs, DataBlock* blk, ReservedRole role, uint8_t active)
{
    if (blk == nullptr || rs.n >= M_MAX) return false;
    uint32_t slot = rs.n++;
    rs.slab[slot] = MakeBlockRef(blk);
    rs.role[slot] = (uint8_t)role;
    rs.active[slot] = active;
    blk->bound_sb = nullptr;
    return true;
}

__device__ void MarkReservedRole(ScoreBoard* sb, DataBlock* blk, ReservedRole role, uint8_t active)
{
    if (sb == nullptr || blk == nullptr) return;
    ReservedSet& rs = sb->reserved_set;
    for (uint32_t i = 0; i < rs.n; i++) {
        DataBlock* cur = BlockFromRef(rs.slab[i]);
        if (cur == blk) {
            rs.role[i] = (uint8_t)role;
            rs.active[i] = active;
            return;
        }
    }
}

__device__ bool ReservedSetContains(ScoreBoard* sb, DataBlock* blk)
{
    if (sb == nullptr || blk == nullptr) return false;
    ReservedSet& rs = sb->reserved_set;
    for (uint32_t i = 0; i < rs.n; i++) {
        if (BlockFromRef(rs.slab[i]) == blk) return true;
    }
    return false;
}

__device__ DataBlock* FetchHighestPcReady(
    DataBlock** pool_a, size_t n_a,
    DataBlock** pool_b, size_t n_b)
{
    while (ShouldRun()) {
        DataBlock* best = nullptr;
        uint32_t best_pc = 0u;

        for (size_t i = 0; i < n_a; i++) {
            DataBlock* blk = pool_a[i];
            if (blk == nullptr) continue;
            if (blk->status.load(cuda::memory_order_acquire) != B_READY) continue;
            if (blk->pc == INVALID_PC) continue;
            if (!FetchCandidateReady(blk, pool_a, n_a, pool_b, n_b)) continue;
            if (best == nullptr || blk->pc > best_pc) {
                best = blk;
                best_pc = blk->pc;
            }
        }

        for (size_t i = 0; i < n_b; i++) {
            DataBlock* blk = pool_b[i];
            if (blk == nullptr) continue;
            if (blk->status.load(cuda::memory_order_acquire) != B_READY) continue;
            if (blk->pc == INVALID_PC) continue;
            if (!FetchCandidateReady(blk, pool_a, n_a, pool_b, n_b)) continue;
            if (best == nullptr || blk->pc > best_pc) {
                best = blk;
                best_pc = blk->pc;
            }
        }

        if (best != nullptr && TryClaimReadyBlock(best)) {
            return best;
        }
        // #34: a ready cohort / drained window outranks waiting for a new frontier —
        // return to the JobIssuer loop so its window pre-scan can fire.
        if (CombineWindowHasWork()) {
            return nullptr;
        }
        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
    return nullptr;
}

__device__ bool PopulateProgramFrontier(PipelineFrontier& frontier, DataBlock* src)
{
    frontier.block = src;
    frontier.ref = MakeBlockRef(src);
    frontier.program_path = true;
    // Step 4.5 (#31, land != run): a landed cross-device block (work pool, no bound
    // ledger) admits like a terminal entry — budget charge + fresh scoreboard +
    // BindEntryReservedSet — it never inherits a sender-local bound_sb.
    frontier.entry_source = (src->pool_id == POOL_TERMINAL) || (src->bound_sb == nullptr);

    if (src->pool_id == POOL_WORK && src->recv_src_device != 0xFFFFFFFFu) {
        // Issue #32: boundary-arrive lineage — the receiver JobIssuer claimed a landed
        // reception block as its frontier source.
        TAPID_TRACE(TraceEvent::BoundaryArrive,
                    (uint8_t)src->pool_id, 0xFFu, 0u,
                    src->dblock_id, 0xFFFFFFFFu, src->pc, INVALID_PC,
                    (uint32_t)src->request_id, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu,
                    0xFFFFu, 0xFFFFu,
                    (uint8_t)src->recv_src_device, (uint8_t)d_config.self_device_id);
    }

    if (!ReadProgramStep(src->pc, frontier.step)) {
        src->status.store(B_ERROR, cuda::memory_order_release);
        return false;
    }
    if (!ReadProgramReservePeak(src->pc, frontier.reserve_peak)) {
        src->status.store(B_ERROR, cuda::memory_order_release);
        return false;
    }
    return true;
}

// ---- Mode L / Mode P (traced follow, D2.11 / DESIGN §5.3; Step 4.5 #35/#36) ----
// JobIssuer holds the block it just stamped and polls THAT block instead of scanning; it
// admits no other batch until the traced one releases the gate. State is written only by
// the JobIssuer block's thread 0 (one JobIssuer per device), so plain __device__ globals
// suffice. Step 4.5 extends the device-local trace across a device boundary:
//  - Mode L (#36): when the traced batch leaves THIS device and this device is the batch's
//    ORIGIN (admitted here from a terminal source), the gate holds in AWAIT_RETURN keyed by
//    the traveling label (request_id == TokenId.seq_id) until the batch lands back or its
//    remote terminal releases the recv ring; a non-origin device drops the trace on leave.
//  - Mode P (#35): the gate releases at the DEVICE-BOUNDARY (or terminal) issue — admit
//    the next batch at the leaving boundary, never wait for physical departure/return.
enum : uint32_t {
    MODE_L_IDLE = 0, MODE_L_TRACING = 1, MODE_L_AWAIT_TERMINAL = 2, MODE_L_AWAIT_RETURN = 3
};
__device__ uint32_t   g_mode_l_state = MODE_L_IDLE;
__device__ DataBlock* g_mode_l_block = nullptr;
__device__ uint32_t   g_mode_l_epoch = 0u;
__device__ uint64_t   g_mode_l_seq = 0u;      // traveling label while AWAIT_RETURN (#36)
__device__ bool       g_mode_l_origin = false; // traced batch was admitted here from terminal
__device__ uint32_t   worker_base_cursor = 0u; // D2.10a, written only by JobIssuer thread 0
// S1 shadow accounting. Written only by JobIssuer thread 0 (one JobIssuer CTA
// per device), so plain globals are enough — no atomics needed.
// S3 watchdog cadence. 10 ms of device clock; the stall threshold is far above
// any legitimate SOP so a healthy gate never reports.
inline constexpr uint64_t kHealthSweepPeriodNs = 10ull * 1000ull * 1000ull;
inline constexpr uint32_t kHealthStallReportMs = 2000u;
__device__ uint64_t   g_health_last_sweep_ns = 0ull;
__device__ uint32_t   g_health_reported = 0u;
__device__ uint32_t   g_graph_shadow_batches = 0u;
__device__ uint32_t   g_graph_shadow_mismatch = 0u;
__device__ uint32_t   g_graph_shadow_skipped = 0u;

__device__ bool ClaimPipelineSourceTraced(PipelineFrontier& frontier)
{
    // A recycled slot (slot_epoch moved on) means the traced batch was released
    // (terminal consumed, or error cleanup) — drop the stale trace.
    if ((g_mode_l_state == MODE_L_TRACING || g_mode_l_state == MODE_L_AWAIT_TERMINAL) &&
        (g_mode_l_block == nullptr || g_mode_l_block->slot_epoch != g_mode_l_epoch)) {
        g_mode_l_state = MODE_L_IDLE;
    }

    if (g_mode_l_state == MODE_L_AWAIT_TERMINAL) {
        // The terminal sink stays B_FILLING until SBW publishes it B_READY on batch
        // completion; any other status means the batch has terminated (or moved on).
        if (g_mode_l_block->status.load(cuda::memory_order_acquire) == B_FILLING) {
            __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
            return false;
        }
        g_mode_l_state = MODE_L_IDLE;
    }

    if (g_mode_l_state == MODE_L_AWAIT_RETURN) {
        // #36: the traced batch is on a peer. Admit NOTHING until its traveling label
        // lands back on a reception slot here (zig-zag return / remote-terminal re-entry).
        for (size_t i = 0; i < d_config.work_pool_size; i++) {
            DataBlock* blk = d_config.work_pool[i];
            if (blk == nullptr || blk->recv_src_device == 0xFFFFFFFFu) continue;
            if (blk->status.load(cuda::memory_order_acquire) != B_READY) continue;
            if (blk->request_id != g_mode_l_seq) continue;
            if (TryClaimReadyBlock(blk)) {
                g_mode_l_state = MODE_L_TRACING;   // re-lock; issue path re-stamps the sink
                g_mode_l_block = blk;
                g_mode_l_epoch = blk->slot_epoch;
                return PopulateProgramFrontier(frontier, blk);
            }
        }
        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
        return false;
    }

    if (g_mode_l_state == MODE_L_TRACING) {
        DataBlock* blk = g_mode_l_block;
        BufferStatus st = blk->status.load(cuda::memory_order_acquire);
        if (st == B_ERROR) {                     // traced batch errored — release the trace
            g_mode_l_state = MODE_L_IDLE;
            return false;
        }
        if (!TryClaimReadyBlock(blk)) {          // poll the stamped successor, zero scan
            __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
            return false;
        }
        return PopulateProgramFrontier(frontier, blk);
    }

    // Idle: admit the next batch (or resume an untraced orphan) via the same
    // drain-priority scan Mode T uses; the trace locks on at the next issue.
    DataBlock* src = FetchHighestPcReady(
        d_config.term_in, d_config.term_in_size,
        d_config.work_pool, d_config.work_pool_size);
    if (src == nullptr) return false;
    return PopulateProgramFrontier(frontier, src);
}

__device__ bool ClaimPipelineSource(PipelineFrontier& frontier, uint32_t* legacy_cursor)
{
    frontier = PipelineFrontier{};

    if (!ProgramLoaded()) {
        // Single-pass, NON-blocking claim (round-robin cursor preserved). ClaimPipelineSource
        // must re-check ProgramLoaded() every JobIssuer iteration: a blocking FetchBuffer here
        // outlives a live SetProgram install, and the first post-install batch would then be
        // claimed by the stale Legacy fetch and run single-op (Gate B1 catches exactly this).
        DataBlock* src = nullptr;
        for (size_t i = 0; i < d_config.term_in_size && src == nullptr; i++) {
            uint32_t idx = (uint32_t)((*legacy_cursor + i) % d_config.term_in_size);
            DataBlock* blk = d_config.term_in[idx];
            if (blk == nullptr) continue;
            if (SubstrateTryClaimStatus(blk, B_READY, B_INUSE)) {
                *legacy_cursor = (idx + 1u) % (uint32_t)d_config.term_in_size;
                src = blk;
            }
        }
        if (src == nullptr) {
            __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
            return false;
        }
        frontier.block = src;
        frontier.ref = MakeBlockRef(src);
        frontier.program_path = false;
        frontier.entry_source = (src->pool_id == POOL_TERMINAL);
        return true;
    }

    SchedMode mode = d_config.rt_cfg->sched_mode;
    if (mode == SchedMode::L || mode == SchedMode::P) {
        // Step 4.5 (#35): Mode P shares the traced-follow machinery; the difference is
        // WHERE the admission gate releases (leaving boundary vs terminal) — set at issue.
        return ClaimPipelineSourceTraced(frontier);
    }

    DataBlock* src = FetchHighestPcReady(
        d_config.term_in, d_config.term_in_size,
        d_config.work_pool, d_config.work_pool_size);
    if (src == nullptr) return false;
    return PopulateProgramFrontier(frontier, src);
}

// The ScoreBoard's slot in d_config.sb[]. Identity comparison over a table of
// N_SCORE_BOARD pointers — the boards are allocated once and never move.
__device__ uint32_t ScoreBoardIndexOf(const ScoreBoard* sb)
{
    if (sb == nullptr || d_config.sb == nullptr) return 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < (uint32_t)d_config.sb_size; i++) {
        if (d_config.sb[i] == sb) return i;
    }
    return 0xFFFFFFFFu;
}

// ---- S2: static slab binding from the load-time interval colouring ---------
__device__ bool ClaimScratchFromReserved(
    ScoreBoard* sb, DataBlock* source, DataBlock* sink,
    uint32_t n_scratch, float** scratch_mats, DataBlock** scratch_blocks);

//
// The colours are load-time constants; what rotates per node is which physical
// slab plays which colour, because a node's source IS the previous node's sink.
// Resolving that is a deterministic walk, not the role scan / CAS search the
// legacy ClaimReservedSink + ClaimScratchFromReserved pair performed.

struct GraphNodeSlots {
    bool     valid;
    uint32_t n_slabs;
    uint32_t n_stages;
    uint16_t in_slot[MAX_PIPELINE_STAGES];
    uint16_t out_slot[MAX_PIPELINE_STAGES];
    uint16_t res_slot[MAX_PIPELINE_STAGES];
};

// Per-stage colours for one node, taken from the published templates. Every
// list of a stage shares the stage's colours (a row group never changes which
// buffer a stage reads or writes), so the first list of each stage carries them.
__device__ bool ReadGraphNodeSlots(uint32_t pc, GraphNodeSlots& out)
{
    out.valid = false;
    out.n_slabs = 0u;
    out.n_stages = 0u;
    const tapid::graph::GraphProgram* g = d_config.graph;
    if (g == nullptr || g->nodes == nullptr || g->lists == nullptr ||
        pc >= g->n_nodes) {
        return false;
    }
    const tapid::graph::GraphNodeTemplate& node = g->nodes[pc];
    if (node.list_count == 0u ||
        (uint64_t)node.list_off + node.list_count > (uint64_t)g->n_lists) {
        return false;
    }
    for (uint32_t i = 0u; i < MAX_PIPELINE_STAGES; i++) {
        out.in_slot[i] = tapid::graph::kInvalidSlabSlot;
        out.out_slot[i] = tapid::graph::kInvalidSlabSlot;
        out.res_slot[i] = tapid::graph::kInvalidSlabSlot;
    }
    for (uint32_t i = 0u; i < node.list_count; i++) {
        const tapid::graph::ListTemplate& T = g->lists[node.list_off + i];
        if (T.stage_idx >= MAX_PIPELINE_STAGES) return false;
        if (T.stage_idx + 1u > out.n_stages) out.n_stages = T.stage_idx + 1u;
        if (out.in_slot[T.stage_idx] != tapid::graph::kInvalidSlabSlot) continue;
        out.in_slot[T.stage_idx] = T.input_slot;
        out.out_slot[T.stage_idx] = T.output_slot;
        out.res_slot[T.stage_idx] = T.residual_slot;
    }
    out.n_slabs = node.n_slabs;
    if (out.n_slabs == 0u || out.n_slabs > (uint32_t)M_MAX) return false;
    out.valid = true;
    return true;
}

// Fill colour -> block. `source` is pinned to stage 0's input colour; `sink`,
// when already known (an entry node claims it from the pool before binding), is
// pinned to the last stage's output colour. Every other colour takes the next
// ReservedSet slab in ledger order, so the assignment is a function of the
// ledger contents alone — no roles are consulted and none are flipped.
__device__ bool BuildGraphSlabTable(
    ScoreBoard* sb, const GraphNodeSlots& slots, DataBlock* source,
    DataBlock* sink, DataBlock** table)
{
    if (sb == nullptr || source == nullptr || !slots.valid) return false;
    for (uint32_t c = 0u; c < (uint32_t)M_MAX; c++) table[c] = nullptr;

    const uint16_t c_src = slots.in_slot[0];
    const uint16_t c_sink = slots.out_slot[slots.n_stages - 1u];
    if (c_src >= slots.n_slabs || c_sink >= slots.n_slabs) return false;
    table[c_src] = source;
    if (sink != nullptr) table[c_sink] = sink;

    // Candidate slabs mirror what the legacy claim would consider: never the
    // node's own source or sink, and never a slab the ledger still owns for
    // something else. A fan-out predecessor leaves SEVERAL slabs marked Source
    // on this board, and taking one of those would both corrupt live rows and
    // strand the slab — pointer equality with `source` alone is not enough.
    ReservedSet& rs = sb->reserved_set;
    uint32_t next = 0u;
    for (uint32_t c = 0u; c < slots.n_slabs; c++) {
        if (table[c] != nullptr) continue;
        for (; next < rs.n; next++) {
            DataBlock* blk = BlockFromRef(rs.slab[next]);
            if (blk == nullptr || blk == source || blk == sink) continue;
            const ReservedRole role = (ReservedRole)rs.role[next];
            if (role == ReservedRole::Source || role == ReservedRole::Sink ||
                rs.active[next] != 0u) {
                continue;
            }
            bool taken = false;
            for (uint32_t k = 0u; k < c; k++) taken = taken || (table[k] == blk);
            if (taken) continue;
            table[c] = blk;
            next++;
            break;
        }
        if (table[c] == nullptr) return false;
    }
    return true;
}

// Ledger half of the static binding. The colouring already decided WHICH slabs
// this node uses; this only records that decision in the ReservedSet so the
// existing release paths (ReleaseScratchToSpare / DropSurplusReserved) keep
// working unchanged. It performs no search: the legacy ClaimScratchFromReserved
// picked slabs, this one only labels the ones already picked.
__device__ void MarkGraphScratchRoles(
    ScoreBoard* sb, const GraphNodeSlots& slots, DataBlock* const* table,
    DataBlock* source, DataBlock* sink)
{
    for (uint32_t c = 0u; c < slots.n_slabs; c++) {
        DataBlock* blk = table[c];
        if (blk == nullptr || blk == source || blk == sink) continue;
        MarkReservedRole(sb, blk, ReservedRole::Scratch, 1u);
    }
}

// The one issue-time entry point for this node's work slabs. With a published
// graph it is a pure lookup: the colouring names every buffer and this only
// resolves colour -> slab and records the ledger roles. Without one it falls
// back to the legacy ping-pong claim, which is what keeps a program whose
// shapes are not load-time knowable runnable until S5.
__device__ bool BindNodeWorkSlabs(
    ScoreBoard* sb, uint32_t pc, DataBlock* source, DataBlock* sink,
    bool colour_ok, uint32_t legacy_n_scratch, float** legacy_scratch_mats,
    GraphNodeSlots& slots, DataBlock** table, bool* bound)
{
    *bound = false;
    for (uint32_t c = 0u; c < (uint32_t)M_MAX; c++) table[c] = nullptr;
    const bool have_slots = ReadGraphNodeSlots(pc, slots);

    if (have_slots && colour_ok) {
        if (!BuildGraphSlabTable(sb, slots, source, sink, table)) return false;
        MarkGraphScratchRoles(sb, slots, table, source, sink);
        *bound = true;
        return true;
    }

    // The colouring does not own this node's slabs (a gather source set or a
    // fan-out sink set comes out of the same ledger, design §10). The legacy
    // claim still picks them — but the RESULT is published into the same colour
    // table, so the operand path stays uniform and the list headers stay
    // correct for a node the graph schedules but does not bind.
    DataBlock* scratch_blk[M_MAX] = {nullptr, nullptr, nullptr, nullptr};
    if (!ClaimScratchFromReserved(sb, source, sink, legacy_n_scratch,
                                  legacy_scratch_mats, scratch_blk)) {
        return false;
    }
    if (!have_slots) { slots.valid = false; return true; }

    // Only the pure chain shape maps: source, one buffer per interior stage,
    // sink. Anything else keeps null headers and stays off the graph operand
    // path until the colouring covers it.
    if (slots.n_slabs != slots.n_stages + 1u || legacy_n_scratch == 0u) {
        return true;
    }
    table[slots.in_slot[0]] = source;
    table[slots.out_slot[slots.n_stages - 1u]] = sink;
    for (uint32_t stage = 0u; stage + 1u < slots.n_stages; stage++) {
        const uint16_t c = slots.out_slot[stage];
        if (c >= slots.n_slabs || table[c] != nullptr) continue;
        table[c] = scratch_blk[stage % legacy_n_scratch];
        if (table[c] == nullptr) return true;   // leave the rest unbound
    }
    for (uint32_t c = 0u; c < slots.n_slabs; c++) {
        if (table[c] == nullptr) return true;   // partial — not usable
    }
    *bound = true;
    return true;
}

// Mid-node sink: the slab the colouring assigns to the last stage's output.
// Replaces ClaimReservedSink's scan-for-any-claimable-slab. The CAS remains —
// it is the status flip B_INUSE -> B_FILLING, not a selection.
__device__ bool GraphReservedSink(
    ScoreBoard* sb, uint32_t pc, DataBlock* source, DataBlock** sink_out)
{
    *sink_out = nullptr;
    GraphNodeSlots slots{};
    if (!ReadGraphNodeSlots(pc, slots)) return false;
    DataBlock* table[M_MAX];
    if (!BuildGraphSlabTable(sb, slots, source, nullptr, table)) return false;
    DataBlock* sink = table[slots.out_slot[slots.n_stages - 1u]];
    if (sink == nullptr || sink == source) return false;

    BufferStatus expected = B_INUSE;
    if (!sink->status.compare_exchange_strong(
            expected, B_FILLING,
            cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
        return false;
    }
    MarkReservedRole(sb, sink, ReservedRole::Sink, 1u);
    *sink_out = sink;
    return true;
}

__device__ bool ClaimReservedSink(ScoreBoard* sb, DataBlock* source, DataBlock** sink_out)
{
    *sink_out = nullptr;
    if (sb == nullptr) return false;
    ReservedSet& rs = sb->reserved_set;
    for (uint32_t i = 0; i < rs.n; i++) {
        DataBlock* blk = BlockFromRef(rs.slab[i]);
        if (blk == nullptr || blk == source) continue;
        if ((ReservedRole)rs.role[i] == ReservedRole::Source) continue;

        BufferStatus expected = B_INUSE;
        if (blk->status.compare_exchange_strong(
                expected, B_FILLING,
                cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
            rs.role[i] = (uint8_t)ReservedRole::Sink;
            rs.active[i] = 1u;
            *sink_out = blk;
            return true;
        }
    }
    return false;
}

__device__ bool ClaimFanoutSinkFromReserved(
    ScoreBoard* sb, DataBlock* source, DataBlock* primary_sink, DataBlock** sink_out)
{
    *sink_out = nullptr;
    if (sb == nullptr) return false;
    ReservedSet& rs = sb->reserved_set;
    for (uint32_t i = 0; i < rs.n; i++) {
        DataBlock* blk = BlockFromRef(rs.slab[i]);
        if (blk == nullptr || blk == source || blk == primary_sink) continue;
        if ((ReservedRole)rs.role[i] != ReservedRole::Spare || rs.active[i] != 0u) continue;

        BufferStatus expected = B_INUSE;
        if (blk->status.compare_exchange_strong(
                expected, B_FILLING,
                cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
            rs.role[i] = (uint8_t)ReservedRole::Sink;
            rs.active[i] = 1u;
            *sink_out = blk;
            return true;
        }
    }
    return false;
}

__device__ void StampOutputPc(DataBlock* sink, uint32_t pc_out);

__device__ bool ClaimFanoutOutputs(
    ScoreBoard* sb, DataBlock* source, DataBlock* primary_sink,
    uint32_t pc_out, uint32_t n_outputs, DataBlock** outputs, BlockRef* refs)
{
    // Issue #63: fan-out cardinality is bounded by the launched topology.
    if (n_outputs == 0u || n_outputs > d_config.active_device_count) return false;
    outputs[0] = primary_sink;
    refs[0] = MakeBlockRef(primary_sink);
    for (uint32_t i = 1u; i < (uint32_t)MAX_DEVICES; i++) {
        outputs[i] = nullptr;
        refs[i] = BlockRef{};
    }
    for (uint32_t i = 1u; i < n_outputs; i++) {
        DataBlock* dst = nullptr;
        if (!ClaimFanoutSinkFromReserved(sb, source, primary_sink, &dst)) return false;
        InitOutBuffer(source, dst);
        StampOutputPc(dst, pc_out);
        outputs[i] = dst;
        refs[i] = MakeBlockRef(dst);
    }
    return true;
}

// Step 4.5 (#30/#31): masked BulkByDevice fan-out — DEVICE-INDEXED destination table.
// EVERY masked device (self included) gets a pre-claimed reception-ring slot on that
// device: destinations are uniformly ring capacity, the emitting batch fully LEAVES its
// sender ledger, and each landed branch re-admits via land-!=-run — so a later gather
// (combine) never joins blocks from two different bound ledgers. Unmasked devices get an
// EXPLICIT null ref (T3.3: never expected==finished==0 cleanup). All-or-nothing: commits
// only after every destination ring has credit.
__device__ bool ClaimMaskedFanoutOutputs(
    ScoreBoard* sb, DataBlock* source, DataBlock* primary_sink,
    uint32_t pc_out, uint32_t mask, DataBlock** outputs, BlockRef* refs)
{
    for (uint32_t d = 0; d < (uint32_t)MAX_DEVICES; d++) {
        outputs[d] = nullptr;
        refs[d] = BlockRef{};
    }
    // Issue #63: reject mask bits outside the active prefix — an inactive
    // destination is a routing error, not an empty branch.
    const uint32_t active = d_config.active_device_count;
    if (active < 32u && (mask >> active) != 0u) {
        printf("[gpu%u] masked fanout: mask 0x%x targets inactive device (active=%u)\n",
               d_config.self_device_id, mask, active);
        return false;
    }
    // Pass 1 — no side effects: every masked destination must have ring credit.
    for (uint32_t d = 0; d < active; d++) {
        if (!((mask >> d) & 1u)) continue;
        if (!PeerRingHasCredit(d)) {
#ifdef TAPID_TEST_PIPELINE_TRACE
            static __device__ uint32_t s_credit_warn = 0u;
            if ((s_credit_warn++ % 200000u) == 0u) {
                auto* rel = d_config.peer_recv_released[d];
                const uint32_t i = g_recv_claimed[d];
                const uint32_t cell = d_config.self_device_id * (uint32_t)N_RECV_RING_DEPTH +
                                      i % (uint32_t)N_RECV_RING_DEPTH;
                printf("[gpu%u] masked fanout: no ring credit dst=%u claimed=%u "
                       "slot_released=%u want=%u\n",
                       d_config.self_device_id, d, i,
                       rel ? rel[cell].load(cuda::memory_order_acquire) : 0xFFFFFFFFu,
                       i / (uint32_t)N_RECV_RING_DEPTH);
            }
#endif
            return false;
        }
    }
    // Pass 2 — commit.
    for (uint32_t d = 0; d < active; d++) {
        if (!((mask >> d) & 1u)) continue;
        DataBlock* peer = ClaimPeerRecvSlot(d, &refs[d]);
        if (peer == nullptr) {
            printf("[gpu%u] masked fanout: null peer recv slot dst=%u\n",
                   d_config.self_device_id, d);
            return false;
        }
        InitRemoteOutBuffer(source, peer, pc_out);
        outputs[d] = peer;   // descriptor pointer (P2P for peers) — SBW flips it last
    }
    (void)sb;
    (void)primary_sink;
    return true;
}

__device__ void ReleaseClaimedGatherInputs(DataBlock** inputs, uint32_t n_inputs)
{
    for (uint32_t i = 1u; i < n_inputs && i < (uint32_t)MAX_JOB_INPUTS; i++) {
        if (inputs[i] != nullptr) {
            inputs[i]->status.store(B_READY, cuda::memory_order_release);
            inputs[i] = nullptr;
        }
    }
}

__device__ bool ClaimGatherInputs(DataBlock* first, uint32_t expected, DataBlock** inputs)
{
    if (first == nullptr || expected == 0u || expected > (uint32_t)MAX_JOB_INPUTS) return false;
    inputs[0] = first;
    for (uint32_t i = 1u; i < (uint32_t)MAX_JOB_INPUTS; i++) inputs[i] = nullptr;

    uint32_t got = 1u;
    for (size_t i = 0; i < d_config.work_pool_size && got < expected; i++) {
        DataBlock* blk = d_config.work_pool[i];
        if (blk == nullptr || blk == first) continue;
        if (!SameGatherKey(first, blk)) continue;
        BufferStatus st = blk->status.load(cuda::memory_order_acquire);
        if (st != B_READY) continue;
        if (TryClaimReadyBlock(blk)) {
            inputs[got++] = blk;
        }
    }
    if (got == expected) return true;
    ReleaseClaimedGatherInputs(inputs, got);
    return false;
}

// Step 3 §6 — SOP ping-pong scratch comes from the batch's bound ReservedSet
// (idle Spare slabs, already held B_INUSE by the ledger), NEVER from the global
// work_pool ring (the old ibuf indexing) and never via a fresh mid-pipeline
// global claim (D2.17/D2.28). Marks each used slab ReservedRole::Scratch;
// ScoreBoardWatcher returns them to Spare on batch completion. All-or-nothing:
// on shortfall every tentative Scratch mark is rolled back and the caller
// releases-and-retries through the existing failure path.
__device__ bool ClaimScratchFromReserved(
    ScoreBoard* sb, DataBlock* source, DataBlock* sink,
    uint32_t n_scratch, float** scratch_mats, DataBlock** scratch_blocks)
{
    if (n_scratch == 0u) return true;
    if (sb == nullptr) return false;

    ReservedSet& rs = sb->reserved_set;
    uint32_t found = 0u;
    for (uint32_t i = 0; i < rs.n && found < n_scratch; i++) {
        if ((ReservedRole)rs.role[i] != ReservedRole::Spare || rs.active[i] != 0u) continue;
        DataBlock* blk = BlockFromRef(rs.slab[i]);
        if (blk == nullptr || blk == source || blk == sink) continue;
        rs.role[i]   = (uint8_t)ReservedRole::Scratch;
        rs.active[i] = 1u;
        if (scratch_blocks != nullptr) scratch_blocks[found] = blk;
        scratch_mats[found++] = static_cast<float*>(blk->matrix);
    }
    if (found < n_scratch) {
        for (uint32_t i = 0; i < rs.n; i++) {
            if ((ReservedRole)rs.role[i] == ReservedRole::Scratch) {
                rs.role[i]   = (uint8_t)ReservedRole::Spare;
                rs.active[i] = 0u;
            }
        }
        return false;
    }
    return true;
}

// SBW completion half of the scratch lifetime: batch done → every Scratch slab
// returns to an idle Spare so the next node (or DropSurplusReserved) can use it.
__device__ void ReleaseScratchToSpare(ScoreBoard* sb)
{
    if (sb == nullptr) return;
    ReservedSet& rs = sb->reserved_set;
    for (uint32_t i = 0; i < rs.n; i++) {
        if ((ReservedRole)rs.role[i] == ReservedRole::Scratch) {
            rs.role[i]   = (uint8_t)ReservedRole::Spare;
            rs.active[i] = 0u;
        }
    }
}

__device__ bool ClaimPipelineSink(
    const PipelineFrontier& frontier,
    uint32_t pc_out,
    DataBlock** sink_out,
    bool allow_graph)
{
    (void)pc_out;
    *sink_out = nullptr;

    if (!frontier.program_path) {
        *sink_out = FetchBuffer(
            d_config.term_out, d_config.term_out_size, B_CLEANED, B_FILLING, nullptr);
        return *sink_out != nullptr;
    }

    const bool terminal_meta = (frontier.step.flags & STEP_FLAG_TERMINAL_META) != 0u;
    if (!terminal_meta && frontier.block != nullptr && frontier.block->bound_sb != nullptr) {
        // S2: when this pc has a published graph, the sink is the slab its
        // interval colouring assigns to the last stage's output — not whatever
        // the ledger scan happens to find first. ClaimReservedSink remains the
        // path for a program that has no graph (see set_program).
        GraphNodeSlots slots{};
        if (allow_graph && ReadGraphNodeSlots(frontier.block->pc, slots)) {
            return GraphReservedSink(frontier.block->bound_sb, frontier.block->pc,
                                     frontier.block, sink_out);
        }
        return ClaimReservedSink(frontier.block->bound_sb, frontier.block, sink_out);
    }

    DataBlock** pool = terminal_meta ? d_config.term_out : d_config.work_pool;
    size_t pool_size = terminal_meta ? d_config.term_out_size : d_config.work_pool_size;
    return TryClaimCleanBlock(pool, pool_size, B_FILLING, sink_out);
}

// Step 2 — stamp the resolved output pc onto a sink (+ cache node_kind/layer_idx of pc_out) BEFORE
// the sink flips B_READY. The default policy is DefaultNext (pc_out = next_pc); RecirculateCurrent
// (pc_out = src.pc) is the reserved Step-3 hook. block_class/layer_idx become caches of program[pc_out].
__device__ void StampOutputPc(DataBlock* sink, uint32_t pc_out)
{
    sink->pc = pc_out;
    Step s;
    if (ReadProgramStep(pc_out, s)) {
        sink->block_class = s.node_kind;
        sink->layer_idx   = s.layer_idx;
    }
    __threadfence();
}

__device__ bool BindEntryReservedSet(
    ScoreBoard* sb,
    DataBlock* source,
    DataBlock* sink,
    uint32_t reserve_peak)
{
    if (sb == nullptr || source == nullptr || sink == nullptr) return false;
    if (reserve_peak > M_MAX) return false;

    ReservedSet& rs = sb->reserved_set;
    ResetReservedSet(rs);
    rs.reserve_peak = reserve_peak;

    // Step 4.5 (#31/#34): a landed reception slot behaves like a terminal source, and a
    // retained combine-window sink is window-owned — neither is local ledger capacity;
    // their release paths are RecvReleaseSlab / CloseCombineWindow, never the ledger walk.
    if (source->pool_id == POOL_WORK && source->recv_src_device == 0xFFFFFFFFu &&
        source->retained_sink == 0u &&
        !AddReservedBlock(rs, source, ReservedRole::Source, 1u)) {
        return false;
    }
    if (sink->pool_id == POOL_WORK && sink->retained_sink == 0u &&
        !AddReservedBlock(rs, sink, ReservedRole::Sink, 1u)) {
        return false;
    }

    while (rs.n < reserve_peak) {
        DataBlock* spare = nullptr;
        if (!TryClaimCleanBlock(d_config.work_pool, d_config.work_pool_size, B_INUSE, &spare)) {
            return false;
        }
        if (!AddReservedBlock(rs, spare, ReservedRole::Spare, 0u)) {
            SubstrateReleaseToCleaned(spare);
            return false;
        }
    }

    // #34: retained window sinks stay unbound — bound_sb == nullptr is the land!=run /
    // window-ownership discriminant, and the window outlives any one batch's scoreboard.
    if (source->retained_sink == 0u) source->bound_sb = sb;
    if (sink->pool_id == POOL_WORK && sink->retained_sink == 0u) sink->bound_sb = sb;
    for (uint32_t i = 0; i < rs.n; i++) {
        DataBlock* blk = BlockFromRef(rs.slab[i]);
        if (blk != nullptr) blk->bound_sb = sb;
    }
    return true;
}

__device__ bool BindMidReservedSet(ScoreBoard* sb, DataBlock* source, DataBlock* sink)
{
    if (sb == nullptr || source == nullptr || sink == nullptr) return false;
    source->bound_sb = sb;
    if (sink->pool_id == POOL_WORK) sink->bound_sb = sb;
    MarkReservedRole(sb, source, ReservedRole::Source, 1u);
    if (sink->pool_id == POOL_WORK) {
        MarkReservedRole(sb, sink, ReservedRole::Sink, 1u);
    }
    return sb->reserved_set.n > 0u;
}

// ---- B_DROPPED suffix-drop handshake (DESIGN §5.6.6 / D2.21) ----
// Mark half (JobIssuer): when the frontier advances to a pc whose remaining suffix-max is
// below the held peak, the surplus idle Spare slabs are marked B_DROPPED and the held peak
// shrinks by exactly what was marked. Finalize half (SBW, producer completion): each
// B_DROPPED slab is released to B_CLEANED, removed from the ledger, and its budget returned.
__device__ void DropSurplusReserved(ScoreBoard* sb, uint32_t current_peak)
{
    if (sb == nullptr || current_peak == 0u) return;
    ReservedSet& rs = sb->reserved_set;
    if (rs.reserve_peak <= current_peak) return;

    uint32_t surplus = rs.reserve_peak - current_peak;
    uint32_t marked = 0u;
    for (uint32_t i = 0; i < rs.n && marked < surplus; i++) {
        if ((ReservedRole)rs.role[i] != ReservedRole::Spare || rs.active[i] != 0u) continue;
        DataBlock* blk = BlockFromRef(rs.slab[i]);
        if (blk == nullptr) continue;
        BufferStatus expected = B_INUSE;
        if (blk->status.compare_exchange_strong(
                expected, B_DROPPED,
                cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
            marked++;
        }
    }
    // Shrink only by what was actually marked: the finalize returns exactly `marked` budget,
    // and any unmarked surplus (no idle Spare available) stays held until terminal release.
    rs.reserve_peak -= marked;
    if (marked > 0u) {
        TAPID_TRACE(TraceEvent::ReservedSetDrop, 0xFFu, 0xFFu, rs.n,
                    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, INVALID_PC,
                    0u, rs.reserve_peak, 0xFFFFFFFFu, 0xFFFFFFFFu);
    }
}

__device__ void FinalizeDroppedReserved(ScoreBoard* sb)
{
    if (sb == nullptr) return;
    ReservedSet& rs = sb->reserved_set;
    for (uint32_t i = 0; i < rs.n; ) {
        DataBlock* blk = BlockFromRef(rs.slab[i]);
        if (blk != nullptr &&
            blk->status.load(cuda::memory_order_acquire) == B_DROPPED) {
            SubstrateReleaseToCleaned(blk);
            uint32_t before = ReturnWorkBudget(1u);
            // Compact the ledger so the release walk stays dense.
            uint32_t last = (uint32_t)rs.n - 1u;
            rs.slab[i]   = rs.slab[last];
            rs.role[i]   = rs.role[last];
            rs.active[i] = rs.active[last];
            rs.slab[last]   = BlockRef{};
            rs.role[last]   = (uint8_t)ReservedRole::Empty;
            rs.active[last] = 0u;
            rs.n = (uint8_t)last;
            TAPID_TRACE(TraceEvent::BudgetShrink, 0xFFu, 0xFFu, rs.n,
                        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, INVALID_PC,
                        0u, 1u, before, before + 1u);
        } else {
            i++;
        }
    }
}

__device__ void ReleaseReservedSetToCleaned(ScoreBoard* sb, bool return_budget)
{
    if (sb == nullptr) return;
    ReservedSet& rs = sb->reserved_set;
    uint32_t released_budget = rs.reserve_peak;
#ifdef TAPID_TEST_PIPELINE_TRACE
    uint8_t  n_before = rs.n;
#endif
    for (uint32_t i = 0; i < rs.n; i++) {
        DataBlock* blk = BlockFromRef(rs.slab[i]);
        if (blk != nullptr) {
            // A marked-but-not-yet-finalized drop still holds its shrunk budget unit;
            // releasing it here must return that unit too or the counter leaks down.
            if (blk->status.load(cuda::memory_order_acquire) == B_DROPPED) {
                released_budget += 1u;
            }
            SubstrateReleaseToCleaned(blk);
        }
    }
    ResetReservedSet(rs);
    if (return_budget && released_budget > 0u) {
        uint32_t before = ReturnWorkBudget(released_budget);
#ifdef TAPID_TEST_PIPELINE_TRACE
        TAPID_TRACE(TraceEvent::BudgetRelease, 0xFFu, 0xFFu, n_before,
                    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, INVALID_PC,
                    0u, released_budget, before, before + released_budget);
#endif
    }
}

__device__ void ReleaseIssueClaims(
    const PipelineFrontier& frontier,
    DataBlock* sink,
    ScoreBoard* sb)
{
    // Issue #44: a MID-PIPELINE transient failure (bound batch, parked scoreboard) must
    // NOT tear down the bound ledger — that releases the frontier source to B_CLEANED
    // (pc=INVALID, epoch bumped) and then re-publishes it B_READY: an unclaimable orphan
    // that deadlocks the batch. Revert ONLY this issue's claims and let the retry re-run.
    if (frontier.program_path && !frontier.entry_source &&
        frontier.block != nullptr && frontier.block->bound_sb != nullptr) {
        ScoreBoard* bsb = frontier.block->bound_sb;
        if (sink != nullptr) {
            if (sink->retained_sink != 0u) {
                // #34: a retained window sink survives a failed issue untouched —
                // back to accepting; the window bookkeeping was not yet mutated.
                sink->status.store(B_FILLING, cuda::memory_order_release);
            } else if (ReservedSetContains(bsb, sink)) {
                sink->status.store(B_INUSE, cuda::memory_order_release);
                MarkReservedRole(bsb, sink, ReservedRole::Spare, 0u);
            } else {
                SubstrateReleaseToCleaned(sink);   // e.g. terminal-pool sink
            }
        }
        TAPID_TRACE(TraceEvent::IssueFail, 1u, 0xFFu, 0u,
                    frontier.block->dblock_id, sink ? sink->dblock_id : 0xFFFFFFFFu,
                    frontier.block->pc, INVALID_PC,
                    (uint32_t)frontier.block->request_id, 0u,
                    0xFFFFFFFFu, 0xFFFFFFFFu);
        frontier.block->status.store(B_READY, cuda::memory_order_release);
        return;
    }

    TAPID_TRACE(TraceEvent::IssueFail, 0u, 0xFFu, 0u,
                frontier.block ? frontier.block->dblock_id : 0xFFFFFFFFu,
                sink ? sink->dblock_id : 0xFFFFFFFFu,
                frontier.block ? frontier.block->pc : INVALID_PC, INVALID_PC,
                frontier.block ? (uint32_t)frontier.block->request_id : 0u, 0u,
                0xFFFFFFFFu, 0xFFFFFFFFu);
    bool sink_in_reserved_set = ReservedSetContains(sb, sink);
    if (sb != nullptr) {
        ReleaseReservedSetToCleaned(sb, !frontier.budget_admitted);
        ScoreBoardResetter(sb);
    }
    if (sink != nullptr && !sink_in_reserved_set) {
        if (sink->retained_sink != 0u) {
            sink->status.store(B_FILLING, cuda::memory_order_release);   // #34: window survives
        } else {
            SubstrateReleaseToCleaned(sink);
        }
    }
    if (frontier.block != nullptr) {
        // #34: a retained window sink used as an EMIT source goes back to ACCEPTING —
        // B_READY would let the frontier scan mistake the window for an arrival.
        frontier.block->status.store(
            frontier.block->retained_sink != 0u ? B_FILLING : B_READY,
            cuda::memory_order_release);
    }
    if (frontier.budget_admitted) {
        ReturnWorkBudget(frontier.reserve_peak);
    }
}

// Issue #122: clearing a ScoreBoard costs
//   MAX_PIPELINE_STAGES x (MAX_COMPLETION_ROW_GROUPS + MAX_COMPLETION_COL_GROUPS
//                          + MAX_JOBS_PER_STAGE/32) = 16 x 384 = 6144 atomic stores.
// Run by thread 0 alone that was >90% of the JobIssuer PreIssue phase (28% of a
// full-attention SOP's capture window, 83% of a single-tile final_norm). Every
// store is independent, so the whole issuer CTA clears the board.
//
// COLLECTIVE: every thread of the JobIssuer CTA must reach this call — it
// contains a __syncthreads().
__device__ void InitScoreboard(
    ScoreBoard* sb, int32_t epoch_id, DataBlock* input, DataBlock* output,
    const StageDirective* stages, uint32_t n_stages,
    const uint32_t* stage_n_tiles, const uint32_t* stage_tile_rows,
    const uint32_t* stage_tile_cols, uint32_t n_jobs_total, ThreadLayout t)
{
    // All three bitmap extents are powers of two, so the flat index splits into
    // shift/mask rather than an integer division per store.
    constexpr uint32_t kTileWords = ((uint32_t)MAX_JOBS_PER_STAGE + 31u) / 32u;
    constexpr uint32_t kRowSlots  = (uint32_t)MAX_PIPELINE_STAGES *
                                    (uint32_t)MAX_COMPLETION_ROW_GROUPS;
    constexpr uint32_t kColSlots  = (uint32_t)MAX_PIPELINE_STAGES *
                                    (uint32_t)MAX_COMPLETION_COL_GROUPS;
    constexpr uint32_t kDoneSlots = (uint32_t)MAX_PIPELINE_STAGES * kTileWords;

    if (t.linear_id == 0) {
        sb->epoch_id = epoch_id;
        sb->input = input;
        sb->output = output;
        for (uint32_t i = 0; i < MAX_JOB_INPUTS; i++) sb->input_blocks[i] = nullptr;
        sb->input_blocks[0] = input;
        sb->n_input_blocks = 1u;
        for (uint32_t i = 0; i < MAX_DEVICES; i++) {
            sb->recv_blocks[i] = nullptr;
            sb->recv_refs[i] = BlockRef{};
        }
        sb->n_recv = 0u;
        sb->current_stage = 0u;
        sb->n_stages = n_stages;
        sb->waiting_list.capacity = JOBQUEUE_CAPACITY;
        sb->waiting_list.head.store(0u, cuda::memory_order_release);
        sb->waiting_list.tail.store(0u, cuda::memory_order_release);
        sb->waiting_list.count.store(0u, cuda::memory_order_release);
        sb->waiting_list.direct_probe_fallbacks.store(
            0u, cuda::memory_order_release);
        sb->n_jobs_expected.store(n_jobs_total, cuda::memory_order_release);
        sb->n_jobs_published.store(0u, cuda::memory_order_release);
        sb->n_jobs_finished.store(0u, cuda::memory_order_release);
        sb->worker_base_ind = 0u;
    }

    // Per-stage scalars: 16 slots, one thread each.
    for (uint32_t stage = t.linear_id; stage < MAX_PIPELINE_STAGES; stage += t.stride) {
        sb->stage_snapshot[stage]  = (stage < n_stages) ? stages[stage] : StageDirective{};
        sb->stage_tile_rows[stage] = (stage < n_stages) ? stage_tile_rows[stage] : 0u;
        sb->stage_tile_cols[stage] = (stage < n_stages) ? stage_tile_cols[stage] : 0u;
        sb->stage_jobs_expected[stage].store((stage < n_stages) ? stage_n_tiles[stage] : 0u, cuda::memory_order_release);
        sb->stage_jobs_finished[stage].store(0u, cuda::memory_order_release);
    }

    for (uint32_t word = t.linear_id; word < WAITLIST_OCCUPANCY_WORDS;
         word += t.stride) {
        sb->waiting_list.occ[word].store(0u, cuda::memory_order_release);
    }

    // Completion bitmaps: consecutive threads take consecutive words of one
    // stage, so each class stays coalesced.
    for (uint32_t i = t.linear_id; i < kRowSlots; i += t.stride) {
        sb->stage_row_finished[i / MAX_COMPLETION_ROW_GROUPS]
                              [i % MAX_COMPLETION_ROW_GROUPS]
            .store(0u, cuda::memory_order_release);
    }
    for (uint32_t i = t.linear_id; i < kColSlots; i += t.stride) {
        sb->stage_col_finished[i / MAX_COMPLETION_COL_GROUPS]
                              [i % MAX_COMPLETION_COL_GROUPS]
            .store(0u, cuda::memory_order_release);
    }
    for (uint32_t i = t.linear_id; i < kDoneSlots; i += t.stride) {
        sb->stage_tile_done[i / kTileWords][i % kTileWords]
            .store(0u, cuda::memory_order_release);
    }

    // in_use is the claim: publish it only once every field above is written, so
    // the SBW can never scan a half-cleared board. (The serial version stamped it
    // first, which left a window where in_use==1 still carried the last epoch's
    // n_jobs_expected/finished.)
    __syncthreads();
    if (t.linear_id == 0) {
        sb->in_use.store(1, cuda::memory_order_release);
    }
    __threadfence();
}

__device__ void Termination(
    ScoreBoard* sb,
    DaemonStatusFlags status,
    DaemonReturnCode code
)
{
    if (sb != nullptr) {
        sb->in_use.store(0, cuda::memory_order_release);
    }
    d_config.stop_flag->store(1u, cuda::memory_order_release);
    d_config.ds->status.store(status, cuda::memory_order_release);
    d_config.ds->return_code.store(code, cuda::memory_order_release);
    __threadfence();
}

__device__ void JobIssuer()
{
    const ThreadLayout t = LinearThreadLayout();

    __shared__ DataBlock* this_buffer_in;
    __shared__ DataBlock* this_buffer_out;
    __shared__ ScoreBoard* this_sb;
    __shared__ int32_t epoch_id;
    __shared__ bool b_exit;
    __shared__ uint32_t n_pipeline_stages;
    __shared__ uint32_t n_jobs_total;
    __shared__ uint32_t stage_n_tiles[MAX_PIPELINE_STAGES];
    __shared__ uint32_t stage_tile_rows_by_stage[MAX_PIPELINE_STAGES];
    __shared__ uint32_t stage_tile_cols_by_stage[MAX_PIPELINE_STAGES];
    __shared__ uint32_t stage_rows_logical[MAX_PIPELINE_STAGES];
    __shared__ uint32_t stage_cols_logical[MAX_PIPELINE_STAGES];
    __shared__ uint32_t stage_inner_dim[MAX_PIPELINE_STAGES];
    __shared__ tapid::StageTilePlan stage_tile_plan[MAX_PIPELINE_STAGES];
    __shared__ tapid::TileStrategy stage_tile_strategy[MAX_PIPELINE_STAGES];
    __shared__ tapid::RectTopologyValidator stage_topology_validator;
    __shared__ uint32_t input_buf_cursor;
    __shared__ PipelineSnapshot pipeline_snapshot;
    __shared__ bool has_pipeline_snapshot;
    __shared__ PipelineFrontier frontier;
    __shared__ uint32_t pc_out;
    // Step 3: SOP-selected issue state for the parallel stamp loop.
    __shared__ float*     sop_scratch_mat[M_MAX];
    __shared__ uint32_t   sop_n_scratch;
    __shared__ DataBlock* gather_inputs[MAX_JOB_INPUTS];
    __shared__ uint32_t   gather_n_inputs;
    __shared__ DataBlock* fanout_outputs[MAX_DEVICES];
    __shared__ BlockRef   fanout_refs[MAX_DEVICES];      // Step 4.5 (#30/#31)
    __shared__ uint32_t   fanout_n_outputs;
    __shared__ uint32_t   fanout_mask;                 // 0 = Tier-1 local fan-out
    __shared__ FanoutRule sop_fanout;                  // captured SOP.fanout for the tile loop
    __shared__ WeightSource sop_weight_src;            // captured SOP.weight_src for operand binding
    // Step 4.5 #34: combine-window recipe state for this issue.
    // S1 shadow: the graph instance is initialized beside the legacy queue path
    // and only its job accounting is compared. Nothing reads it back yet.
    __shared__ uint32_t   graph_pc;                    // INVALID_PC = skip shadow
    __shared__ uint32_t   graph_rows;
    __shared__ uint32_t   graph_input_cols;
    // S2: colour -> slab for this node, from the load-time interval colouring.
    // `graph_bound` false means this program has no graph and the legacy
    // ping-pong scratch selection below is still in charge.
    __shared__ DataBlock* graph_slabs[M_MAX];
    __shared__ GraphNodeSlots graph_slots;
    __shared__ bool       graph_bound;
    // Two different questions, and they have different answers.
    //   graph_sched_ok — can the graph SCHEDULE this node? It can whenever its
    //     templates describe the firing, which is every program node except a
    //     retained combine window (#34), where one pc fires twice with two
    //     different stage subsets.
    //   graph_colour_ok — does the interval colouring OWN this node's slabs? It
    //     covers the stage chain (source, per-stage outputs, sink) but not a
    //     gather source set or a fan-out sink set, which come out of the same
    //     ledger (design §10).
    __shared__ bool       graph_sched_ok;
    __shared__ bool       graph_colour_ok;
    __shared__ tapid::graph::GraphBatchStats graph_stats;
    __shared__ bool           win_recipe;              // SOP declares EmitPerSequence
    __shared__ bool           win_emit_phase;          // this issue is a cohort EMIT
    __shared__ CombineWindow* win_ptr;
    __shared__ int            win_fire_seq;
#ifdef TAPID_TEST_CORE_PROFILE
    __shared__ uint64_t profile_source_wait_start_ns;
    __shared__ uint64_t profile_source_poll_misses;
    __shared__ uint64_t profile_plan_start_ns;
    __shared__ uint64_t profile_preissue_start_ns;
    __shared__ uint64_t profile_excluded_ns;
    __shared__ uint64_t profile_stage_start_ns;
    __shared__ CoreEnqueueProbe profile_warp_scratch[
        (N_THREADS_PER_WORKER + 31u) / 32u];
#endif

    if (t.linear_id == 0) {
        d_config.ds->status.store(D_INITIALIZED, cuda::memory_order_release);
        input_buf_cursor = 0;
#ifdef TAPID_TEST_CORE_PROFILE
        profile_source_wait_start_ns = 0u;
        profile_source_poll_misses = 0u;
#endif
    }

    __syncthreads();

    while (ShouldRun()) {

        if (t.linear_id == 0) {
            // ---- S3: device-local watchdog ----------------------------------
            // Role 0's source poll is idle for ~97% of a capture, so a 10 ms
            // health sweep riding this loop is free, and it does NOT cost a
            // daemon CTA. It also cannot be the thing that hangs: after the
            // refactor JobIssuer has no blocking enqueue left, so its loop is
            // bounded work plus a spin.
            const uint64_t health_now = TapidGlobalClockNs();
            if (d_config.health != nullptr &&
                d_config.health_tracker != nullptr &&
                health_now - g_health_last_sweep_ns >= kHealthSweepPeriodNs) {
                g_health_last_sweep_ns = health_now;
                tapid::graph::SampleHealth(
                    d_config.sb, (uint32_t)d_config.sb_size, health_now,
                    kHealthStallReportMs, d_config.health_tracker,
                    d_config.health);
#ifdef TAPID_TEST_PIPELINE_TRACE
                // While the ScoreBoardWatcher is still alive, its completion
                // classification and the watchdog's must never disagree — they
                // are the same predicate over the same consistent read, so a
                // non-zero count is a real bug, not a race.
                if (d_config.health->contradictions != 0u) {
                    printf("[gpu%u] watchdog/SBW classification disagreement "
                           "(%u): stalled=0x%08x complete=0x%08x list=%u\n",
                           d_config.self_device_id,
                           d_config.health->contradictions,
                           d_config.health->stalled_sb_mask,
                           d_config.health->complete_sb_mask,
                           d_config.health->stalled_list_id);
                    Termination(nullptr, D_ERROR, D_GRAPH_SHADOW_MISMATCH);
                }
                if (d_config.health->stalled_sb_mask != 0u ||
                    d_config.health->leaked_slab_mask != 0u) {
                    // Report only — a wedged run now leaves evidence naming the
                    // board and the list instead of going silent.
                    if (g_health_reported == 0u) {
                        g_health_reported = 1u;
                        printf("[gpu%u] watchdog: stalled_sb=0x%08x list=%u "
                               "worst=%ums leaked_sb=0x%08x\n",
                               d_config.self_device_id,
                               d_config.health->stalled_sb_mask,
                               d_config.health->stalled_list_id,
                               d_config.health->worst_stall_ms,
                               d_config.health->leaked_slab_mask);
                    }
                }
#endif
            }

            b_exit = false;
            this_buffer_out = nullptr;
            this_sb = nullptr;
            graph_pc = INVALID_PC;   // shadow off until the issue recipe sets it
            graph_rows = 0u;
            graph_input_cols = 0u;
            graph_bound = false;
            graph_sched_ok = false;
            graph_colour_ok = false;
            graph_slots.valid = false;
            for (uint32_t i = 0; i < (uint32_t)M_MAX; i++) graph_slabs[i] = nullptr;
            gather_n_inputs = 1u;
            for (uint32_t i = 0; i < MAX_JOB_INPUTS; i++) gather_inputs[i] = nullptr;
            fanout_n_outputs = 1u;
            fanout_mask = 0u;
            sop_fanout = FanoutRule::SingleSink;   // default; overwritten on the program path
            sop_weight_src = WeightSource::RoutedExpert;  // legacy path keeps expert binding
            for (uint32_t i = 0; i < MAX_DEVICES; i++) {
                fanout_outputs[i] = nullptr;
                fanout_refs[i] = BlockRef{};
            }
            d_config.ds->status.store(D_FETCHING_INPUT_DATA, cuda::memory_order_release);
#ifdef TAPID_TEST_CORE_PROFILE
            CoreProfile* core_profile = d_config.core_profile;
            if (CoreProfileCaptureActive(core_profile) &&
                profile_source_wait_start_ns == 0u) {
                profile_source_wait_start_ns = TapidGlobalClockNs();
                profile_source_poll_misses = 0u;
            }
#endif
            // ---- #34 window pre-scan: close drained windows, fire ready cohorts. ----
            // Emit has priority over new source claims so a full window can always drain.
            InitCombineWindowsOnce();
            win_recipe = false;
            win_emit_phase = false;
            win_ptr = nullptr;
            win_fire_seq = -1;
            bool got_source = false;
            frontier = PipelineFrontier{};
            for (uint32_t w = 0; w < MAX_COMBINE_WINDOWS && !got_source; w++) {
                CombineWindow* win = &g_windows[w];
                if (win->pc == INVALID_PC ||
                    win->in_flight.load(cuda::memory_order_acquire) != WIN_FREE) {
                    continue;
                }
                if (win->n_seqs > 0u && win->n_emitted == win->n_seqs) {
                    CloseCombineWindow(win);   // drained; a later arrival reopens fresh
                    continue;
                }
                const int s = FindReadyCohort(win);
                if (s < 0) continue;
                // Synthetic frontier: the window sink is the emit source. Only this
                // thread touches a WIN_FREE window, so a plain claim store suffices.
                win->sink->status.store(B_INUSE, cuda::memory_order_release);
                if (!PopulateProgramFrontier(frontier, win->sink)) {
                    // Program torn/swapped mid-fire: hand the sink back to the window
                    // (a stuck B_INUSE would spin the fire scan forever) and retry later.
                    win->sink->status.store(B_FILLING, cuda::memory_order_release);
                    frontier = PipelineFrontier{};
                    break;
                }
                win_ptr = win;
                win_fire_seq = s;
                win_emit_phase = true;
                got_source = true;
            }
            if (!got_source) {
                got_source = ClaimPipelineSource(frontier, &input_buf_cursor);
            }
            this_buffer_in = frontier.block;
#ifdef TAPID_TEST_CORE_PROFILE
            if (CoreProfileEnabled(core_profile)) {
                const uint64_t now = TapidGlobalClockNs();
                if (got_source && this_buffer_in != nullptr) {
                    if (core_profile->capture_start_ns == 0u) {
                        core_profile->capture_start_ns = now;
                        __threadfence();
                    } else if (CoreProfileCaptureActive(core_profile) &&
                               profile_source_wait_start_ns != 0u) {
                        CoreDurationAdd(
                            core_profile->issuer.phase[
                                (uint32_t)CoreIssuerPhase::SourcePoll],
                            now - profile_source_wait_start_ns);
                        core_profile->issuer.source_poll_misses +=
                            profile_source_poll_misses;
                    }
                    profile_source_wait_start_ns = 0u;
                    profile_source_poll_misses = 0u;
                    profile_plan_start_ns = now;
                    profile_preissue_start_ns = 0u;
                    profile_excluded_ns = 0u;
                } else if (CoreProfileCaptureActive(core_profile)) {
                    profile_source_poll_misses++;
                }
            }
#endif
            d_config.ds->status.store(D_FETCHING_OUTPUT_BUFFER, cuda::memory_order_release);
            pc_out = INVALID_PC;
            if (got_source && frontier.program_path) {
                pc_out = (frontier.step.flags & STEP_FLAG_TERMINAL)
                             ? this_buffer_in->pc
                             : frontier.step.next_pc;
            }
            if (!got_source || this_buffer_in == nullptr) {
                b_exit = true;
            } else {
                // ---- Step 3: resolve the issuing recipe BEFORE any budget/sink claim.
                // A program node_kind with no registered SOP is an implementation error,
                // never a Legacy fallback (DESIGN_step3 failure boundary): report, mark
                // the source B_ERROR (not retryable — registry/program mismatch), stop.
                const SOP* sop = nullptr;
                if (frontier.program_path) {
                    SopLookup lk = SopFor(frontier.step.node_kind);
                    if (!lk.available) {
                        printf("[gpu%u] SOP not available for node_kind %u (pc %u)\n",
                               d_config.self_device_id,
                               (uint32_t)frontier.step.node_kind, this_buffer_in->pc);
                        this_buffer_in->status.store(B_ERROR, cuda::memory_order_release);
                        Termination(nullptr, D_ERROR, D_SOP_NOT_AVAILABLE);
                        b_exit = true;
                    } else {
                        sop = lk.sop;
                        sop_fanout = sop->fanout;
                        sop_weight_src = sop->weight_src;
                        if (!SopTopologySupported(sop->fetch, sop->fanout) ||
                            sop->handler != JobHandlerMode::WORKER) {
                            // Reserved topology combination (such as
                            // GatherByKeyWindow+LocalScatter, or HOST executor): explicit
                            // deferred result, never silent success.
                            printf("[gpu%u] SOP for node_kind %u uses a reserved 5a capability "
                                   "(fetch/fanout/handler) — not runnable in this slice\n",
                                   d_config.self_device_id, (uint32_t)frontier.step.node_kind);
                            this_buffer_in->status.store(B_ERROR, cuda::memory_order_release);
                            Termination(nullptr, D_ERROR, D_SOP_UNSUPPORTED);
                            b_exit = true;
                        }
	                    }
	                }

                if (!b_exit && frontier.program_path && sop != nullptr &&
                    sop->fetch == FetchRule::GatherByKeyWindow) {
                    gather_n_inputs = SopGatherSourceCount(sop);
                    if (gather_n_inputs == 0u || gather_n_inputs > (uint32_t)MAX_JOB_INPUTS ||
                        !ClaimGatherInputs(this_buffer_in, gather_n_inputs, gather_inputs)) {
                        this_buffer_in->status.store(B_READY, cuda::memory_order_release);
                        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                        b_exit = true;
                    }
                } else {
                    gather_n_inputs = 1u;
                    gather_inputs[0] = this_buffer_in;
                }

                // ---- 5a substrate pull-forward (2026-07-07): PINNED held-source lease.
                // A SOP with n_pinned>0 claims work-pool slabs as B_INUSE and HOLDS them
                // across firings (the lease outlives this batch's scoreboard). OpenPinnedSource
                // is idempotent — the first issue claims, subsequent issues reuse the same
                // slabs (the "across firings" gate). nullptr = no slot/budget/slabs right now
                // → release the source and retry. The explicit close (ClosePinnedSource) is the
                // client's contract; the 5a slice has no built-in n_pinned>0 SOP, so this path
                // is dormant unless a test/residual client registers one. The pinned slabs are
                // charged n_pinned budget units here (one-time, first issue); the per-batch
                // admission below charges reserve_peak, which SopWorkDemand sizes to include
                // n_pinned — a real client landing the residual SOP must reconcile the two
                // (subtract n_pinned from frontier.reserve_peak to avoid double-charge). ----
                if (!b_exit && frontier.program_path && sop != nullptr &&
                    sop->n_pinned != 0u &&
                    OpenPinnedSource(this_buffer_in->pc, sop->n_pinned) == nullptr) {
                    ReleaseClaimedGatherInputs(gather_inputs, gather_n_inputs);
                    this_buffer_in->status.store(B_READY, cuda::memory_order_release);
                    __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                    b_exit = true;
                }

                // A retained combine window (#34) fires one node twice with two
                // different stage subsets, which the graph does not model either.
                if (!b_exit) {
                    graph_sched_ok = frontier.program_path && sop != nullptr;
                    graph_colour_ok = graph_sched_ok &&
                                      sop->fetch == FetchRule::Single &&
                                      sop->fanout == FanoutRule::SingleSink;
                }

                // ---- #34: combine-window recipe detection + consume binding. ----
                if (!b_exit && frontier.program_path && sop != nullptr &&
                    sop->has_combine != 0u &&
                    sop->combine_rule.emit == EmitRule::EmitPerSequence) {
                    win_recipe = true;
                    graph_sched_ok = false;
                    graph_colour_ok = false;
                    if (!win_emit_phase) {
                        CombineWindow* win = OpenCombineWindow(this_buffer_in->pc);
#ifdef TAPID_TEST_PIPELINE_TRACE
                        {
                            static __device__ uint32_t s_gate_warn = 0u;
                            if ((win == nullptr ||
                                 win->in_flight.load(cuda::memory_order_acquire) != WIN_FREE) &&
                                (s_gate_warn++ % 500000u) == 0u) {
                                printf("[gpu%u] win gate: pc=%u win=%p inflight=%u nseq=%u "
                                       "emitted=%u free=%u\n",
                                       d_config.self_device_id, this_buffer_in->pc,
                                       (void*)win,
                                       win ? win->in_flight.load(cuda::memory_order_acquire)
                                           : 0xFFFFFFFFu,
                                       win ? win->n_seqs : 0u,
                                       win ? win->n_emitted : 0u,
                                       d_config.work_pool_free
                                           ? d_config.work_pool_free->load(
                                                 cuda::memory_order_acquire)
                                           : 0xFFFFFFFFu);
                            }
                        }
#endif
                        if (win == nullptr ||
                            win->in_flight.load(cuda::memory_order_acquire) != WIN_FREE) {
                            // No window slot/budget, or a consume/emit is in flight —
                            // release the arrival and retry (serialized bookkeeping).
                            this_buffer_in->status.store(B_READY, cuda::memory_order_release);
                            __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                            b_exit = true;
                        } else {
                            win_ptr = win;
                        }
                    }
                    if (!b_exit) {
                        if (!win_emit_phase) {
                            // #34 consume-on-arrival mutates only the retained window sink.
                            // The sink's pinned capacity was charged by OpenCombineWindow();
                            // the reception source is ring capacity. Do not require the
                            // fixed-count combine suffix peak for each arrival.
                            frontier.reserve_peak = 0u;
                        } else {
                            // #34 emit turns one ready cohort into a normal carrier at pc_out.
                            // Budget from the successor's suffix peak: the retained window
                            // source is already pinned and excluded from the batch ledger.
                            uint32_t emit_peak = 0u;
                            if (!ReadProgramReservePeak(pc_out, emit_peak)) {
                                printf("[gpu%u] ReadyEmit pc_out %u has no reserve peak\n",
                                       d_config.self_device_id, pc_out);
                                this_buffer_in->status.store(B_FILLING,
                                                             cuda::memory_order_release);
                                b_exit = true;
                            } else {
                                frontier.reserve_peak = emit_peak;
                            }
                        }
                    }
                }

                if (!b_exit && frontier.program_path && frontier.entry_source) {
                    uint32_t free_before = 0xFFFFFFFFu;
                    frontier.budget_admitted =
                        (frontier.reserve_peak == 0u)
                            ? false
                            : TryReserveWorkBudget(frontier.reserve_peak, &free_before);
                    if (!frontier.budget_admitted) {
                        if (frontier.reserve_peak == 0u) {
                            // Zero-budget side-effect issue (retained-sink consume). It still
                            // binds a scoreboard, but does not touch the work-pool counter.
                        } else {
#ifdef TAPID_TEST_PIPELINE_TRACE
                            static __device__ uint32_t s_budget_warn = 0u;
                            if ((s_budget_warn++ % 500000u) == 0u) {
                                printf("[gpu%u] budget starve: pc=%u req=%llu want=%u free=%u\n",
                                       d_config.self_device_id, this_buffer_in->pc,
                                       (unsigned long long)this_buffer_in->request_id,
                                       frontier.reserve_peak,
                                       d_config.work_pool_free
                                           ? d_config.work_pool_free->load(
                                                 cuda::memory_order_acquire)
                                           : 0xFFFFFFFFu);
                            }
#endif
                            // #34: an EMIT source is the retained window sink — back to
                            // ACCEPTING (B_FILLING), never B_READY (not an arrival).
                            this_buffer_in->status.store(
                                this_buffer_in->retained_sink != 0u ? B_FILLING : B_READY,
                                cuda::memory_order_release);
                            __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                            b_exit = true;
                        }
                    } else {
                        TAPID_TRACE(TraceEvent::BudgetAdmit,
                                    (uint8_t)this_buffer_in->pool_id, 0xFFu, 0u,
                                    this_buffer_in->dblock_id, 0xFFFFFFFFu,
                                    this_buffer_in->pc, INVALID_PC,
                                    (uint32_t)this_buffer_in->request_id,
                                    frontier.reserve_peak,
                                    free_before,
                                    free_before == 0xFFFFFFFFu
                                        ? 0xFFFFFFFFu
                                        : free_before - frontier.reserve_peak);
                    }
                }

                if (!b_exit) {
#ifdef TAPID_TEST_CORE_PROFILE
                    const uint64_t profile_sink_start =
                        CoreProfileCaptureActive(core_profile) ? TapidGlobalClockNs() : 0u;
#endif
                    bool got_sink;
                    if (win_recipe && !win_emit_phase) {
                        // #34 consume: the retained window sink IS the output — no claim,
                        // no ledger entry, stays B_FILLING across firings.
                        this_buffer_out = win_ptr->sink;
                        got_sink = true;
                    } else {
                        // A retained combine window (#34) fires one node twice
                        // with two different stage subsets, which the graph does
                        // not model — keep those firings entirely on the legacy
                        // claim rather than half-binding them to node colours.
                        got_sink = ClaimPipelineSink(frontier, pc_out,
                                                     &this_buffer_out,
                                                     graph_colour_ok);
                    }
                    if (!got_sink || this_buffer_out == nullptr) {
                        ReleaseClaimedGatherInputs(gather_inputs, gather_n_inputs);
                        ReleaseIssueClaims(frontier, this_buffer_out, nullptr);
                        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                        b_exit = true;
                    }
#ifdef TAPID_TEST_CORE_PROFILE
                    if (profile_sink_start != 0u) {
                        const uint64_t elapsed = TapidGlobalClockNs() - profile_sink_start;
                        CoreDurationAdd(
                            core_profile->issuer.phase[
                                (uint32_t)CoreIssuerPhase::SinkClaim], elapsed);
                        profile_excluded_ns += elapsed;
                    }
#endif
                }

                if (!b_exit) {
                    d_config.ds->status.store(D_READY_TO_ISSUE_JOBS, cuda::memory_order_release);
                    // #34 consume: the window sink's meta is window-owned — never reset it
                    // per arrival (placement stamping happens in the success branch).
                    epoch_id = (win_recipe && !win_emit_phase)
                                   ? this_buffer_in->epoch_id
                                   : InitOutBuffer(this_buffer_in, this_buffer_out);
                    if (frontier.program_path) {
                        // Step 3: the stage list comes from the registered SOP descriptor —
                        // SopFor(node_kind) resolved above. JobIssuer is a generic driver:
                        // per-SOP behavior is the descriptor (data) selecting compiled hooks;
                        // this body never gains a model-specific branch (DESIGN_step3 §9).
                        pipeline_snapshot.n_stages = sop->n_stages;
                        for (uint32_t s = 0; s < sop->n_stages; s++) {
                            pipeline_snapshot.stages[s] = sop->stage[s];
                        }
                        if (win_emit_phase) {
                            // #34 convention: an EmitPerSequence SOP declares its consume
                            // op in stage[0] and its cohort-emit op in stage[1]; the emit
                            // firing runs single-stage with the stage[1] directive.
                            pipeline_snapshot.n_stages = 1u;
                            pipeline_snapshot.stages[0] = sop->stage[1];
                        }
                        has_pipeline_snapshot = false;
                    } else {
                        has_pipeline_snapshot = ReadPipelineSnapshot(pipeline_snapshot);
                        n_pipeline_stages = has_pipeline_snapshot ? pipeline_snapshot.n_stages : 1u;
                        if (has_pipeline_snapshot) {
                            this_buffer_out->func_type = pipeline_snapshot.stages[0].func;
                            this_buffer_out->directive_type = pipeline_snapshot.stages[0].directive;
                        } else {
                            pipeline_snapshot.n_stages = 1u;
                            pipeline_snapshot.stages[0].func = this_buffer_out->func_type;
                            pipeline_snapshot.stages[0].directive = this_buffer_out->directive_type;
                            pipeline_snapshot.stages[0].dep = StageDependency::TileLocal;
                        }
                    }
                    n_pipeline_stages = pipeline_snapshot.n_stages;
                    if (frontier.program_path && !(win_recipe && !win_emit_phase)) {
                        // #34 consume: NEVER re-stamp the retained window sink — it lives
                        // at the combine pc so the emit firing re-resolves the same SOP.
                        StampOutputPc(this_buffer_out, pc_out);
                    }
                    d_config.ds->status.store(D_FETCHING_SCOREBOARD, cuda::memory_order_release);
                    // Issue #39: program-path SOPs use per-sb claimed scratch (Step 3), so ANY
                    // idle scoreboard works — the all-idle/sb[0] gate (a Phase-3C global-ring
                    // simplification) deadlocked two queued multi-stage batches (hold-and-wait
                    // between budget admission and scoreboard fetch). Legacy path keeps it.
#ifdef TAPID_TEST_CORE_PROFILE
                    const uint64_t profile_scoreboard_start =
                        CoreProfileCaptureActive(core_profile) ? TapidGlobalClockNs() : 0u;
#endif
                    this_sb = frontier.program_path
                                  ? (!frontier.entry_source ? this_buffer_in->bound_sb
                                                            : FetchScoreBoard())
                                  : FetchScoreBoardForPipeline(n_pipeline_stages);
#ifdef TAPID_TEST_CORE_PROFILE
                    if (profile_scoreboard_start != 0u) {
                        const uint64_t elapsed =
                            TapidGlobalClockNs() - profile_scoreboard_start;
                        CoreDurationAdd(
                            core_profile->issuer.phase[
                                (uint32_t)CoreIssuerPhase::ScoreboardClaim], elapsed);
                        profile_excluded_ns += elapsed;
                    }
#endif
                    n_jobs_total = 0u;
                    for (uint32_t s = 0; s < MAX_PIPELINE_STAGES; s++) {
                        stage_n_tiles[s] = 0u;
                        stage_tile_rows_by_stage[s] = 0u;
                        stage_tile_cols_by_stage[s] = 0u;
                        stage_rows_logical[s] = 0u;
                        stage_cols_logical[s] = 0u;
                        stage_inner_dim[s] = 0u;
                        stage_tile_plan[s] = tapid::StageTilePlan{};
                        stage_tile_strategy[s] = tapid::TileStrategy{};
                    }
                    // #34 consume: the job grid covers the ARRIVAL's rows (the window sink
                    // holds every sequence; only the landed rows are being accumulated).
                    const uint32_t grid_rows = (win_recipe && !win_emit_phase)
                                                   ? this_buffer_in->token_row_n
                                                   : this_buffer_out->token_row_n;
                    graph_rows = grid_rows;
                    // The node's input width. A stage that inherits its width
                    // instead of declaring one resolves its column groups
                    // against this, the same way row groups resolve against
                    // grid_rows.
                    graph_input_cols = this_buffer_in->token_col_n;
                    // The graph models one node per SOP firing. A retained
                    // combine window (#34) fires the SAME node twice with two
                    // different stage subsets, which S1 does not model — skip
                    // the shadow there rather than assert against a subset.
                    graph_pc = graph_sched_ok ? this_buffer_in->pc : INVALID_PC;
                    bool tile_plan_ok = true;
                    for (uint32_t s = 0; s < n_pipeline_stages; s++) {
                        const uint32_t stage_input_rows =
                            (s == 0u) ? grid_rows : stage_rows_logical[s - 1u];
                        const uint32_t stage_input_cols =
                            (s == 0u) ? this_buffer_in->token_col_n
                                      : stage_cols_logical[s - 1u];
                        WorkerDescLookup worker_lookup = WorkerDescFor(
                            pipeline_snapshot.stages[s].func);
                        tapid::KernelExtent ext = ComputeStageExtent(
                            pipeline_snapshot.stages[s],
                            stage_input_rows,
                            stage_input_cols);
                        stage_rows_logical[s] = ext.rows;
                        stage_cols_logical[s] = ext.cols;
                        stage_inner_dim[s] = ext.inner_K;

                        TileStrategyLookup lookup = TileStrategyFor(
                            pipeline_snapshot.stages[s].directive);
                        tapid::TileStrategyInput input{
                            d_config.batch_ctx, &pipeline_snapshot.stages[s],
                            ext.rows, ext.cols,
                            s == 0u ? nullptr : &stage_tile_plan[s - 1u],
                            s == 0u ? nullptr : &pipeline_snapshot.stages[s - 1u]};
                        if (!worker_lookup.available ||
                            !tapid::StageExtentFits(
                                *worker_lookup.desc, ext,
                                stage_input_rows, stage_input_cols,
                                this_buffer_out->n_rows_meta,
                                this_buffer_out->token_col_cap) ||
                            !lookup.available || lookup.strategy.plan == nullptr ||
                            lookup.strategy.decode == nullptr ||
                            !lookup.strategy.plan(input, stage_tile_plan[s]) ||
                            stage_tile_plan[s].job_count == 0u ||
                            stage_tile_plan[s].job_count > MAX_JOBS_PER_STAGE ||
                            stage_tile_plan[s].completion_rows == 0u ||
                            stage_tile_plan[s].completion_rows > MAX_COMPLETION_ROW_GROUPS ||
                            stage_tile_plan[s].completion_cols == 0u ||
                            stage_tile_plan[s].completion_cols > MAX_COMPLETION_COL_GROUPS) {
                            printf("[gpu%u] tile strategy %u rejected stage %u shape %ux%u\n",
                                   d_config.self_device_id,
                                   (uint32_t)pipeline_snapshot.stages[s].directive,
                                   s, ext.rows, ext.cols);
                            tile_plan_ok = false;
                            break;
                        }
                        if (!tapid::BeginRectTopologyValidation(
                                stage_topology_validator, stage_tile_plan[s])) {
                            printf("[gpu%u] tile strategy %u advertised an invalid "
                                   "completion topology for stage %u\n",
                                   d_config.self_device_id,
                                   (uint32_t)pipeline_snapshot.stages[s].directive, s);
                            tile_plan_ok = false;
                            break;
                        }
                        for (uint32_t idx = 0u;
                             idx < stage_tile_plan[s].job_count; idx++) {
                            tapid::DecodedTile decoded{};
                            if (!lookup.strategy.decode(
                                    input, stage_tile_plan[s], idx, decoded) ||
                                !DecodedTileFitsPlan(
                                    decoded, ext.rows, ext.cols,
                                    stage_tile_plan[s],
                                    s == 0u ? nullptr : &stage_tile_plan[s - 1u],
                                    s == 0u ? nullptr
                                            : &pipeline_snapshot.stages[s - 1u]) ||
                                !tapid::AddRectTopologyTile(
                                    stage_topology_validator,
                                    stage_tile_plan[s], decoded)) {
                                printf("[gpu%u] tile strategy %u produced invalid tile %u "
                                       "for stage %u shape %ux%u\n",
                                       d_config.self_device_id,
                                       (uint32_t)pipeline_snapshot.stages[s].directive,
                                       idx, s, ext.rows, ext.cols);
                                tile_plan_ok = false;
                                break;
                            }
                        }
                        if (!tile_plan_ok) break;
                        if (!tapid::FinishRectTopologyValidation(
                                stage_topology_validator, stage_tile_plan[s],
                                ext.rows, ext.cols)) {
                            printf("[gpu%u] tile strategy %u left gaps/overlaps in "
                                   "stage %u shape %ux%u\n",
                                   d_config.self_device_id,
                                   (uint32_t)pipeline_snapshot.stages[s].directive,
                                   s, ext.rows, ext.cols);
                            tile_plan_ok = false;
                            break;
                        }
                        stage_tile_strategy[s] = lookup.strategy;
                        stage_tile_rows_by_stage[s] =
                            stage_tile_plan[s].completion_rows;
                        stage_tile_cols_by_stage[s] =
                            stage_tile_plan[s].completion_cols;
                        stage_n_tiles[s] = stage_tile_plan[s].job_count;
                        n_jobs_total += stage_n_tiles[s];
                    }
                    sop_n_scratch = (frontier.program_path && sop != nullptr)
                                        ? (uint32_t)sop->n_pingpong : 0u;
#ifdef TAPID_TEST_CORE_PROFILE
                    if (CoreProfileCaptureActive(core_profile) &&
                        profile_plan_start_ns != 0u) {
                        const uint64_t now = TapidGlobalClockNs();
                        const uint64_t elapsed = now - profile_plan_start_ns;
                        CoreDurationAdd(
                            core_profile->issuer.phase[
                                (uint32_t)CoreIssuerPhase::PlanAndBind],
                            elapsed >= profile_excluded_ns
                                ? elapsed - profile_excluded_ns : 0u);
                        profile_preissue_start_ns = now;
                    }
#endif
#ifdef TAPID_TEST_CORE_PROFILE
                    // Issue #122: sub-probe for the reserved-set/scratch/fanout
                    // claim chain (BindEntry/BindMid + ClaimScratchFromReserved +
                    // ClaimFanoutOutputs) — all on thread 0.
                    uint64_t preissue_reserved_start =
                        CoreProfileCaptureActive(core_profile) ? TapidGlobalClockNs() : 0u;
#endif
                    if (!tile_plan_ok) {
                        ReleaseClaimedGatherInputs(gather_inputs, gather_n_inputs);
                        ReleaseIssueClaims(frontier, this_buffer_out, this_sb);
                        if (this_buffer_in != nullptr) {
                            this_buffer_in->status.store(B_ERROR, cuda::memory_order_release);
                        }
                        Termination(nullptr, D_ERROR, D_SOP_UNSUPPORTED);
                        b_exit = true;
                    } else if (this_sb == nullptr || n_jobs_total == 0u) {
                        ReleaseClaimedGatherInputs(gather_inputs, gather_n_inputs);
                        ReleaseIssueClaims(frontier, this_buffer_out, nullptr);
                        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                        b_exit = true;
                    } else if (frontier.program_path &&
                               !(frontier.entry_source
                                   ? BindEntryReservedSet(this_sb, this_buffer_in, this_buffer_out, frontier.reserve_peak)
                                   : BindMidReservedSet(this_sb, this_buffer_in, this_buffer_out))) {
                        ReleaseClaimedGatherInputs(gather_inputs, gather_n_inputs);
                        ReleaseIssueClaims(frontier, this_buffer_out, this_sb);
                        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                        b_exit = true;
                    } else if (frontier.program_path &&
                               !BindNodeWorkSlabs(
                                   this_sb, graph_pc, this_buffer_in,
                                   this_buffer_out, graph_colour_ok,
                                   sop_n_scratch, sop_scratch_mat, graph_slots,
                                   graph_slabs, &graph_bound)) {
                        // Block pressure: the bound ledger cannot cover this node's
                        // slab set — release every claim and retry; never publish a
                        // partially initialized ScoreBoard (IMPLEMENT_step3 Gate D).
                        ReleaseClaimedGatherInputs(gather_inputs, gather_n_inputs);
                        ReleaseIssueClaims(frontier, this_buffer_out, this_sb);
                        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                        b_exit = true;
                    } else if (frontier.program_path && sop != nullptr &&
                               sop->fanout == FanoutRule::BulkByDevice &&
                               ((fanout_mask = SopFanoutDeviceMask(sop)),
                                (fanout_mask == 0u
                                     ? !ClaimFanoutOutputs(this_sb, this_buffer_in,
                                                           this_buffer_out, pc_out,
                                                           SopFanoutCount(sop),
                                                           fanout_outputs, fanout_refs)
                                     : !ClaimMaskedFanoutOutputs(this_sb, this_buffer_in,
                                                                 this_buffer_out, pc_out,
                                                                 fanout_mask,
                                                                 fanout_outputs,
                                                                 fanout_refs)))) {
                        ReleaseClaimedGatherInputs(gather_inputs, gather_n_inputs);
                        ReleaseIssueClaims(frontier, this_buffer_out, this_sb);
                        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                        b_exit = true;
                    } else {
#ifdef TAPID_TEST_CORE_PROFILE
                        // Close the reserved-claim sub-probe (we are now on the
                        // success path into the stamp loop setup).
                        if (preissue_reserved_start != 0u) {
                            const uint64_t now = TapidGlobalClockNs();
                            CoreDurationAdd(
                                core_profile->issuer.preissue_reserved_claim,
                                now >= preissue_reserved_start
                                    ? now - preissue_reserved_start : 0u);
                            preissue_reserved_start = 0u;
                        }
#endif
                        if (frontier.program_path && sop != nullptr &&
                            sop->fanout == FanoutRule::BulkByDevice) {
                            // Masked (remote) fan-out is DEVICE-indexed: the table spans
                            // the ACTIVE devices with explicit null refs on unused slots
                            // (T3.3; issue #63 — inactive tail is never table-indexed).
                            fanout_n_outputs = (fanout_mask != 0u)
                                                   ? d_config.active_device_count
                                                   : SopFanoutCount(sop);
                        } else {
                            fanout_n_outputs = 0u;
                        }
                        // ---- #34 window bookkeeping (thread-0 serialized; placement and
                        // cohort stamping happen ONLY once every claim has succeeded, so a
                        // transient failure can never leave phantom arrivals/cohorts). ----
                        if (win_recipe && win_ptr != nullptr) {
                            if (win_emit_phase) {
                                StampEmitCohort(win_ptr, (uint32_t)win_fire_seq);
                                this_buffer_out->request_id =
                                    win_ptr->seq_ids[win_fire_seq];
                                this_buffer_out->token_row_n =
                                    win_ptr->seq_rows[win_fire_seq];
                                win_ptr->seq_emitted[win_fire_seq] = 1u;
                                win_ptr->n_emitted++;
                                win_ptr->in_flight.store(WIN_EMIT,
                                                         cuda::memory_order_release);
                                TAPID_TRACE(TraceEvent::ReadyEmit,
                                            (uint8_t)POOL_WORK,
                                            (uint8_t)this_buffer_out->pool_id, 0u,
                                            win_ptr->sink->dblock_id,
                                            this_buffer_out->dblock_id,
                                            win_ptr->pc, pc_out,
                                            (uint32_t)win_ptr->seq_ids[win_fire_seq],
                                            win_ptr->seq_rows[win_fire_seq],
                                            0xFFFFFFFFu, 0xFFFFFFFFu);
                            } else {
                                if (!PlaceArrivalRows(win_ptr, this_buffer_in,
                                                      stage_cols_logical[n_pipeline_stages - 1u],
                                                      sop->combine_rule.expected_static)) {
                                    printf("[gpu%u] combine window overflow (pc %u): "
                                           "MAX_WINDOW_SEQS/rows exceeded\n",
                                           d_config.self_device_id, win_ptr->pc);
                                    this_buffer_in->status.store(B_ERROR,
                                                                 cuda::memory_order_release);
                                    Termination(nullptr, D_ERROR, D_FAILED_TO_ENQUEUE_JOB);
                                    b_exit = true;
                                } else {
                                    win_ptr->in_flight.store(WIN_CONSUME,
                                                             cuda::memory_order_release);
                                }
                            }
                        }
                        if (frontier.program_path && !b_exit) {
                            if (frontier.entry_source) {
                                TAPID_TRACE(TraceEvent::ReservedSetClaim,
                                            (uint8_t)this_buffer_in->pool_id,
                                            (uint8_t)this_buffer_out->pool_id,
                                            this_sb->reserved_set.n,
                                            this_buffer_in->dblock_id, this_buffer_out->dblock_id,
                                            this_buffer_in->pc, pc_out,
                                            (uint32_t)this_buffer_out->request_id,
                                            frontier.reserve_peak, 0xFFFFFFFFu, 0xFFFFFFFFu);
                            } else {
                                // Mid-pipeline advance: the remaining suffix-max may be below the
                                // held peak — mark the surplus idle spares B_DROPPED (§5.6.6).
                                DropSurplusReserved(this_sb, frontier.reserve_peak);
                            }
                            TAPID_TRACE(TraceEvent::Issue,
                                        (uint8_t)this_buffer_in->pool_id,
                                        (uint8_t)this_buffer_out->pool_id,
                                        this_sb->reserved_set.n,
                                        this_buffer_in->dblock_id, this_buffer_out->dblock_id,
                                        this_buffer_in->pc, pc_out,
                                        (uint32_t)this_buffer_out->request_id,
                                        frontier.reserve_peak, 0xFFFFFFFFu, 0xFFFFFFFFu,
                                        (uint16_t)frontier.step.node_kind,
                                        frontier.step.layer_idx);
                            const SchedMode sched_m = d_config.rt_cfg->sched_mode;
                            if ((sched_m == SchedMode::L || sched_m == SchedMode::P) &&
                                this_buffer_out->retained_sink != 0u) {
                                // #34: a retained window sink is never published — the
                                // traced-follow gate has nothing local to poll. 5a slice:
                                // release the gate (window batches run under Mode T).
                                g_mode_l_state = MODE_L_IDLE;
                            } else if (sched_m == SchedMode::L || sched_m == SchedMode::P) {
                                // Traced follow (D2.11) + Step 4.5 cross-device semantics.
                                const bool step_terminal =
                                    (frontier.step.flags & STEP_FLAG_TERMINAL) != 0u;
                                const bool step_boundary =
                                    (frontier.step.flags & STEP_FLAG_DEVICE_BOUNDARY) != 0u;
                                // Masked fan-out claims ring slots on every destination
                                // (self included) — the batch always leaves its sender
                                // ledger, so the traced local BlockRef dies here.
                                const bool leaves_device = (fanout_mask != 0u);
                                // Origin = the traced batch entered THIS device's program
                                // from a terminal source (not a landed reception block).
                                if (this_buffer_in->pool_id == POOL_TERMINAL) {
                                    g_mode_l_origin = true;
                                } else if (this_buffer_in->recv_src_device != 0xFFFFFFFFu) {
                                    g_mode_l_origin = false;
                                }
                                if (sched_m == SchedMode::P) {
                                    // #35: the gate releases AT the leaving boundary (or
                                    // terminal) — admit the next batch now; the outgoing
                                    // batch re-enters via drain-priority on return.
                                    if (step_terminal || step_boundary || leaves_device) {
                                        g_mode_l_state = MODE_L_IDLE;
                                    } else {
                                        g_mode_l_block = this_buffer_out;
                                        g_mode_l_epoch = this_buffer_out->slot_epoch;
                                        g_mode_l_state = MODE_L_TRACING;
                                    }
                                } else if (step_terminal) {
                                    g_mode_l_block = this_buffer_out;
                                    g_mode_l_epoch = this_buffer_out->slot_epoch;
                                    g_mode_l_state = MODE_L_AWAIT_TERMINAL;
                                } else if (leaves_device) {
                                    // #36: the local BlockRef dies at the boundary. The
                                    // ORIGIN keeps the gate closed on the traveling label
                                    // until the batch lands back; a transit device drops
                                    // the trace (the batch is no longer its concern).
                                    if (g_mode_l_origin) {
                                        g_mode_l_seq = this_buffer_in->request_id;
                                        g_mode_l_state = MODE_L_AWAIT_RETURN;
                                    } else {
                                        g_mode_l_state = MODE_L_IDLE;
                                    }
                                } else {
                                    g_mode_l_block = this_buffer_out;
                                    g_mode_l_epoch = this_buffer_out->slot_epoch;
                                    g_mode_l_state = MODE_L_TRACING;
                                }
                            }
                        }
                        if (!b_exit) {
                            // EmitPerSequence scans the retained window's full active
                            // range but compacts one selected cohort into the sink, so
                            // its job-grid rows and output rows intentionally differ.
                            const uint32_t final_rows =
                                (win_recipe && win_emit_phase && win_ptr != nullptr)
                                    ? win_ptr->seq_rows[win_fire_seq]
                                    : stage_rows_logical[n_pipeline_stages - 1u];
                            const uint32_t final_cols =
                                stage_cols_logical[n_pipeline_stages - 1u];
                            // The allocation pitch is fixed; these fields are the exact
                            // active rectangle produced by the final stage.
                            if (!(win_recipe && !win_emit_phase)) {
                                this_buffer_out->token_row_n = final_rows;
                                this_buffer_out->token_col_n = final_cols;
                            }
                            for (uint32_t i = 0u; i < fanout_n_outputs; i++) {
                                if (fanout_outputs[i] != nullptr) {
                                    fanout_outputs[i]->token_row_n = final_rows;
                                    fanout_outputs[i]->token_col_n = final_cols;
                                }
                            }
#ifdef TAPID_TEST_CORE_PROFILE
                            // Issue #122: __threadfence_system() is a device-wide
                            // visibility fence — could be a non-trivial stall on
                            // thread 0.  Time it separately.
                            const uint64_t preissue_threadfence_start =
                                CoreProfileCaptureActive(core_profile)
                                    ? TapidGlobalClockNs() : 0u;
#endif
                            __threadfence_system();
#ifdef TAPID_TEST_CORE_PROFILE
                            if (preissue_threadfence_start != 0u) {
                                const uint64_t now = TapidGlobalClockNs();
                                CoreDurationAdd(
                                    core_profile->issuer.preissue_threadfence,
                                    now >= preissue_threadfence_start
                                        ? now - preissue_threadfence_start : 0u);
                            }
#endif
                        }
                        // Issue #122: InitScoreboard and the ScoreBoard tail writes
                        // moved out of this thread-0 region — the reset is now a
                        // CTA-collective, so it runs past the __syncthreads() below.
                    }
                }
            }
        }

        __syncthreads();

        if (b_exit) {
            continue;
        }

        // Issue #122: 6144 independent atomic stores. On thread 0 alone this was
        // >90% of PreIssue; the whole issuer CTA clears the board here. Collective —
        // b_exit is __shared__, so every thread reaches this call or none does.
#ifdef TAPID_TEST_CORE_PROFILE
        // Only thread 0 reads this back, and InitScoreboard barriers internally,
        // so a plain local is race-free here.
        const uint64_t preissue_init_start =
            (t.linear_id == 0 && CoreProfileCaptureActive(d_config.core_profile))
                ? TapidGlobalClockNs() : 0u;
#endif
        InitScoreboard(this_sb, epoch_id, this_buffer_in, this_buffer_out,
                       pipeline_snapshot.stages, n_pipeline_stages,
                       stage_n_tiles, stage_tile_rows_by_stage,
                       stage_tile_cols_by_stage, n_jobs_total, t);
#ifdef TAPID_TEST_CORE_PROFILE
        if (preissue_init_start != 0u) {
            const uint64_t now = TapidGlobalClockNs();
            CoreDurationAdd(
                d_config.core_profile->issuer.preissue_init_scoreboard,
                now >= preissue_init_start ? now - preissue_init_start : 0u);
        }
#endif

        // ---- S1/S2 shadow graph instantiation -------------------------------
        // Write-only: the legacy JobQueue/WaitList path below is still the sole
        // acquisition authority. Two things are checked. (S1) the graph's own
        // job accounting reproduces the legacy total exactly — a mismatch means
        // the load-time templates and the issue-time tile plans disagree, which
        // would silently corrupt S5. (S2) the list headers are bound from the
        // SAME colour table the operands above were resolved from, so what a
        // worker will read at S5 is what it reads today.
        if (t.linear_id == 0) graph_stats = tapid::graph::GraphBatchStats{};
        __syncthreads();
        // ALWAYS initialize, even for a node the graph does not bind: a batch
        // that skipped init would leave the previous batch's instance readable,
        // and the S4 shadow retire reads it from the worker. Passing a null
        // graph resets the instance and leaves it explicitly empty.
        {
            const bool bound = graph_pc != INVALID_PC;
            tapid::graph::InitBatch(
                this_sb, bound ? d_config.graph : nullptr,
                bound ? graph_pc : 0u, graph_rows, graph_input_cols, epoch_id,
                graph_slabs, (uint32_t)M_MAX, t.linear_id, t.stride,
                &graph_stats);
        }
        if (graph_pc != INVALID_PC) {
            if (t.linear_id == 0) {
                if (graph_stats.status == tapid::graph::GraphInitStatus::NoGraph) {
                    // No graph was published for this program (its shapes are
                    // not load-time knowable, or an upload failed). Shadow off
                    // by design — there is nothing to compare against.
                    g_graph_shadow_skipped++;
                } else if (
                    graph_stats.status != tapid::graph::GraphInitStatus::Ok ||
                    graph_stats.n_jobs_expected != n_jobs_total) {
                    printf("[gpu%u] graph shadow mismatch pc %u node_kind %u "
                           "rows %u cols %u: "
                           "status %u lists %u graph_jobs %u legacy_jobs %u "
                           "roots %u zero_lists %u unbound %u\n",
                           d_config.self_device_id, graph_pc,
                           (uint32_t)frontier.step.node_kind, graph_rows,
                           graph_input_cols,
                           (uint32_t)graph_stats.status, graph_stats.n_lists,
                           graph_stats.n_jobs_expected, n_jobs_total,
                           graph_stats.n_roots, graph_stats.n_zero_lists,
                           graph_stats.n_unbound_slots);
                    g_graph_shadow_mismatch++;
                    Termination(nullptr, D_ERROR, D_GRAPH_SHADOW_MISMATCH);
                } else {
                    g_graph_shadow_batches++;
                }
            }
        } else if (t.linear_id == 0) {
            g_graph_shadow_skipped++;
        }

        // S5: publish everything a worker needs to DERIVE any job of this node.
        // Filled here, once per stage, from exactly the values the stamping
        // loop below uses — so a derived job and a stamped job cannot drift.
        if (t.linear_id == 0 && d_config.node_rt != nullptr) {
            const uint32_t sb_idx = ScoreBoardIndexOf(this_sb);
            if (sb_idx < (uint32_t)d_config.sb_size) {
                tapid::graph::NodeRuntime& rt = d_config.node_rt[sb_idx];
                rt.n_stages = n_pipeline_stages;
                for (uint32_t sgi = 0u; sgi < n_pipeline_stages &&
                                        sgi < (uint32_t)MAX_PIPELINE_STAGES; sgi++) {
                    tapid::graph::StageRuntime& sr = rt.stage[sgi];
                    sr.plan = stage_tile_plan[sgi];
                    sr.strategy = stage_tile_strategy[sgi];
                    sr.stage = pipeline_snapshot.stages[sgi];
                    sr.rows = stage_rows_logical[sgi];
                    sr.cols = stage_cols_logical[sgi];
                    sr.batch_ctx = d_config.batch_ctx;
                    sr.has_prev = sgi == 0u ? 0u : 1u;
                    if (sgi != 0u) {
                        sr.prev_plan = stage_tile_plan[sgi - 1u];
                        sr.prev_stage = pipeline_snapshot.stages[sgi - 1u];
                    } else {
                        sr.prev_plan = tapid::StageTilePlan{};
                        sr.prev_stage = StageDirective{};
                    }
                }
            }
        }

        if (t.linear_id == 0 && frontier.program_path) {
            // Overwrites the InitScoreboard defaults, so it has to follow it.
            this_sb->worker_base_ind = worker_base_cursor % N_WORKERS_PER_DEVICE;
            worker_base_cursor =
                (this_sb->worker_base_ind + 1u) % N_WORKERS_PER_DEVICE;
            this_sb->n_input_blocks = (uint8_t)gather_n_inputs;
            for (uint32_t i = 0; i < MAX_JOB_INPUTS; i++) {
                this_sb->input_blocks[i] =
                    (i < gather_n_inputs) ? gather_inputs[i] : nullptr;
            }
            this_sb->n_recv = fanout_n_outputs;
            for (uint32_t i = 0; i < MAX_DEVICES; i++) {
                this_sb->recv_blocks[i] =
                    (i < fanout_n_outputs) ? fanout_outputs[i] : nullptr;
                this_sb->recv_refs[i] =
                    (i < fanout_n_outputs) ? fanout_refs[i] : BlockRef{};
            }
        }
        // Workers read input_blocks/recv_blocks as soon as the stamp loop below
        // publishes a job, and the stamp loop runs on every thread — order the
        // thread-0 tail ahead of it.
        __syncthreads();

        if (t.linear_id == 0) {
            d_config.ds->status.store(D_ISSUING_JOBS, cuda::memory_order_release);
#ifdef TAPID_TEST_CORE_PROFILE
            if (CoreProfileCaptureActive(d_config.core_profile) &&
                profile_preissue_start_ns != 0u) {
                CoreDurationAdd(
                    d_config.core_profile->issuer.phase[
                        (uint32_t)CoreIssuerPhase::PreIssue],
                    TapidGlobalClockNs() - profile_preissue_start_ns);
                d_config.core_profile->issuer.sop_count++;
            }
#endif
            // Issue #122 probe: split pre-stamp (plan/decode/validate per stage,
            // all thread-0 serial work above this __syncthreads) from the actual
            // parallel stamp loop below. If pre-stamp dominates the Issue->
            // StampComplete gap, the bottleneck is the planning/validation, not
            // try_enqueue / try_enqueue_waiting.
            TAPID_TRACE(TraceEvent::StampStart, 0xFFu, 0xFFu, 0u,
                        this_buffer_in->dblock_id,
                        this_buffer_out != nullptr ? this_buffer_out->dblock_id : 0xFFFFFFFFu,
                        this_buffer_in->pc,
                        this_buffer_out != nullptr ? this_buffer_out->pc : INVALID_PC,
                        (uint32_t)this_buffer_in->request_id, 0u,
                        0xFFFFFFFFu, 0xFFFFFFFFu);
        }
        for (uint32_t stage = 0; stage < n_pipeline_stages; stage++) {
#ifdef TAPID_TEST_CORE_PROFILE
            CoreEnqueueProbe profile_stage_probe{};
            if (t.linear_id == 0 &&
                CoreProfileCaptureActive(d_config.core_profile)) {
                profile_stage_start_ns = TapidGlobalClockNs();
            }
            __syncthreads();
#endif
            const uint32_t stage_tiles = stage_n_tiles[stage];
            for (int base = 0; base < stage_tiles; base += t.stride) {
                uint32_t idx = t.linear_id + base;
                int failed = 0;
                if (idx < stage_tiles) {
                    tapid::TileStrategyInput tile_input{
                        d_config.batch_ctx, &pipeline_snapshot.stages[stage],
                        stage_rows_logical[stage], stage_cols_logical[stage],
                        stage == 0u ? nullptr : &stage_tile_plan[stage - 1u],
                        stage == 0u ? nullptr
                                    : &pipeline_snapshot.stages[stage - 1u]};
                    tapid::DecodedTile decoded{};
                    if (stage_tile_strategy[stage].decode == nullptr ||
                        !stage_tile_strategy[stage].decode(
                            tile_input, stage_tile_plan[stage], idx, decoded) ||
                        !DecodedTileFitsPlan(
                            decoded, stage_rows_logical[stage], stage_cols_logical[stage],
                            stage_tile_plan[stage],
                            stage == 0u ? nullptr : &stage_tile_plan[stage - 1u],
                            stage == 0u ? nullptr
                                        : &pipeline_snapshot.stages[stage - 1u])) {
                        failed = 1;
                    }
                    Job j{};
                    j.job_id        = idx;
                    j.sb            = this_sb;
                    j.func_type     = pipeline_snapshot.stages[stage].func;
                    j.input_stride  = this_buffer_in->token_col_cap;
                    j.output_stride = this_buffer_out->token_col_cap;
                    j.weight_stride = stage_cols_logical[stage];
                    j.inner_dim     = stage_inner_dim[stage];
                    j.active_cols   = (uint16_t)stage_cols_logical[stage];
                    j.completion_row = decoded.completion_row;
                    j.completion_col = decoded.completion_col;
                    j.dependency_tile = decoded.dependency_tile;
                    j.dependency_row = decoded.dependency_row;
                    j.dependency_col = decoded.dependency_col;
                    // Issue #71 step 4: dtype reaches the body from here. Activations take the
                    // stage's code (one width for in and out -- emit_row refuses a converting
                    // hop); weights take the pool's, so BF16 weights with FP32 activations is
                    // expressible, which is the pairing the Qwen port actually wants.
                    // Issue #71: the INPUT BLOCK is the authority for what it holds; the
                    // stage only declares what it wants. They must agree -- a stage declared
                    // BF16 over a block written FP32 would otherwise read every row at half
                    // stride and produce plausible garbage. The sink is stamped below with
                    // what this stage produces, so the next stage inherits a true dtype
                    // rather than a declared one.
                    const DType stage_dt = StageDType(pipeline_snapshot.stages[stage]);
                    const DType src_dt   = (this_buffer_in != nullptr)
                                               ? this_buffer_in->dtype : stage_dt;
                    if (src_dt != stage_dt) {
                        printf("[gpu%u] stage %u declares dtype %u but its source block holds %u\n",
                               d_config.self_device_id, (uint32_t)stage,
                               (unsigned)stage_dt, (unsigned)src_dt);
                        failed = 1;
                    }
                    j.in_dtype      = src_dt;
                    j.out_dtype     = stage_dt;
                    for (uint32_t wi = 0u; wi < MAX_JOB_WEIGHTS; wi++) {
                        j.wt_dtype[wi] = WeightDType();
                    }
                    if (this_buffer_out != nullptr) this_buffer_out->dtype = stage_dt;
                    j.accumulate    = 0u;
                    j.stage_idx     = (uint8_t)stage;

                    // Operand resolution (DESIGN_step3 §5): JobIssuer decodes every knowable
                    // pointer; the worker only consumes. Program path inter-stage scratch is
                    // the SOP's claimed ping-pong set from the bound ReservedSet
                    // (claimed_scratch[stage % n_pingpong]) — never the global work-pool
                    // ring. The Legacy no-program path keeps the Step-1 ring behavior.
                    // S2: with a published graph the operands come from the
                    // load-time interval colouring — j.in/j.output are a table
                    // lookup by the stage's slab_slot, with no ping-pong modulo
                    // and no runtime role decision anywhere on this path.
                    DataBlock* graph_in = nullptr;
                    DataBlock* graph_out = nullptr;
                    if (graph_bound && stage < graph_slots.n_stages) {
                        const uint16_t si = graph_slots.in_slot[stage];
                        const uint16_t so = graph_slots.out_slot[stage];
                        if (si < graph_slots.n_slabs) graph_in = graph_slabs[si];
                        if (so < graph_slots.n_slabs) graph_out = graph_slabs[so];
                    }
                    if (graph_in != nullptr) {
                        j.in[0] = graph_in->matrix;
                    } else if (stage == 0) {
                        j.in[0] = this_buffer_in->matrix;
                    } else if (frontier.program_path) {
                        j.in[0] = sop_scratch_mat[(stage - 1u) % sop_n_scratch];
                    } else {
                        j.in[0] = d_config.work_pool[(stage - 1u) % d_config.work_pool_size]->matrix;
                    }
                    if (graph_out != nullptr) {
                        j.output = graph_out->matrix;
                    } else if (stage + 1u == n_pipeline_stages) {
                        j.output = this_buffer_out->matrix;
                    } else if (frontier.program_path) {
                        j.output = sop_scratch_mat[stage % sop_n_scratch];
                    } else {
                        j.output = d_config.work_pool[stage % d_config.work_pool_size]->matrix;
                    }

	                    // Pre-stamped operand ABI: JobIssuer resolves all knowable operand
	                    // pointers and weights; the worker only materializes TileCtx.
	                    // Single-sink stages use the direct output pointer.
	                    for (uint32_t ii = 1; ii < MAX_JOB_INPUTS; ii++) j.in[ii] = nullptr;
	                    j.n_in           = 1u;
	                    j.n_wt           = 0u;
	                    // 5a substrate pull-forward (2026-07-07): out_mode stamping from
	                    // SOP.fanout. BulkByDevice masked with any peer bit → WriteRemote
	                    // (system fence before completion). LocalScatter → LocalScatter (local
	                    // per-key scatter into a local slab; same store+fence discipline as
	                    // FencedPeerStore — the worker system-fences before completion so the
	                    // scattered rows are visible before the SBW B_READY flip). Otherwise
	                    // WriteLocal. Cross-device BulkByDevice dispatch stays 5b.
	                    if (frontier.program_path && sop_fanout == FanoutRule::LocalScatter) {
	                        j.out_mode   = OutMode::LocalScatter;
	                    } else {
	                        j.out_mode   = (fanout_mask != 0u &&
	                                        (fanout_mask & ~(1u << d_config.self_device_id)) != 0u)
	                                           ? OutMode::WriteRemote
	                                           : OutMode::WriteLocal;
	                    }
	                    j.transpose_b    = 0u;
	                    j.weight_swap_slot = JOB_WEIGHT_SWAP_NONE;

	                    WorkerDescLookup wdl = WorkerDescFor(j.func_type);
	                    const tapid::KernelDescriptor* wdesc = wdl.available ? wdl.desc : nullptr;
	                    if (!wdl.available) {
	                        printf("[gpu%u] WorkerOP descriptor unavailable for func %u\n",
	                               d_config.self_device_id, (uint32_t)j.func_type);
	                        failed = 1;
	                    }
	                    if (wdl.available &&
	                        wdesc->weight_layout == tapid::WeightLayoutRule::ExpertMatrix) {
	                        j.weight_stride = (uint32_t)EXPERT_DIM_1;
	                    }
		                    const uint8_t needed_weights = wdl.available ? wdesc->n_weights : 0u;
		                    j.n_in = (wdl.available && wdesc->n_inputs > 0u) ? wdesc->n_inputs : 0u;
		                    j.n_wt = needed_weights;
		                    // Residual carrier (issue #68): a multi-stage SOP's source block is
		                    // held B_INUSE for the SOP's whole duration, but stages > 0 receive
		                    // only the previous scratch. A body that declares n_inputs >= 2 gets
		                    // the SOP source as in[1], so a fork-join (x -> branch -> x + branch)
		                    // needs no passenger column and no combine window.
		                    if (frontier.program_path && stage > 0u && j.n_in >= 2u) {
		                        // The residual source is a coloured buffer like any
		                        // other; the colouring is what keeps it alive across
		                        // the stages that do not read it.
		                        DataBlock* res = nullptr;
		                        if (graph_bound && stage < graph_slots.n_stages) {
		                            const uint16_t sr = graph_slots.res_slot[stage];
		                            if (sr < graph_slots.n_slabs) res = graph_slabs[sr];
		                        }
		                        j.in[1] = (res != nullptr) ? res->matrix
		                                                   : this_buffer_in->matrix;
		                    }
		                    if (stage == 0 && frontier.program_path) {
		                        for (uint32_t ii = 0; ii < j.n_in; ii++) {
		                            DataBlock* src_blk = (ii < this_sb->n_input_blocks)
		                                                     ? this_sb->input_blocks[ii]
		                                                     : nullptr;
		                            if (src_blk == nullptr || src_blk->matrix == nullptr) {
		                                printf("[gpu%u] WorkerOP %u missing input %u/%u for pc %u\n",
		                                       d_config.self_device_id, (uint32_t)j.func_type,
		                                       ii, (uint32_t)j.n_in, this_buffer_in->pc);
		                                failed = 1;
		                                break;
		                            }
		                            j.in[ii] = src_blk->matrix;
		                        }
	                    }
		                    if (needed_weights > MAX_JOB_WEIGHTS) {
	                        printf("[gpu%u] WorkerOP %u requests %u weights > MAX_JOB_WEIGHTS %zu\n",
	                               d_config.self_device_id, (uint32_t)j.func_type,
	                               (uint32_t)needed_weights, MAX_JOB_WEIGHTS);
	                        failed = 1;
	                    } else if (needed_weights > 0u &&
	                               sop_weight_src == WeightSource::DenseWeight) {
	                        // DenseWeight roles are packed in the directive's final
	                        // union word, one byte per descriptor-declared weight.
                        if (d_config.weight_pool == nullptr ||
                            d_config.dense_weights == nullptr) {
                            printf("[gpu%u] DenseWeight WorkerOP %u has no bound weight table\n",
                                   d_config.self_device_id, (uint32_t)j.func_type);
	                            failed = 1;
	                        } else {
	                            const StageDirective& sd = pipeline_snapshot.stages[stage];
	                            const WeightPool pool = *d_config.weight_pool;
	                            uint32_t primary_weight_stride = 0u;
	                            for (uint32_t wi = 0u; wi < needed_weights; wi++) {
	                                const WeightRole role = (WeightRole)
	                                    tapid::DenseWeightStageRoleSlot(sd, wi);
	                                WeightRef ref{};
                                ref.layer_idx = frontier.step.layer_idx;
	                                ref.role = role;
	                                ref.expert_id = WEIGHT_EXPERT_NONE;
	                                ref.shard_id = 0u;
	                                const TensorDesc td =
	                                    ResolveWeight(ref, pool.desc_epoch);
	                                const bool epoch_ok = td.desc_epoch != 0u &&
	                                    td.desc_epoch == pool.desc_epoch;
	                                const bool in_bounds = td.nbytes != 0u &&
	                                    pool.base != nullptr &&
	                                    td.offset_bytes <= pool.capacity_bytes &&
	                                    td.nbytes <= pool.capacity_bytes - td.offset_bytes;
                                // Descriptor extents describe activations, not a
                                // universal weight orientation (QKV/O/embed/LM
                                // head use different conventions). Binding has
                                // already validated rank, byte size and dense
                                // contiguous layout. The v1 Job ABI exposes the
                                // first tensor's leading stride for compatibility;
                                // multi-weight ops derive any non-primary shapes
                                // from their op contract.
                                bool shape_ok = wdesc != nullptr &&
                                    td.shape.rank > 0u && td.shape.rank <= 4u &&
                                    td.stride.dim[0] != 0u &&
	                                    td.stride.dim[0] <= UINT32_MAX;
	                                if (shape_ok &&
	                                    tapid::UsesStandardGemmWeightExtent(*wdesc)) {
	                                    shape_ok = j.inner_dim != 0u;
	                                    if (shape_ok) {
	                                        const uint64_t need_elems =
	                                            (uint64_t)(j.inner_dim - 1u) *
	                                                td.stride.dim[0] +
	                                            (uint64_t)j.active_cols;
	                                        shape_ok = td.nbytes >=
	                                            need_elems *
	                                                (uint64_t)DTypeBytes(td.dtype);
	                                    }
	                                }
	                                const bool dtype_ok =
	                                    td.dtype == DType::F32 || td.dtype == DType::BF16;
	                                if (!epoch_ok || !in_bounds || !dtype_ok || !shape_ok) {
	                                    printf("[gpu%u] DenseWeight miss/incompatible: layer=%u role=%u "
	                                           "weight=%u op=%u bytes=%llu dtype=%u\n",
	                                           d_config.self_device_id, (uint32_t)ref.layer_idx,
	                                           (uint32_t)ref.role, wi, (uint32_t)j.func_type,
	                                           (unsigned long long)td.nbytes, (uint32_t)td.dtype);
	                                    failed = 1;
	                                    break;
	                                }
	                                if (wi == 0u) {
	                                    primary_weight_stride =
	                                        (uint32_t)td.stride.dim[0];
	                                }
	                                j.wt[wi] = reinterpret_cast<const char*>(pool.base) +
	                                            td.offset_bytes;
	                                j.wt_dtype[wi] = td.dtype;
	                            }
	                            if (!failed) {
	                                j.weight_stride = primary_weight_stride;
	                            }
	                        }
	                    } else if (needed_weights > 0u &&
	                               sop_weight_src != WeightSource::None) {
	                        uint16_t swap_slot = JOB_WEIGHT_SWAP_NONE;
	                        const uint32_t expert_id = this_buffer_out->expert_id;
	                        void* expert_head = ResolveExpertWeightById(expert_id, &swap_slot);
	                        if (expert_head == nullptr) {
	                            printf("[gpu%u] expert %u not found while stamping WorkerOP %u weights\n",
	                                   d_config.self_device_id, expert_id, (uint32_t)j.func_type);
	                            failed = 1;
	                        } else {
	                            const uint64_t stride_elems = WorkerWeightStrideElements(
	                                wdesc, pipeline_snapshot.stages[stage],
	                                this_buffer_out->token_row_n);
	                            j.weight_swap_slot = swap_slot;
	                            // stride_elems is in ELEMENTS (WorkerWeightStrideElements), so the
	                            // byte scale is explicit here (#71 T2). As float* arithmetic this
	                            // read correctly only because the scale happened to match.
	                            const uint64_t stride_bytes =
	                                stride_elems * (uint64_t)WeightElemBytes();
	                            for (uint32_t wi = 0; wi < needed_weights; wi++) {
	                                j.wt[wi] = (char*)expert_head + wi * stride_bytes;
	                                j.wt_dtype[wi] = WeightDType();
	                            }
	                            if (j.func_type == FuncType::Down) {
	                                j.wt[0] = (char*)expert_head + 2u * stride_bytes;
	                            }
	                        }
	                    } else if (needed_weights > 0u) {
	                        printf("[gpu%u] WorkerOP %u requests weights from WeightSource::None\n",
	                               d_config.self_device_id, (uint32_t)j.func_type);
	                        failed = 1;
	                    }
	                    j.output_row_beg = decoded.row_beg;
	                    j.output_row_end = decoded.row_end;
	                    j.output_col_beg = decoded.col_beg;
	                    j.output_col_end = decoded.col_end;

	                    // S5: the stage's prototype. Every field except the tile
	                    // bounds and the decoded keys is stage-uniform, so one
	                    // stamped job IS the prototype for the whole stage. Taken
	                    // from the real stamping path so the two cannot drift.
	                    if (!failed && idx == 0u && d_config.node_rt != nullptr) {
	                        const uint32_t sb_idx = ScoreBoardIndexOf(this_sb);
	                        if (sb_idx < (uint32_t)d_config.sb_size &&
	                            stage < (uint32_t)MAX_PIPELINE_STAGES) {
	                            d_config.node_rt[sb_idx].proto[stage] = j;
	                        }
	                    }

	                    uint32_t tgt = WorkerQueueTarget(j);
	                    if (!failed) {
	                        failed = (stage == 0)
	                            ? !try_enqueue(
	                                  j, this_sb, d_config.rt_cfg->omni_retry_limit,
	                                  d_config.jq[tgt]
#ifdef TAPID_TEST_CORE_PROFILE
	                                  , &profile_stage_probe, tgt
#endif
	                                  )
	                            : !try_enqueue_waiting(
	                                  j, this_sb, d_config.rt_cfg->omni_retry_limit
#ifdef TAPID_TEST_CORE_PROFILE
	                                  , &profile_stage_probe
#endif
	                                  );
	                    }
                if (failed) {
                    printf("=== DAEMON ENQUEUE FAILURE ===\n");
                    printf("Failed at stage/tile: %u/%u\n", stage, idx);
                    printf("Stage tiles expected: %u\n", stage_tiles);
                    printf("Stripe width (blockDim.x): %u\n", t.stride);
                    printf("ScoreBoard: epoch=%d, jobs_expected=%u, jobs_finished=%u\n",
                        this_sb->epoch_id,
                        this_sb->n_jobs_expected.load(cuda::memory_order_relaxed),
                        this_sb->n_jobs_finished.load(cuda::memory_order_relaxed));
                    printf("Buffer info: rows=%u, cols=%u\n",
                        this_buffer_out->token_row_n,
                        this_buffer_out->token_col_n);
                    printf("Failed Job Details:\n");
                    printf("  job_id: %u\n", j.job_id);
                    printf("  scoreboard epoch_id: %d\n", this_sb->epoch_id);
                    printf("  output_row: [%u, %u)\n", j.output_row_beg, j.output_row_end);
                    printf("  output_col: [%u, %u)\n", j.output_col_beg, j.output_col_end);
                    printf("  input ptr: %p\n", (void*)j.in[0]);
                    printf("  output ptr: %p\n", (void*)j.output);
                    printf("  sb ptr: %p\n", (void*)j.sb);
                    printf("==============================\n");
                }
            }
            if (__syncthreads_or(failed)) {
                if (t.linear_id == 0) {
                    const uint32_t published = this_sb->n_jobs_published.load(
                        cuda::memory_order_acquire);
                    // If publication partially succeeded, the queue still contains Jobs
                    // that reference this scoreboard and its claimed buffers. Stop the
                    // daemon, but retain those objects until host teardown instead of
                    // creating a use-after-release window.
                    Termination(published == 0u ? this_sb : nullptr,
                                D_ERROR, D_FAILED_TO_ENQUEUE_JOB);
                    b_exit = true;
                }
                break;
            }
            }
#ifdef TAPID_TEST_CORE_PROFILE
            const CoreEnqueueProbe profile_stage_total = CoreBlockReduceEnqueue(
                profile_stage_probe, t.linear_id, profile_warp_scratch);
            if (t.linear_id == 0 &&
                CoreProfileCaptureActive(d_config.core_profile)) {
                const uint64_t wall = TapidGlobalClockNs() - profile_stage_start_ns;
                CoreDurationAdd(
                    d_config.core_profile->issuer.phase[
                        (uint32_t)CoreIssuerPhase::StageIssue], wall);
                CoreIssuerFuncProfile& func_profile =
                    d_config.core_profile->issuer.func[
                        (uint8_t)pipeline_snapshot.stages[stage].func];
                CoreDurationAdd(func_profile.stage_issue_wall, wall);
                CoreEnqueueAccumulate(func_profile.enqueue, profile_stage_total);
            }
#endif
        }

        __syncthreads();

        if (b_exit) {
            if (t.linear_id == 0) {
                if (this_buffer_out != nullptr) {
                    this_buffer_out->status.store(B_ERROR, cuda::memory_order_release);
                }
                const uint32_t published = this_sb == nullptr
                                               ? 0u
                                               : this_sb->n_jobs_published.load(
                                                     cuda::memory_order_acquire);
                if (published == 0u) {
                    ReleaseIssueClaims(frontier, this_buffer_out, this_sb);
                } else {
                    printf("[gpu%u] retaining issue claims after partial publication "
                           "(%u jobs) until daemon teardown\n",
                           d_config.self_device_id, published);
                }
            }
            continue;
        }

        if (t.linear_id == 0) {
            this_buffer_in->status.store(B_STALED, cuda::memory_order_release);
            d_config.ds->heartbeat.fetch_add(1u, cuda::memory_order_relaxed);
            // Issue #122 latency probe: end-of-stamp marker for one PC step.
            // Workers now hold every stage's jobs; the JobIssuer is about to
            // loop back and block on ClaimPipelineSource, which waits for the
            // SBW to publish the sink. The gap StampComplete -> next Issue
            // therefore bounds the worker compute + SBW detect/publish +
            // frontier-scan latency for this step.
            TAPID_TRACE(TraceEvent::StampComplete, 0xFFu, 0xFFu, 0u,
                        this_buffer_in->dblock_id,
                        this_buffer_out != nullptr ? this_buffer_out->dblock_id : 0xFFFFFFFFu,
                        this_buffer_in->pc,
                        this_buffer_out != nullptr ? this_buffer_out->pc : INVALID_PC,
                        (uint32_t)this_buffer_in->request_id, 0u,
                        0xFFFFFFFFu, 0xFFFFFFFFu);
        }
    }

    if (t.linear_id == 0) {
        if (d_config.ds->return_code.load(cuda::memory_order_acquire) == D_NULL) {
            Termination(nullptr, D_RETURNED, D_END_BY_HOST);
        }
    }
}

__device__ void BufferCleaner(DataBlock* block, ThreadLayout t)
{
    float* ref = static_cast<float*>(block->matrix);
    const uint64_t active = (uint64_t)block->token_row_n * block->token_col_n;
    for (uint64_t i = t.linear_id; i < active; i += t.stride) {
        const uint32_t row = (uint32_t)(i / block->token_col_n);
        const uint32_t col = (uint32_t)(i % block->token_col_n);
        ref[(uint64_t)row * block->token_col_cap + col] = 0.f;
    }
}

__device__ void ScoreBoardResetter(ScoreBoard* sb)
{
    sb->epoch_id = -1;
    sb->n_jobs_expected.store(0u, cuda::memory_order_release);
    sb->n_jobs_finished.store(0u, cuda::memory_order_release);
    sb->n_jobs_published.store(0u, cuda::memory_order_release);
    sb->current_stage = 0u;
    sb->n_stages = 0u;
    sb->waiting_list.head.store(0u, cuda::memory_order_release);
    sb->waiting_list.tail.store(0u, cuda::memory_order_release);
    sb->waiting_list.count.store(0u, cuda::memory_order_release);
    sb->waiting_list.direct_probe_fallbacks.store(0u, cuda::memory_order_release);
    for (uint32_t word = 0u; word < WAITLIST_OCCUPANCY_WORDS; word++) {
        sb->waiting_list.occ[word].store(0u, cuda::memory_order_release);
    }
    for (uint32_t stage = 0; stage < MAX_PIPELINE_STAGES; stage++) {
        sb->stage_jobs_expected[stage].store(0u, cuda::memory_order_release);
        sb->stage_jobs_finished[stage].store(0u, cuda::memory_order_release);
    }
    sb->input = nullptr;
    sb->output = nullptr;
    for (uint32_t i = 0; i < MAX_JOB_INPUTS; i++) sb->input_blocks[i] = nullptr;
    sb->n_input_blocks = 0u;
    for (uint32_t i = 0; i < MAX_DEVICES; i++) {
        sb->recv_blocks[i] = nullptr;
        sb->recv_refs[i] = BlockRef{};
    }
    sb->n_recv = 0u;
    ResetReservedSet(sb->reserved_set);
    sb->worker_base_ind = 0u;
    sb->in_use.store(0, cuda::memory_order_release);
}

__device__ void ScoreBoardParkBound(ScoreBoard* sb)
{
    if (sb == nullptr) return;
    sb->epoch_id = -1;
    sb->n_jobs_expected.store(0u, cuda::memory_order_release);
    sb->n_jobs_finished.store(0u, cuda::memory_order_release);
    sb->n_jobs_published.store(0u, cuda::memory_order_release);
    sb->current_stage = 0u;
    sb->n_stages = 0u;
    sb->waiting_list.head.store(0u, cuda::memory_order_release);
    sb->waiting_list.tail.store(0u, cuda::memory_order_release);
    sb->waiting_list.count.store(0u, cuda::memory_order_release);
    sb->waiting_list.direct_probe_fallbacks.store(0u, cuda::memory_order_release);
    for (uint32_t word = 0u; word < WAITLIST_OCCUPANCY_WORDS; word++) {
        sb->waiting_list.occ[word].store(0u, cuda::memory_order_release);
    }
    sb->input = nullptr;
    sb->output = nullptr;
    for (uint32_t i = 0; i < MAX_JOB_INPUTS; i++) sb->input_blocks[i] = nullptr;
    sb->n_input_blocks = 0u;
    for (uint32_t i = 0; i < MAX_DEVICES; i++) {
        sb->recv_blocks[i] = nullptr;
        sb->recv_refs[i] = BlockRef{};
    }
    sb->n_recv = 0u;
    sb->worker_base_ind = 0u;
    sb->in_use.store(1u, cuda::memory_order_release);
}

__device__ bool ShouldZeroCompletedInput(ScoreBoard* sb)
{
    // Program intermediates rely on logical extents and reserved-set ownership.
    // Legacy / old PipelineDescriptor keeps existing full-buffer clear behavior.
    return sb == nullptr || sb->output == nullptr || sb->output->pc == INVALID_PC;
}

__device__ bool check_all_zero(volatile uint32_t* active_workers, int n)
{
    for (int i = 0; i < n; i++) {
        if (active_workers[i] != 0) return false;
    }
    return true;
}

// Issue #122 design fix: the active_workers[] scan was a redundant safety belt
// on top of the atomic counter check. Workers self-stamp n_jobs_finished via
// MarkJobFinished (workers.cu), and they clear active_workers[w] BEFORE the
// atomic increment, so by the time n_jobs_finished == n_jobs_expected every
// contributing worker has already cleared its flag. The O(N_WORKERS) scan in
// the SBW's hot poll loop is unnecessary; the design-correct gate is just the
// three atomic checks. The scan is kept as a debug-only assertion that fires
// once per violation (to surface ordering bugs) without blocking cleanup.
__device__ bool CheckJobDone(ScoreBoard* sb)
{
    const bool counters_done =
        (sb->n_jobs_finished.load(cuda::memory_order_acquire) == sb->n_jobs_expected.load(cuda::memory_order_acquire)) &&
        (sb->in_use.load(cuda::memory_order_acquire) == 1) &&
        (sb->n_jobs_expected.load(cuda::memory_order_acquire) > 0);
    if (!counters_done) return false;
#ifdef TAPID_TEST_PIPELINE_TRACE
    // Debug-only invariant: if the counters say done, no worker should still
    // claim to be active on this sb. A violation here means a worker set
    // active_workers[w]=1 but hasn't reached MarkJobFinished yet — a real
    // ordering bug worth surfacing, not a gate to block on.
    if (!check_all_zero(sb->active_workers, N_WORKERS_PER_DEVICE)) {
        static __device__ int s_assert_warn = 0;
        if (s_assert_warn++ < 8) {
            printf("[gpu%u] CheckJobDone invariant: counters done but active_workers has non-zero\n",
                   d_config.self_device_id);
        }
    }
#endif
    return true;
}

__device__ bool CheckJobDoneWithDebug(ScoreBoard* sb)
{
    uint32_t finished = sb->n_jobs_finished.load(cuda::memory_order_acquire);
    uint32_t expected = sb->n_jobs_expected.load(cuda::memory_order_acquire);
    uint32_t in_use_val = sb->in_use.load(cuda::memory_order_acquire);

    d_config.sbws->n_jobs_finished.store(finished, cuda::memory_order_relaxed);
    d_config.sbws->n_jobs_expected.store(expected, cuda::memory_order_relaxed);
    d_config.sbws->in_use.store(in_use_val, cuda::memory_order_relaxed);
#ifdef TAPID_TEST_PIPELINE_TRACE
    bool workers_zero = check_all_zero(sb->active_workers, N_WORKERS_PER_DEVICE);
    d_config.sbws->active_workers_sum.store(workers_zero ? 0u : 1u, cuda::memory_order_relaxed);
    if ((finished == expected) && (in_use_val == 1) && (expected > 0) && !workers_zero) {
        static __device__ int s_dbg_warn = 0;
        if (s_dbg_warn++ < 8) {
            printf("[gpu%u] CheckJobDoneWithDebug invariant: counters done but active_workers has non-zero\n",
                   d_config.self_device_id);
        }
    }
#else
    d_config.sbws->active_workers_sum.store(0u, cuda::memory_order_relaxed);
#endif

    bool result = (finished == expected) && (in_use_val == 1) && (expected > 0);
    d_config.sbws->check_result.store(result ? 1u : 0u, cuda::memory_order_relaxed);
    return result;
}

__device__ bool IsStageTileDone(ScoreBoard* sb, uint32_t stage, uint32_t tile_id)
{
    uint32_t word = tile_id / 32u;
    uint32_t mask = 1u << (tile_id % 32u);
    return (sb->stage_tile_done[stage][word].load(cuda::memory_order_acquire) & mask) != 0u;
}

// Issue #136 rework D2: the live readiness test, factored so it can be driven
// either by a 128 B Job or by an 8 B WaitKey. Both forms read the SAME live
// counters, so the key form is a genuine prefilter, not an approximation --
// which is what lets the production promoter prune without a shared snapshot
// and therefore without block barriers.
__device__ bool StageDependencySatisfied(
    ScoreBoard* sb, uint32_t stage_idx, uint32_t tile, uint32_t row,
    uint32_t col)
{
    if (stage_idx == 0u) {
        return true;
    }

    const uint32_t prev_stage = stage_idx - 1u;
    const StageDependency dep = sb->stage_snapshot[prev_stage].dep;

    switch (dep) {
        case StageDependency::TileLocal:
            return IsStageTileDone(sb, prev_stage, tile);
        case StageDependency::RowStripe:
            return sb->stage_row_finished[prev_stage][row].load(cuda::memory_order_acquire) >=
                   sb->stage_tile_cols[prev_stage];
        case StageDependency::CrossStripe:
            return sb->stage_row_finished[prev_stage][row].load(cuda::memory_order_acquire) >=
                       sb->stage_tile_cols[prev_stage] &&
                   sb->stage_col_finished[prev_stage][col].load(cuda::memory_order_acquire) >=
                       sb->stage_tile_rows[prev_stage];
        case StageDependency::FullBarrier:
        default:
            return sb->stage_jobs_finished[prev_stage].load(cuda::memory_order_acquire) >=
                   sb->stage_jobs_expected[prev_stage].load(cuda::memory_order_acquire);
    }
}

__device__ bool IsWaitingJobReady(ScoreBoard* sb, const Job& job)
{
    return StageDependencySatisfied(
        sb, (uint32_t)job.stage_idx, (uint32_t)job.dependency_tile,
        (uint32_t)job.dependency_row, (uint32_t)job.dependency_col);
}

__device__ bool IsWaitKeyReady(ScoreBoard* sb, const WaitKey& key)
{
    return StageDependencySatisfied(
        sb, (uint32_t)key.StageIdx(), (uint32_t)key.DepTile(),
        (uint32_t)key.DepRow(), (uint32_t)key.DepCol());
}

#ifdef TAPID_TEST_CORE_PROFILE
__device__ uint64_t CoreDependencyReadyNs(ScoreBoard* sb, const Job& job)
{
    if (!CoreProfileCaptureActive(d_config.core_profile) || job.stage_idx == 0u) {
        return 0u;
    }
    const uint16_t scoreboard_index = CoreLookupScoreboardIndex(
        d_config.core_profile, sb);
    if (scoreboard_index == UINT16_MAX || scoreboard_index >= N_TOKEN_BUFFER) {
        return 0u;
    }
    const uint32_t prev_stage = (uint32_t)job.stage_idx - 1u;
    const CoreScoreboardProfile& profile =
        d_config.core_profile->scoreboards[scoreboard_index];
    switch (sb->stage_snapshot[prev_stage].dep) {
        case StageDependency::TileLocal:
            return profile.tile_ready_ns[prev_stage][job.dependency_tile];
        case StageDependency::RowStripe:
            return profile.row_ready_ns[prev_stage][job.dependency_row];
        case StageDependency::CrossStripe: {
            const uint64_t row = profile.row_ready_ns[prev_stage][job.dependency_row];
            const uint64_t col = profile.col_ready_ns[prev_stage][job.dependency_col];
            return row > col ? row : col;
        }
        case StageDependency::FullBarrier:
        default:
            return profile.stage_ready_ns[prev_stage];
    }
}
#endif

// Issue #122 design fix: parallelize the WaitList slot scan across all 256
// SBW threads. The original was single-threaded (called from
// `if (t.linear_id == 0)`) and scanned all wl->capacity (128) slots
// sequentially per SBW outer iteration — a real blocking point when the
// WaitList is full and the JobIssuer is blocked on count>=capacity.
//
// Strided scan: thread T scans slots [T, T+stride, T+2*stride, ...]. With
// stride=256 and capacity=128, threads 0..127 each scan 1 slot, threads
// 128..255 are idle. Each thread does its own CAS + try_enqueue_without_publish;
// concurrent promotes to the same per-worker pq are handled by the CAS in
// enqueue_to_ring (only one wins per slot, losers retry on the next slot).
//
// Issue #136 rework: ONE body for both builds. The profile build differs only by
// the `probe` argument, which is THREAD-LOCAL (registers/stack, plain arithmetic
// -- never atomics; see #128). Nothing here is shared, so nothing here needs a
// barrier, so the profile build measures the same promoter production runs.
//
// Returns the number of jobs THIS THREAD promoted (#134): the idle-poll backoff
// needs to know whether the round did any work, and in the barrier-free loop
// that signal is necessarily per-thread.
__device__ uint32_t PromoteReadyWaitingJobs(ScoreBoard* sb, ThreadLayout t
#ifdef TAPID_TEST_CORE_PROFILE
    , CorePromotionProbe* probe
#endif
)
{
    uint32_t promoted = 0u;
#ifdef TAPID_TEST_CORE_PROFILE
    const bool profile_on = CoreProfileCaptureActive(d_config.core_profile);
#endif
    JobWaitingList* wl = &sb->waiting_list;
    if (sb->in_use.load(cuda::memory_order_acquire) == 0 ||
        wl->count.load(cuda::memory_order_acquire) == 0) {
        return promoted;
    }

    for (uint32_t slot = t.linear_id; slot < wl->capacity; slot += t.stride) {
#ifdef TAPID_TEST_CORE_PROFILE
        // Counted per actual visit now, rather than seeded as wl->capacity by
        // thread 0 -- the seed was only there because the probe was shared.
        if (profile_on) probe->slots_scanned++;
#endif
        // Issue #136: two-step prune, no shared state and therefore no barriers.
        // occ[] is 128 B for the whole 1024-slot list, so it stays resident
        // instead of touching 1024 scattered 32 B Slot sectors; the 8 B WaitKey
        // then decides candidacy against LIVE counters, so a 128 B Job is only
        // read for a slot that is about to be claimed. Both prunes are hints --
        // the CAS below is authoritative.
        if (!WaitListIsOccupied(wl, slot)) {
            continue;
        }
        if (!IsWaitKeyReady(sb, LoadWaitKey(&wl->keys[slot]))) {
            continue;
        }
        if (wl->slots[slot].ready.load(cuda::memory_order_acquire) != 1u) {
            continue;
        }
        uint32_t expected = 1u;
        if (!wl->slots[slot].ready.compare_exchange_strong(
                expected, 2u, cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
#ifdef TAPID_TEST_CORE_PROFILE
            if (profile_on) probe->cas_failures++;
#endif
            continue;
        }

        Job job = wl->slots[slot].job;
        if (!IsWaitingJobReady(sb, job)) {
            // The sidecars are hints only. A reused slot or stale counter snapshot
            // must never turn into a false promotion.
            wl->slots[slot].ready.store(1u, cuda::memory_order_release);
            continue;
        }
#ifdef TAPID_TEST_CORE_PROFILE
        if (profile_on) {
            probe->dependencies_ready++;
            const uint64_t ready_ns = CoreDependencyReadyNs(sb, job);
            if (ready_ns != 0u) {
                const uint64_t now = TapidGlobalClockNs();
                const uint64_t lag = now >= ready_ns ? now - ready_ns : 0u;
                probe->lag_count++;
                probe->lag_total_ns = CoreSaturatingAdd(probe->lag_total_ns, lag);
                probe->lag_min_ns = CoreMinNonzero(probe->lag_min_ns, lag);
                if (lag > probe->lag_max_ns) probe->lag_max_ns = lag;
            }
        }
#endif

        uint32_t target = WorkerQueueTarget(job);
        // Short retry limit: if pq[target] is transiently full, back off and
        // let other slots drain rather than blocking the entire watcher.
        const uint64_t PQ_ENQUEUE_RETRY = 1000000u;  // ~64 ms at 64 ns/retry
        bool enqueued = false;
#ifdef TAPID_TEST_CORE_PROFILE
        if (profile_on) {
            CoreEnqueueProbe enqueue_observation{};
            enqueued = try_enqueue_without_publish(
                job, PQ_ENQUEUE_RETRY, d_config.pq[target],
                &enqueue_observation, target);
            CoreEnqueueAccumulate(probe->enqueue, enqueue_observation);
        } else {
            enqueued = try_enqueue_without_publish(
                job, PQ_ENQUEUE_RETRY, d_config.pq[target], nullptr, target);
        }
#else
        enqueued = try_enqueue_without_publish(
            job, PQ_ENQUEUE_RETRY, d_config.pq[target]);
#endif
        if (enqueued) {
            promoted++;
            const uint32_t old_count = wl->count.fetch_sub(
                1u, cuda::memory_order_release);
            // Clear the hint while the slot is still claimed. A producer may
            // reuse it immediately after ready becomes zero.
            WaitListClearOccupied(wl, slot);
            wl->slots[slot].ready.store(0u, cuda::memory_order_release);
#ifdef TAPID_TEST_CORE_PROFILE
            if (profile_on) {
                probe->promoted++;
                d_config.core_profile->active_waitlist_jobs.fetch_sub(
                    1u, cuda::memory_order_relaxed);
                if (old_count == 1u) {
                    CoreEmitEvent(
                        d_config.core_profile,
                        CoreProfileEventType::WaitListBecameEmpty,
                        TapidGlobalClockNs(), 0u, (uint32_t)sb->epoch_id,
                        (uint16_t)job.stage_idx);
                }
            }
#endif
        } else {
            // pq[target] still full after ~64 ms — restore slot and skip it for now.
            // ScoreBoardWatcher will retry on the next outer-loop iteration.
            wl->slots[slot].ready.store(1u, cuda::memory_order_release);
#ifdef TAPID_TEST_CORE_PROFILE
            if (profile_on) probe->queue_failures++;
#endif
        }
    }
    return promoted;
}

// Issue #122 RFC §4 (renamed from JobHandlingDaemon to JobPromoter to align
// with JobIssuer / ScoreBoardWatcher naming): dedicated daemon CTA that
// continuously scans in-use ScoreBoards' WaitLists and promotes ready entries
// to per-worker PromotionQueues. Decouples promotion cadence from SBW's
// detect+cleanup cycle — the root cause of the 0.97–10.3 ms `ready→promotion`
// latency growth measured in issue #122.
//
// Microbench (tests/waitlist_contention_bench.cu, RFC §5) confirmed that the
// WaitList queue layout is NOT the bottleneck under continuous draining
// (scan/enq=1.00, retry/enq=0.00 at N_SHARDS=1). The real contention comes
// from SBW-gated bursty draining; this daemon provides the continuous drain
// that eliminates it.
//
// All 256 threads call PromoteReadyWaitingJobs in parallel (strided scan,
// same as the old SBW call site).
//
// Issue #136 rework: the profile/production split that #127 introduced here is
// GONE, and deliberately so -- both builds now run this one barrier-free loop.
//
// History, because the shape is not obvious. #127 split the two builds because
// the profile build accumulated into a __shared__ CorePromotionProbe (a
// per-thread probe cannot take atomics -- CUDA has no atomics on local memory),
// shared accumulation needs __syncthreads() to publish, every barrier must be
// reached by all 256 threads, and this loop's `continue` on `in_use` is
// per-thread. So "add timers" cascaded into "block-uniform loop", which #127
// measured at ~15% of end-to-end prefill. #136 then deleted the barrier-free
// variant outright and shipped the barrier shape into production, where it
// wedged 1024-token prefill.
//
// The cascade is cut at its root: the probe is now thread-local and flushed
// straight into CoreSbwProfile with device atomics once per round
// (CoreSbwAtomicAccumulatePromotion). No shared state, no barriers, no
// block-uniform predicates -- and, importantly, the profile build now measures
// the same promoter production runs, instead of a structurally different one.
//
// #134: the idle-poll backoff state here is deliberately PER-THREAD, and stays so.
//
// The 256 threads share a strided WaitList scan, so a thread that happens to own no ready
// slots polls more slowly than its peers -- including on rounds where ITS slots became
// ready. Making the decision block-uniform would need a __shared__ flag and a
// __syncthreads() pair, i.e. exactly the structure this comment exists to keep out.
//
// The per-thread version is safe only because the ceiling SATURATES at 1 ms. A lagging
// thread falls at most one ceiling-length behind per round, so worst-case added promotion
// latency is bounded at ~1 ms x 129 steps rather than growing without limit. No job is
// lost and no thread stops scanning; only its cadence relaxes. If the ceiling is ever
// raised, revisit this -- the bound is the whole argument.
//
// #136: the per-round cost this loop used to carry -- a 1024-sector sweep of `ready` at
// Slot stride -- is gone. PromoteReadyWaitingJobs prunes on the 128 B occupancy bitmap
// and then on an 8 B WaitKey evaluated against live counters, so a 128 B Job is only
// touched for a slot about to be claimed.
__device__ void JobPromoter()
{
    const ThreadLayout t = LinearThreadLayout();
    uint32_t backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
    uint32_t backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
    PollBackoff backoff = MakePollBackoff(backoff_base_ns);
    while (ShouldRun()) {
        uint32_t round_promoted = 0u;
#ifdef TAPID_TEST_CORE_PROFILE
        // Thread-local: plain arithmetic only. Flushed once per round below.
        CorePromotionProbe probe{};
        const bool profile_on = CoreProfileCaptureActive(d_config.core_profile);
#endif
        for (size_t i = 0; i < d_config.sb_size; i++) {
            ScoreBoard* sb = d_config.sb[i];
            if (sb->in_use.load(cuda::memory_order_acquire) == 0) continue;
#ifdef TAPID_TEST_CORE_PROFILE
            // promotion_scan keeps its pre-#136 meaning: one wall-clock sample
            // per active ScoreBoard per round. Thread 0 times its own pass and
            // writes the aggregate alone, so no barrier and no race.
            const uint64_t scan_start_ns =
                (profile_on && t.linear_id == 0) ? TapidGlobalClockNs() : 0u;
            round_promoted += PromoteReadyWaitingJobs(sb, t, &probe);
            if (profile_on && t.linear_id == 0) {
                CoreDurationAdd(d_config.core_profile->sbw.promotion_scan,
                                TapidGlobalClockNs() - scan_start_ns);
            }
#else
            round_promoted += PromoteReadyWaitingJobs(sb, t);
#endif
        }
#ifdef TAPID_TEST_CORE_PROFILE
        // Flush into the same CoreSbwProfile fields the pre-#125 SBW call site
        // published, so `promoted` / `readiness_to_promotion` keep their meaning
        // across the daemon split.
        if (profile_on) {
            CoreSbwAtomicAccumulatePromotion(
                &d_config.core_profile->sbw, probe);
        }
#endif
        backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
        backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
        PollBackoffSleep(backoff, round_promoted == 0u, backoff_base_ns,
                         backoff_max_ns, NANOSLEEP_POLL_GROWTH);
    }
}

__device__ void ScoreBoardWatcher()
{
    const ThreadLayout t = LinearThreadLayout();
    // #134: SBW already ends every round with __syncthreads() before its sleep, so a
    // block-uniform idle signal is free here. "Active" = at least one scoreboard was
    // found complete and cleaned this round.
    __shared__ bool s_round_cleaned;
    uint32_t backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
    uint32_t backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
    PollBackoff backoff = MakePollBackoff(backoff_base_ns);
    __shared__ bool do_cleaning;
    __shared__ ScoreBoard* this_sb;
    __shared__ bool cleaning_program_path;
    __shared__ bool cleaning_terminal_output;
    __shared__ DataBlock* cleaning_output;
    __shared__ DataBlock* ready_blocks[MAX_DEVICES];
    __shared__ uint32_t ready_n;
    // Step 4.5 (#30/#31): remote reception blocks published this cleanup — flipped LAST
    // (after all local cleanup/park/reset, the #41 publication-order rule), via a system
    // fence + a remote B_READY store per destination (sender-local flip realization).
    __shared__ DataBlock* remote_blocks[MAX_DEVICES];
#ifdef TAPID_TEST_PIPELINE_TRACE
    __shared__ uint8_t   remote_dst[MAX_DEVICES];
    __shared__ uint32_t  remote_pc[MAX_DEVICES];
    __shared__ uint32_t  remote_batch[MAX_DEVICES];
#endif
    __shared__ uint32_t  remote_n;
    // #34: the completed batch's retained window sink (consume output or emit input);
    // its window's in_flight flag is cleared LAST, after all cleanup (the #41 rule).
    __shared__ DataBlock* window_sink;
#ifdef TAPID_TEST_CORE_PROFILE
    __shared__ bool profile_scoreboard_active;
    __shared__ bool profile_sample_inactive;
    __shared__ uint64_t profile_visit_start_ns;
    __shared__ uint64_t profile_completion_start_ns;
    __shared__ uint64_t profile_cleanup_start_ns;
    __shared__ uint32_t profile_round_active_workers;
    uint32_t profile_inactive_sample_counter = 0u;
#endif

    if (t.linear_id == 0) {
        d_config.sbws->status.store(SB_INITIATED, cuda::memory_order_release);
    }

    __syncthreads();

    while (ShouldRun()) {
        if (t.linear_id == 0) s_round_cleaned = false;   // #134 per-round idle signal
        __syncthreads();
#ifdef TAPID_TEST_CORE_PROFILE
        if (t.linear_id == 0) profile_round_active_workers = 0u;
#endif
        for (size_t i = 0; i < d_config.sb_size; i++) {
            if (t.linear_id == 0) {
                this_sb = d_config.sb[i];
                d_config.sbws->status.store(SB_IDLE, cuda::memory_order_release);
                d_config.sbws->scoreboard_id.store((uint32_t)i);
#ifdef TAPID_TEST_CORE_PROFILE
                profile_scoreboard_active =
                    this_sb->in_use.load(cuda::memory_order_acquire) != 0u;
                profile_sample_inactive = false;
                if (CoreProfileCaptureActive(d_config.core_profile)) {
                    const uint64_t now = TapidGlobalClockNs();
                    if (profile_scoreboard_active) {
                        profile_visit_start_ns = now;
                        CoreScoreboardProfile& scoreboard_profile =
                            d_config.core_profile->scoreboards[i];
                        if (scoreboard_profile.last_visit_ns != 0u) {
                            CoreDurationAdd(
                                d_config.core_profile->sbw.active_visit_gap,
                                now - scoreboard_profile.last_visit_ns);
                        }
                        scoreboard_profile.last_visit_ns = now;
                        // #127: promotion accounting moved to JobPromoter with
                        // the promote call itself (#125); SBW no longer seeds
                        // or publishes a promotion probe.
                    } else {
                        profile_sample_inactive =
                            ((profile_inactive_sample_counter++ & 255u) == 0u);
                        if (profile_sample_inactive) profile_visit_start_ns = now;
                    }
                }
#endif
            }
            __syncthreads();
            // Issue #122 RFC §4.3: PromoteReadyWaitingJobs moved to the
            // dedicated JobPromoter daemon (role 7 in omni_entry). SBW now
            // focuses on detect + cleanup only; promotion runs continuously
            // in a separate CTA, decoupling the scan cadence from SBW's
            // per-iteration cleanup cost.
#ifdef TAPID_TEST_CORE_PROFILE
            if (t.linear_id == 0 && profile_scoreboard_active &&
                CoreProfileCaptureActive(d_config.core_profile)) {
                profile_completion_start_ns = TapidGlobalClockNs();
            }
#endif
            if (t.linear_id == 0) {
                for (uint32_t stage = 0; stage < this_sb->n_stages; stage++) {
                    if (this_sb->stage_jobs_expected[stage].load(cuda::memory_order_acquire) > 0 &&
                        this_sb->stage_jobs_finished[stage].load(cuda::memory_order_acquire) >=
                            this_sb->stage_jobs_expected[stage].load(cuda::memory_order_acquire)) {
                        this_sb->current_stage = stage;
                    }
                }
                do_cleaning = CheckJobDoneWithDebug(this_sb);
                if (do_cleaning) s_round_cleaned = true;
#ifdef TAPID_TEST_CORE_PROFILE
                if (CoreProfileCaptureActive(d_config.core_profile)) {
                    const uint64_t now = TapidGlobalClockNs();
                    if (profile_scoreboard_active) {
                        CoreDurationAdd(
                            d_config.core_profile->sbw.completion_check,
                            now - profile_completion_start_ns);
                    } else if (profile_sample_inactive) {
                        CoreDurationAdd(
                            d_config.core_profile->sbw.inactive_scan,
                            now - profile_visit_start_ns);
                    }
                    // Issue #122 per-SOP profile: peak active workers on this
                    // scoreboard, and accumulate into the round-total so the
                    // post-round all-workers-idle state machine can decide.
                    uint32_t active_count = 0u;
                    for (uint32_t w = 0u; w < (uint32_t)N_WORKERS_PER_DEVICE; w++) {
                        if (this_sb->active_workers[w] != 0u) active_count++;
                    }
                    profile_round_active_workers += active_count;
                    CoreScoreboardProfile& sb_profile =
                        d_config.core_profile->scoreboards[i];
                    if (active_count > sb_profile.peak_active_workers) {
                        sb_profile.peak_active_workers = active_count;
                    }
                }
#endif
                // Issue #122 latency probe: snapshot the moment the SBW first
                // observes a scoreboard complete, BEFORE any cleanup runs. The
                // gap StampComplete -> SbwDetect bounds the worker compute +
                // SBW poll latency for the step whose jobs this sb holds; the
                // gap SbwDetect -> ParkPublish bounds the SBW cleanup.
                if (do_cleaning) {
                    DataBlock* in_blk = this_sb->input;
                    DataBlock* out_blk = this_sb->output;
                    TAPID_TRACE(TraceEvent::SbwDetect, 0xFFu, 0xFFu, 0u,
                                in_blk != nullptr ? in_blk->dblock_id : 0xFFFFFFFFu,
                                out_blk != nullptr ? out_blk->dblock_id : 0xFFFFFFFFu,
                                in_blk != nullptr ? in_blk->pc : INVALID_PC,
                                out_blk != nullptr ? out_blk->pc : INVALID_PC,
                                in_blk != nullptr ? (uint32_t)in_blk->request_id : 0u,
                                0u, 0xFFFFFFFFu, 0xFFFFFFFFu);
                }
            }

            __syncthreads();

            if (do_cleaning) {
                if (t.linear_id == 0) {
#ifdef TAPID_TEST_CORE_PROFILE
                    profile_cleanup_start_ns =
                        CoreProfileCaptureActive(d_config.core_profile)
                            ? TapidGlobalClockNs() : 0u;
#endif
                    cleaning_output = this_sb->output;
                    cleaning_program_path = (cleaning_output != nullptr &&
                                             cleaning_output->pc != INVALID_PC);
                    cleaning_terminal_output =
                        cleaning_program_path && cleaning_output->pool_id == POOL_TERMINAL;
                    ready_n = 0u;
                    remote_n = 0u;
                    window_sink = nullptr;
                    for (uint32_t r = 0; r < (uint32_t)MAX_DEVICES; r++) {
                        ready_blocks[r] = nullptr;
                        remote_blocks[r] = nullptr;
                    }
                    // #34: consume batch — the retained window sink is the output; it is
                    // never published or ledgered, only its in-flight flag clears at the end.
                    if (cleaning_output != nullptr && cleaning_output->retained_sink != 0u) {
                        window_sink = cleaning_output;
                    }

                    if (cleaning_program_path && !cleaning_terminal_output &&
                        window_sink == nullptr) {
                        if (this_sb->n_recv > 0u) {
                            for (uint32_t r = 0;
                                 r < this_sb->n_recv && r < (uint32_t)MAX_DEVICES;
                                 r++) {
                                DataBlock* recv = this_sb->recv_blocks[r];
                                if (recv == nullptr) continue;
                                if (this_sb->recv_refs[r].dblock_id >= (uint32_t)N_WORK_SLABS &&
                                    this_sb->recv_refs[r].pool_id == POOL_WORK) {
                                    // Reception-ring destination (#31), self OR peer: the
                                    // receiver owns it via land-!=-run — NEVER leak a
                                    // sender-local bound_sb; flip happens last, below.
                                    remote_blocks[remote_n] = recv;
#ifdef TAPID_TEST_PIPELINE_TRACE
                                    remote_dst[remote_n]    = (uint8_t)this_sb->recv_refs[r].device_id;
                                    remote_pc[remote_n]     = this_sb->recv_refs[r].dblock_id;
                                    remote_batch[remote_n]  =
                                        (this_sb->input != nullptr)
                                            ? (uint32_t)this_sb->input->request_id : 0u;
#endif
                                    remote_n++;
                                    continue;
                                }
                                recv->bound_sb = this_sb;
                                ready_blocks[ready_n++] = recv;
                            }
                        } else if (cleaning_output->pool_id == POOL_WORK) {
                            cleaning_output->bound_sb = this_sb;
                            ready_blocks[ready_n++] = cleaning_output;
                        }
                    }
                    d_config.sbws->status.store(SB_WORKING, cuda::memory_order_release);
                    if (cleaning_program_path) {
                        // Producer completion finalizes the §5.6.6 drop handshake: every
                        // B_DROPPED slab goes B_CLEANED, leaves the ledger, returns budget.
                        FinalizeDroppedReserved(this_sb);
                    }
                    if (cleaning_program_path && cleaning_terminal_output) {
                        ReleaseReservedSetToCleaned(this_sb, true);
                    }
                }
                __syncthreads();
                if (ShouldZeroCompletedInput(this_sb)) {
                    // Zeroing is dtype-agnostic (zero bits are zero at any width).
                    BufferCleaner(this_sb->input, t);
                }
                __syncthreads();
                if (t.linear_id == 0) {
                    if (!cleaning_program_path) {
                        SubstrateReleaseToCleaned(this_sb->input);
                        ScoreBoardResetter(this_sb);
                        if (cleaning_output != nullptr) {
                            __threadfence();
                            cleaning_output->status.store(B_READY, cuda::memory_order_release);
                        }
                    } else if (cleaning_terminal_output) {
                        if (this_sb->input != nullptr && this_sb->input->pool_id == POOL_TERMINAL) {
                            SubstrateReleaseToCleaned(this_sb->input);
                        } else if (this_sb->input != nullptr &&
                                   this_sb->input->recv_src_device != 0xFFFFFFFFu) {
                            // Step 4.5 (#31): a landed reception block consumed directly by
                            // the terminal step returns to its ring (credit restored).
                            TAPID_TRACE(TraceEvent::Terminal, 0xFFu,
                                        (uint8_t)cleaning_output->pool_id, 0u,
                                        this_sb->input->dblock_id,
                                        cleaning_output->dblock_id,
                                        this_sb->input->pc, INVALID_PC,
                                        (uint32_t)cleaning_output->request_id, 0u,
                                        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFu, 0xFFFFu,
                                        (uint8_t)this_sb->input->recv_src_device,
                                        (uint8_t)d_config.self_device_id);
                            RecvReleaseSlab(this_sb->input);
                        }
                        if (cleaning_output != nullptr) {
                            TAPID_TRACE(TraceEvent::Terminal, 0xFFu,
                                        (uint8_t)cleaning_output->pool_id, 0u,
                                        0xFFFFFFFFu, cleaning_output->dblock_id,
                                        cleaning_output->pc, INVALID_PC,
                                        (uint32_t)cleaning_output->request_id, 0u,
                                        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFu, 0xFFFFu,
                                        (uint8_t)d_config.self_device_id,
                                        (uint8_t)d_config.self_device_id);
                        }
                        ScoreBoardResetter(this_sb);
                        if (cleaning_output != nullptr) {
                            __threadfence();
                            cleaning_output->status.store(B_READY, cuda::memory_order_release);
                        }
                    } else {
                        // Local continuation exists only if a LOCAL ready block survives
                        // this cleanup; a batch whose every output went remote has LEFT the
                        // device — release everything (the receiver re-admits, land != run).
                        const bool batch_left_device = (ready_n == 0u);
                        for (uint32_t ii = 0;
                             ii < this_sb->n_input_blocks && ii < (uint32_t)MAX_JOB_INPUTS;
                             ii++) {
                            DataBlock* in = this_sb->input_blocks[ii];
                            if (in == nullptr) continue;
                            bool seen = false;
                            for (uint32_t jj = 0; jj < ii; jj++) {
                                if (this_sb->input_blocks[jj] == in) seen = true;
                            }
                            if (seen) continue;
                            if (in->retained_sink != 0u) {
                                // #34 emit batch: the window sink was the SOURCE — hand it
                                // back to the window (accepting again); in-flight clears
                                // at the end of this cleanup.
                                window_sink = in;
                                in->status.store(B_FILLING, cuda::memory_order_release);
                            } else if (in->pool_id == POOL_TERMINAL) {
                                SubstrateReleaseToCleaned(in);
                            } else if (in->recv_src_device != 0xFFFFFFFFu) {
                                // Step 4.5 (#31): consumed reception block → back to ring.
                                RecvReleaseSlab(in);
                            } else if (!batch_left_device) {
                                in->pc = INVALID_PC;
                                in->status.store(B_INUSE, cuda::memory_order_release);
                                MarkReservedRole(this_sb, in, ReservedRole::Spare, 0u);
                            }
                            // batch_left_device: ledger inputs are released below with the
                            // whole ReservedSet — no spare-ify needed.
                        }
                        // Step 3: the batch's ping-pong scratch is consumed — return every
                        // Scratch slab to an idle Spare for the next node / suffix drop.
                        ReleaseScratchToSpare(this_sb);
                        if (batch_left_device) {
                            ReleaseReservedSetToCleaned(this_sb, true);
                            ScoreBoardResetter(this_sb);
                        } else {
                            if (this_sb->n_recv > 0u) {
                                for (uint32_t r = 0;
                                     r < this_sb->n_recv && r < (uint32_t)MAX_DEVICES;
                                     r++) {
                                    if (this_sb->recv_blocks[r] == nullptr) continue;
                                    if (this_sb->recv_refs[r].device_id !=
                                        d_config.self_device_id) continue;
                                    MarkReservedRole(this_sb, this_sb->recv_blocks[r],
                                                     ReservedRole::Source, 1u);
                                }
                            } else {
                                MarkReservedRole(this_sb, this_sb->output, ReservedRole::Source, 1u);
                            }
                            ScoreBoardParkBound(this_sb);
                            __threadfence();
                            for (uint32_t r = 0; r < ready_n; r++) {
                                if (ready_blocks[r] != nullptr) {
                                    TAPID_TRACE(TraceEvent::ParkPublish, 0xFFu, 0xFFu, 0u,
                                                0xFFFFFFFFu, ready_blocks[r]->dblock_id,
                                                0xFFFFFFFFu, ready_blocks[r]->pc,
                                                (uint32_t)ready_blocks[r]->request_id, 0u,
                                                0xFFFFFFFFu, 0xFFFFFFFFu);
                                    ready_blocks[r]->status.store(B_READY, cuda::memory_order_release);
                                }
                            }
                        }
                        // Step 4.5 (#30/#31/#41): remote publication is the FINAL cleanup
                        // step — after every local release/park/reset — one system fence,
                        // then a remote B_READY store per destination. BoundaryLeave (#32)
                        // is emitted with the flip.
                        if (remote_n > 0u) {
                            __threadfence_system();
                            for (uint32_t r = 0; r < remote_n; r++) {
                                if (remote_blocks[r] == nullptr) continue;
#ifdef TAPID_TEST_PIPELINE_TRACE
                                TAPID_TRACE(TraceEvent::BoundaryLeave, 0xFFu,
                                            (uint8_t)POOL_WORK, 0u,
                                            0xFFFFFFFFu, remote_pc[r],
                                            0xFFFFFFFFu, INVALID_PC,
                                            remote_batch[r], 0u,
                                            0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFu, 0xFFFFu,
                                            (uint8_t)d_config.self_device_id,
                                            remote_dst[r]);
#endif
                                remote_blocks[r]->status.store(B_READY,
                                                               cuda::memory_order_release);
                            }
                        }
                    }
                    // #34: window handshake — release the in-flight flag LAST, after every
                    // local release/park/reset and remote flip (the #41 ordering rule).
                    if (window_sink != nullptr) {
                        __threadfence();
                        for (uint32_t w = 0; w < MAX_COMBINE_WINDOWS; w++) {
                            if (g_windows[w].sink == window_sink &&
                                g_windows[w].pc != INVALID_PC) {
                                g_windows[w].in_flight.store(WIN_FREE,
                                                             cuda::memory_order_release);
                            }
                        }
                    }
                    do_cleaning = false;
                    __threadfence();
#ifdef TAPID_TEST_CORE_PROFILE
                    if (profile_cleanup_start_ns != 0u) {
                        const uint64_t now = TapidGlobalClockNs();
                        CoreDurationAdd(
                            d_config.core_profile->sbw.cleanup,
                            now - profile_cleanup_start_ns);
                        if (cleaning_terminal_output) {
                            // Close any open all-workers-idle interval at the
                            // capture boundary so the post-round machine does
                            // not lose the trailing idle period.
                            CoreSbwProfile& sbw = d_config.core_profile->sbw;
                            if (sbw.all_workers_idle_entered_ns != 0u &&
                                now > sbw.all_workers_idle_entered_ns) {
                                const uint64_t elapsed =
                                    now - sbw.all_workers_idle_entered_ns;
                                sbw.all_workers_idle_ns = CoreSaturatingAdd(
                                    sbw.all_workers_idle_ns, elapsed);
                                if (elapsed > sbw.all_workers_idle_longest_ns) {
                                    sbw.all_workers_idle_longest_ns = elapsed;
                                }
                            }
                            sbw.all_workers_idle_entered_ns = 0u;
                            d_config.core_profile->capture_end_ns = now;
                            __threadfence();
                        }
                    }
#endif
                }
            }
            __syncthreads();
        }
        if (t.linear_id == 0) {
            d_config.sbws->heartbeat.fetch_add(1u);
        }
#ifdef TAPID_TEST_CORE_PROFILE
        // Issue #122 per-SOP profile: post-round all-workers-idle state machine.
        // If no scoreboard reported an active worker this round, every worker
        // is simultaneously not executing a computation task — accumulate that
        // interval. The first transition into all-idle stamps the entry; the
        // first transition out closes the interval and updates the longest.
        if (t.linear_id == 0 && CoreProfileCaptureActive(d_config.core_profile)) {
            CoreSbwProfile& sbw = d_config.core_profile->sbw;
            const uint64_t now = TapidGlobalClockNs();
            if (profile_round_active_workers == 0u) {
                if (sbw.all_workers_idle_entered_ns == 0u) {
                    sbw.all_workers_idle_entered_ns = now;
                    sbw.all_workers_idle_entries =
                        CoreSaturatingAdd(sbw.all_workers_idle_entries, 1u);
                }
            } else if (sbw.all_workers_idle_entered_ns != 0u) {
                const uint64_t entered = sbw.all_workers_idle_entered_ns;
                if (now > entered) {
                    const uint64_t elapsed = now - entered;
                    sbw.all_workers_idle_ns = CoreSaturatingAdd(
                        sbw.all_workers_idle_ns, elapsed);
                    if (elapsed > sbw.all_workers_idle_longest_ns) {
                        sbw.all_workers_idle_longest_ns = elapsed;
                    }
                }
                sbw.all_workers_idle_entered_ns = 0u;
            }
        }
#endif
        __syncthreads();
        backoff_base_ns = d_config.rt_cfg->nanosleep_poll_delay_ns;
        backoff_max_ns  = d_config.rt_cfg->nanosleep_poll_max_ns;
        PollBackoffSleep(backoff, !s_round_cleaned, backoff_base_ns,
                         backoff_max_ns, NANOSLEEP_POLL_GROWTH);
    }
}
