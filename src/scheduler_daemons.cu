#include "buffer_types.cuh"
#include "scheduler_daemons.cuh"
#include "device_config.cuh"
#include "data_substrate.cuh"
#include "control_registry.cuh"
#include "sop_registry.cuh"    // Step 3: SopFor + closed tile-strategy hook ids

extern __constant__ DeviceConfig d_config;

__device__ void ScoreBoardResetter(ScoreBoard* sb);

#ifdef TAPID_TEST_PIPELINE_TRACE
// Gate-B trace emit (test-only; IMPLEMENT_step2 §25). One fetch_add on the shared ring index
// gives the cross-daemon issue/complete/budget ORDER the Mode T/L assertion needs.
__device__ void EmitPipelineTrace(
    TraceEvent ev, uint8_t source_pool, uint8_t sink_pool, uint8_t reserved_n,
    uint32_t source_dblock, uint32_t sink_dblock, uint32_t pc, uint32_t pc_out,
    uint32_t batch_id, uint32_t reserve_peak, uint32_t free_before, uint32_t free_after,
    uint16_t node_kind = 0xFFFFu, uint16_t layer_idx = 0xFFFFu)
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
    __threadfence();
}
#define TAPID_TRACE(...) EmitPipelineTrace(__VA_ARGS__)
#else
#define TAPID_TRACE(...) ((void)0)
#endif

__device__ uint32_t ComputeTotalTile(uint32_t n_row, uint32_t n_col, uint32_t tile_row_dim, uint32_t tile_col_dim)
{
    uint32_t tiles_per_col = (n_row + tile_row_dim - 1) / tile_row_dim;
    uint32_t tiles_per_row = (n_col + tile_col_dim - 1) / tile_col_dim;

    return tiles_per_row * tiles_per_col;
}

__device__ bool JobDecoder(
    uint32_t n_row,
    uint32_t n_col,
    uint32_t tile_col_dim,
    uint32_t tile_row_dim,
    uint32_t tile_idx,
    Tile& tile,
    const uint32_t n_tiles
)
{
    if (tile_idx >= n_tiles) {
        return false;
    }

    uint32_t tiles_per_row = (n_col + tile_col_dim - 1) / tile_col_dim;

    uint32_t row_idx = tile_idx / tiles_per_row;
    uint32_t col_idx = tile_idx % tiles_per_row;

    tile.row_start = row_idx * tile_row_dim;
    tile.col_start = col_idx * tile_col_dim;
    tile.row_end = min(tile.row_start + tile_row_dim, n_row);
    tile.col_end = min(tile.col_start + tile_col_dim, n_col);

    return true;
}

// ---- Step 3: closed 5a tile-strategy hook dispatch (DESIGN_step3 §9B, D3.4) ----
// The SOP's {fetch × fanout} enums select a hook id (SelectTileHook); these
// dispatchers are the closed library. Signatures pin the A0 hook ABI: the
// BatchContext parameter is how data-dependent hooks (GatherByKeyWindow /
// BulkByDevice, 5b) will read n_tokens_per_expert — Single2D ignores it.
// JobIssuer never branches on a model; it only invokes the selected hook.

__device__ uint32_t SopComputeTotalTile(
    TileHookId hook, const BatchContext* /*batch_ctx*/, uint32_t n_row, uint32_t n_col)
{
    switch (hook) {
        case TileHookId::Single2D:
            return ComputeTotalTile(n_row, n_col, ROW_DIM_PER_BLOCK, COL_DIM_PER_BLOCK);
        case TileHookId::Unavailable:
        default:
            return 0u;   // explicit deferred/unavailable — caller must not issue
    }
}

__device__ bool SopJobDecoder(
    TileHookId hook, const BatchContext* /*batch_ctx*/,
    uint32_t n_row, uint32_t n_col, uint32_t tile_idx, uint32_t n_tiles, Tile& tile)
{
    switch (hook) {
        case TileHookId::Single2D:
            return JobDecoder(n_row, n_col, COL_DIM_PER_BLOCK, ROW_DIM_PER_BLOCK,
                              tile_idx, tile, n_tiles);
        case TileHookId::Unavailable:
        default:
            return false;
    }
}

__device__ float* ResolveExpertWeightById(const uint32_t expert_id, uint16_t* out_swap_slot)
{
    *out_swap_slot = JOB_WEIGHT_SWAP_NONE;
    ExpertMapLocal* em = d_config.local_eml;
    #pragma unroll
    for (int i = 0; i < N_LOCAL_EXPERT_PER_DEVICE; i++) {
        if (em->ids[i] == expert_id) {
            return em->matrices + em->offsets[i];
        }
    }

    SwapExpertMap* sem = d_config.local_sem;
    for (int i = 0; i < (int)N_MAX_SWAP_EXPERT; i++) {
        if (sem->slots[i].status.load(cuda::memory_order_acquire) == SE_ACTIVE &&
            sem->slots[i].id == expert_id) {
            sem->slots[i].n_act_job.fetch_add(1u, cuda::memory_order_relaxed);
            *out_swap_slot = (uint16_t)i;
            return (float*)((char*)sem->matrices + sem->slots[i].offset);
        }
    }
    return nullptr;
}

__device__ uint64_t WorkerWeightStrideElements(
    const tapid::KernelDescriptor* desc, const StageDirective& stage, uint32_t rows)
{
    if (desc == nullptr) return (uint64_t)EXPERT_DIM_0 * (uint64_t)EXPERT_DIM_1;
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
    // LegacySquare descriptors describe the op's compile-time K/N assumption for
    // TileCtx, NOT a job grid: the legacy issue grid stays the block's used token
    // extent (pre-Step-4 ComputeTotalTile behavior). Only Identity/GemmLike rules
    // let the descriptor reshape the per-stage grid.
    if (!dl.available || dl.desc->dim_rule == tapid::KernelDimRule::LegacySquare) {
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

    // Phase 5a Step 1: claim via compare_exchange so multiple writers (later: remote senders,
    // Step 7) are race-free. Exactly one claimant wins each slot; existing single-writer call
    // sites keep the same fast path. (DESIGN §4 / IMPLEMENT §C.)
    while (ShouldRun()) {
        T* this_buffer = buf[buffer_idx];

        BufferStatus expected = old_status;
        if (this_buffer->status.compare_exchange_strong(
                expected, new_status,
                cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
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

__device__ bool enqueue_to_ring(const Job& j, uint64_t retry_limit, JobQueue* jq)
{
	uint32_t head, tail;
    uint32_t n_retry = 0;
    while (ShouldRun() && n_retry <= retry_limit) {
        head = jq->head.load(cuda::memory_order_acquire);
        tail = jq->tail.load(cuda::memory_order_acquire);
        if (tail - head >= jq->capacity) {
            n_retry++;
            __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
            continue;
        }

        uint32_t slot = tail % jq->capacity;

        if (jq->tail.compare_exchange_strong(tail, tail + 1,
            cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
            while (ShouldRun() &&
                   jq->slots[slot].ready.load(cuda::memory_order_acquire) == 1) {
                __nanosleep(d_config.rt_cfg->nanosleep_slot_wait_ns);
            }
            if (!ShouldRun()) return false;
            jq->slots[slot].job = j;
            jq->count.fetch_add(1u, cuda::memory_order_release);
            __threadfence();
            jq->slots[slot].ready.store(1u, cuda::memory_order_release);
            return true;
        }
        n_retry++;
    }
    return false;
}

__device__ bool try_enqueue(const Job& j, ScoreBoard* sb, uint64_t retry_limit, JobQueue* jq)
{
    if (enqueue_to_ring(j, retry_limit, jq)) {
        sb->n_jobs_published.fetch_add(1u, cuda::memory_order_release);
        return true;
    }
    return false;
}

__device__ bool try_enqueue_without_publish(const Job& j, uint64_t retry_limit, JobQueue* jq)
{
    return enqueue_to_ring(j, retry_limit, jq);
}

__device__ bool try_enqueue_waiting(const Job& j, ScoreBoard* sb, uint64_t retry_limit)
{
    JobWaitingList* wl = &sb->waiting_list;
    uint32_t n_retry = 0;
    while (ShouldRun() && n_retry <= retry_limit) {
        if (wl->count.load(cuda::memory_order_acquire) >= wl->capacity) {
            n_retry++;
            __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
            continue;
        }

        uint32_t start = wl->tail.fetch_add(1u, cuda::memory_order_acq_rel);
        for (uint32_t offset = 0; offset < wl->capacity; offset++) {
            uint32_t slot = (start + offset) % wl->capacity;
            uint32_t expected = 0u;
            if (wl->slots[slot].ready.compare_exchange_strong(
                    expected, 2u, cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
                wl->slots[slot].job = j;
                __threadfence();
                wl->count.fetch_add(1u, cuda::memory_order_release);
                sb->n_jobs_published.fetch_add(1u, cuda::memory_order_release);
                wl->slots[slot].ready.store(1u, cuda::memory_order_release);
                return true;
            }
        }
        n_retry++;
        __nanosleep(d_config.rt_cfg->nanosleep_slot_wait_ns);
    }
    return false;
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
    to->token_col_n    = EXPERT_DIM_1;
    to->token_row_n    = ti->token_row_n;
    to->func_type      = ti->func_type;
    to->directive_type = ti->directive_type;
    to->request_id     = ti->request_id;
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
    if (blk == nullptr) return false;
    BufferStatus expected = B_READY;
    return blk->status.compare_exchange_strong(
        expected, B_INUSE,
        cuda::memory_order_acq_rel, cuda::memory_order_relaxed);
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
        BufferStatus expected = old_status;
        if (blk->status.compare_exchange_strong(
                expected, new_status,
                cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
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
            if (best == nullptr || blk->pc > best_pc) {
                best = blk;
                best_pc = blk->pc;
            }
        }

        if (best != nullptr && TryClaimReadyBlock(best)) {
            return best;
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
    frontier.entry_source = (src->pool_id == POOL_TERMINAL);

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

// ---- Mode L (traced single-batch follow, D2.11 / DESIGN §5.3) ----
// JobIssuer holds the block it just stamped and polls THAT block instead of scanning; it
// admits no other batch until the traced one terminates. State is written only by the
// JobIssuer block's thread 0 (one JobIssuer per device), so plain __device__ globals suffice.
// The trace is DEVICE-LOCAL by design — cross-device continuation needs a traveling batch
// label + remote-terminal signal (DESIGN §5.3 "Mode L caveat 2", 5b scope).
enum : uint32_t { MODE_L_IDLE = 0, MODE_L_TRACING = 1, MODE_L_AWAIT_TERMINAL = 2 };
__device__ uint32_t   g_mode_l_state = MODE_L_IDLE;
__device__ DataBlock* g_mode_l_block = nullptr;
__device__ uint32_t   g_mode_l_epoch = 0u;

__device__ bool ClaimPipelineSourceTraced(PipelineFrontier& frontier)
{
    // A recycled slot (slot_epoch moved on) means the traced batch was released
    // (terminal consumed, or error cleanup) — drop the stale trace.
    if (g_mode_l_state != MODE_L_IDLE &&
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
            BufferStatus expected = B_READY;
            if (blk->status.compare_exchange_strong(
                    expected, B_INUSE,
                    cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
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
    if (mode == SchedMode::L) {
        return ClaimPipelineSourceTraced(frontier);
    }
    // Mode P is reserved for 5b DeviceScatter boundaries (spec-only in Step 2, DESIGN §5.3);
    // it uses Mode T behavior until the leaving-boundary detector exists.

    DataBlock* src = FetchHighestPcReady(
        d_config.term_in, d_config.term_in_size,
        d_config.work_pool, d_config.work_pool_size);
    if (src == nullptr) return false;
    return PopulateProgramFrontier(frontier, src);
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

// Step 3 §6 — SOP ping-pong scratch comes from the batch's bound ReservedSet
// (idle Spare slabs, already held B_INUSE by the ledger), NEVER from the global
// work_pool ring (the old ibuf indexing) and never via a fresh mid-pipeline
// global claim (D2.17/D2.28). Marks each used slab ReservedRole::Scratch;
// ScoreBoardWatcher returns them to Spare on batch completion. All-or-nothing:
// on shortfall every tentative Scratch mark is rolled back and the caller
// releases-and-retries through the existing failure path.
__device__ bool ClaimScratchFromReserved(
    ScoreBoard* sb, DataBlock* source, DataBlock* sink,
    uint32_t n_scratch, float** scratch_mats)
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
        scratch_mats[found++] = blk->matrix;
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
    DataBlock** sink_out)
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

    if (source->pool_id == POOL_WORK && !AddReservedBlock(rs, source, ReservedRole::Source, 1u)) {
        return false;
    }
    if (sink->pool_id == POOL_WORK && !AddReservedBlock(rs, sink, ReservedRole::Sink, 1u)) {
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

    source->bound_sb = sb;
    if (sink->pool_id == POOL_WORK) sink->bound_sb = sb;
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
    uint8_t  n_before = rs.n;
    (void)n_before;   // trace-only (referenced by TAPID_TRACE under the test flag)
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
        TAPID_TRACE(TraceEvent::BudgetRelease, 0xFFu, 0xFFu, n_before,
                    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, INVALID_PC,
                    0u, released_budget, before, before + released_budget);
    }
}

__device__ void ReleaseIssueClaims(
    const PipelineFrontier& frontier,
    DataBlock* sink,
    ScoreBoard* sb)
{
    bool sink_in_reserved_set = ReservedSetContains(sb, sink);
    if (sb != nullptr) {
        ReleaseReservedSetToCleaned(sb, !frontier.budget_admitted);
        ScoreBoardResetter(sb);
    }
    if (sink != nullptr && !sink_in_reserved_set) {
        SubstrateReleaseToCleaned(sink);
    }
    if (frontier.block != nullptr) {
        frontier.block->status.store(B_READY, cuda::memory_order_release);
    }
    if (frontier.budget_admitted) {
        ReturnWorkBudget(frontier.reserve_peak);
    }
}

__device__ void InitScoreboard(
    ScoreBoard* sb, int32_t epoch_id, DataBlock* input, DataBlock* output,
    const StageDirective* stages, uint32_t n_stages,
    const uint32_t* stage_n_tiles, const uint32_t* stage_tile_rows,
    const uint32_t* stage_tile_cols, uint32_t n_jobs_total)
{
    sb->epoch_id = epoch_id;
    sb->in_use.store(1, cuda::memory_order_release);
    sb->input = input;
    sb->output = output;
    sb->current_stage = 0u;
    sb->n_stages = n_stages;
    sb->waiting_list.capacity = JOBQUEUE_CAPACITY;
    sb->waiting_list.head.store(0u, cuda::memory_order_release);
    sb->waiting_list.tail.store(0u, cuda::memory_order_release);
    sb->waiting_list.count.store(0u, cuda::memory_order_release);
    sb->n_jobs_expected.store(n_jobs_total, cuda::memory_order_release);
    sb->n_jobs_published.store(0u, cuda::memory_order_release);
    sb->n_jobs_finished.store(0u, cuda::memory_order_release);
    for (uint32_t stage = 0; stage < MAX_PIPELINE_STAGES; stage++) {
        sb->stage_snapshot[stage] = (stage < n_stages) ? stages[stage] : StageDirective{};
        sb->stage_tile_rows[stage] = (stage < n_stages) ? stage_tile_rows[stage] : 0u;
        sb->stage_tile_cols[stage] = (stage < n_stages) ? stage_tile_cols[stage] : 0u;
        sb->stage_jobs_expected[stage].store((stage < n_stages) ? stage_n_tiles[stage] : 0u, cuda::memory_order_release);
        sb->stage_jobs_finished[stage].store(0u, cuda::memory_order_release);
        for (uint32_t row = 0; row < N_ROWS_BUFFER / ROW_DIM_PER_BLOCK; row++) {
            sb->stage_row_finished[stage][row].store(0u, cuda::memory_order_release);
        }
        for (uint32_t col = 0; col < EXPERT_DIM_1 / COL_DIM_PER_BLOCK; col++) {
            sb->stage_col_finished[stage][col].store(0u, cuda::memory_order_release);
        }
        for (uint32_t word = 0; word < (N_MAX_TILE + 31) / 32; word++) {
            sb->stage_tile_done[stage][word].store(0u, cuda::memory_order_release);
        }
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
    __shared__ uint32_t input_buf_cursor;
    __shared__ PipelineSnapshot pipeline_snapshot;
    __shared__ bool has_pipeline_snapshot;
    __shared__ PipelineFrontier frontier;
    __shared__ uint32_t pc_out;
    // Step 3: SOP-selected issue state for the parallel stamp loop.
    __shared__ TileHookId sop_hook;
    __shared__ float*     sop_scratch_mat[M_MAX];
    __shared__ uint32_t   sop_n_scratch;

    if (t.linear_id == 0) {
        d_config.ds->status.store(D_INITIALIZED, cuda::memory_order_release);
        input_buf_cursor = 0;
    }

    __syncthreads();

    while (ShouldRun()) {

        if (t.linear_id == 0) {
            b_exit = false;
            this_buffer_out = nullptr;
            this_sb = nullptr;
            d_config.ds->status.store(D_FETCHING_INPUT_DATA, cuda::memory_order_release);
            bool got_source = ClaimPipelineSource(frontier, &input_buf_cursor);
            this_buffer_in = frontier.block;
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
                sop_hook = TileHookId::Unavailable;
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
                        sop_hook = SelectTileHook(sop->fetch, sop->fanout);
                        if (sop_hook == TileHookId::Unavailable ||
                            sop->handler != JobHandlerMode::WORKER) {
                            // Reserved capability (GatherByKeyWindow / BulkByDevice /
                            // LocalScatter / HOST executor): explicit deferred result,
                            // never silent success (D3.4 / D3.7; bodies land in 5b).
                            printf("[gpu%u] SOP for node_kind %u uses a reserved 5a capability "
                                   "(fetch/fanout/handler) — not runnable in this slice\n",
                                   d_config.self_device_id, (uint32_t)frontier.step.node_kind);
                            this_buffer_in->status.store(B_ERROR, cuda::memory_order_release);
                            Termination(nullptr, D_ERROR, D_SOP_UNSUPPORTED);
                            b_exit = true;
                        }
                    }
                }

                if (!b_exit && frontier.program_path && frontier.entry_source) {
                    uint32_t free_before = 0xFFFFFFFFu;
                    frontier.budget_admitted = TryReserveWorkBudget(frontier.reserve_peak, &free_before);
                    if (!frontier.budget_admitted) {
                        this_buffer_in->status.store(B_READY, cuda::memory_order_release);
                        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                        b_exit = true;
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
                    bool got_sink = ClaimPipelineSink(frontier, pc_out, &this_buffer_out);
                    if (!got_sink || this_buffer_out == nullptr) {
                        ReleaseIssueClaims(frontier, this_buffer_out, nullptr);
                        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                        b_exit = true;
                    }
                }

                if (!b_exit) {
                    d_config.ds->status.store(D_READY_TO_ISSUE_JOBS, cuda::memory_order_release);
                    epoch_id = InitOutBuffer(this_buffer_in, this_buffer_out);
                    if (frontier.program_path) {
                        // Step 3: the stage list comes from the registered SOP descriptor —
                        // SopFor(node_kind) resolved above. JobIssuer is a generic driver:
                        // per-SOP behavior is the descriptor (data) selecting compiled hooks;
                        // this body never gains a model-specific branch (DESIGN_step3 §9).
                        pipeline_snapshot.n_stages = sop->n_stages;
                        for (uint32_t s = 0; s < sop->n_stages; s++) {
                            pipeline_snapshot.stages[s] = sop->stage[s];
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
                    if (frontier.program_path) {
                        StampOutputPc(this_buffer_out, pc_out);
                    }
                    d_config.ds->status.store(D_FETCHING_SCOREBOARD, cuda::memory_order_release);
                    // Issue #39: program-path SOPs use per-sb claimed scratch (Step 3), so ANY
                    // idle scoreboard works — the all-idle/sb[0] gate (a Phase-3C global-ring
                    // simplification) deadlocked two queued multi-stage batches (hold-and-wait
                    // between budget admission and scoreboard fetch). Legacy path keeps it.
                    this_sb = frontier.program_path
                                  ? (!frontier.entry_source ? this_buffer_in->bound_sb
                                                            : FetchScoreBoard())
                                  : FetchScoreBoardForPipeline(n_pipeline_stages);
                    n_jobs_total = 0u;
                    for (uint32_t s = 0; s < MAX_PIPELINE_STAGES; s++) {
                        stage_n_tiles[s] = 0u;
                        stage_tile_rows_by_stage[s] = 0u;
                        stage_tile_cols_by_stage[s] = 0u;
                        stage_rows_logical[s] = 0u;
                        stage_cols_logical[s] = 0u;
                    }
                    for (uint32_t s = 0; s < n_pipeline_stages; s++) {
                        tapid::KernelExtent ext = ComputeStageExtent(
                            pipeline_snapshot.stages[s],
                            this_buffer_out->token_row_n,
                            this_buffer_out->token_col_n);
                        stage_rows_logical[s] = ext.rows;
                        stage_cols_logical[s] = ext.cols;
                        stage_tile_rows_by_stage[s] =
                            (ext.rows + ROW_DIM_PER_BLOCK - 1u) / ROW_DIM_PER_BLOCK;
                        stage_tile_cols_by_stage[s] =
                            (ext.cols + COL_DIM_PER_BLOCK - 1u) / COL_DIM_PER_BLOCK;
                        stage_n_tiles[s] = stage_tile_rows_by_stage[s] * stage_tile_cols_by_stage[s];
                        n_jobs_total += stage_n_tiles[s];
                    }
                    sop_n_scratch = (frontier.program_path && sop != nullptr)
                                        ? (uint32_t)sop->n_pingpong : 0u;
                    if (this_sb == nullptr || n_jobs_total == 0u) {
                        ReleaseIssueClaims(frontier, this_buffer_out, nullptr);
                        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                        b_exit = true;
                    } else if (frontier.program_path &&
                               !(frontier.entry_source
                                   ? BindEntryReservedSet(this_sb, this_buffer_in, this_buffer_out, frontier.reserve_peak)
                                   : BindMidReservedSet(this_sb, this_buffer_in, this_buffer_out))) {
                        ReleaseIssueClaims(frontier, this_buffer_out, this_sb);
                        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                        b_exit = true;
                    } else if (frontier.program_path &&
                               !ClaimScratchFromReserved(this_sb, this_buffer_in, this_buffer_out,
                                                         sop_n_scratch, sop_scratch_mat)) {
                        // Block pressure: the bound ledger cannot cover the SOP's declared
                        // ping-pong set — release every claim and retry; never publish a
                        // partially initialized ScoreBoard (IMPLEMENT_step3 Gate D).
                        ReleaseIssueClaims(frontier, this_buffer_out, this_sb);
                        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
                        b_exit = true;
                    } else {
                        if (frontier.program_path) {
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
                            if (d_config.rt_cfg->sched_mode == SchedMode::L) {
                                // Lock the trace onto the block just stamped: poll it next
                                // iteration instead of scanning (D2.11). A terminal sink is
                                // awaited (published B_READY at completion), never re-claimed.
                                g_mode_l_block = this_buffer_out;
                                g_mode_l_epoch = this_buffer_out->slot_epoch;
                                g_mode_l_state = (frontier.step.flags & STEP_FLAG_TERMINAL)
                                                     ? MODE_L_AWAIT_TERMINAL
                                                     : MODE_L_TRACING;
                            }
                        }
                        InitScoreboard(this_sb, epoch_id, this_buffer_in, this_buffer_out,
                                       pipeline_snapshot.stages, n_pipeline_stages,
                                       stage_n_tiles, stage_tile_rows_by_stage,
                                       stage_tile_cols_by_stage, n_jobs_total);
                    }
                }
            }
        }

        __syncthreads();

        if (b_exit) {
            continue;
        }

        if (t.linear_id == 0) {
            d_config.ds->status.store(D_ISSUING_JOBS, cuda::memory_order_release);
        }
        Tile tile;
        for (uint32_t stage = 0; stage < n_pipeline_stages; stage++) {
            const uint32_t stage_tiles = stage_n_tiles[stage];
            for (int base = 0; base < stage_tiles; base += t.stride) {
                uint32_t idx = t.linear_id + base;
                int failed = 0;
                if (idx < stage_tiles) {
                    if (frontier.program_path) {
                        // SOP-selected strategy hook (closed 5a library) — JobIssuer never
                        // knows the op's shape; the hook id came from the descriptor.
                        (void) SopJobDecoder(sop_hook, d_config.batch_ctx,
                                             stage_rows_logical[stage],
                                             stage_cols_logical[stage],
                                             idx, stage_tiles, tile);
                    } else {
                        (void) JobDecoder(stage_rows_logical[stage],
                                            stage_cols_logical[stage],
                                            COL_DIM_PER_BLOCK,
                                            ROW_DIM_PER_BLOCK,
                                            idx,
                                            tile,
                                            stage_tiles);
                    }
                    Job j{};
                    j.job_id        = idx;
                    j.epoch_id      = epoch_id;
                    j.sb            = this_sb;
                    j.expert        = this_buffer_out->expert_id;
                    j.func_type     = pipeline_snapshot.stages[stage].func;
                    j.directive_type = pipeline_snapshot.stages[stage].directive;
                    j.accumulate    = 0u;
                    j.stage_idx     = (uint8_t)stage;

                    // Operand resolution (DESIGN_step3 §5): JobIssuer decodes every knowable
                    // pointer; the worker only consumes. Program path inter-stage scratch is
                    // the SOP's claimed ping-pong set from the bound ReservedSet
                    // (claimed_scratch[stage % n_pingpong]) — never the global work-pool
                    // ring. The Legacy no-program path keeps the Step-1 ring behavior.
                    if (stage == 0) {
                        j.input = this_buffer_in->matrix;
                    } else if (frontier.program_path) {
                        j.input = sop_scratch_mat[(stage - 1u) % sop_n_scratch];
                    } else {
                        j.input = d_config.work_pool[(stage - 1u) % d_config.work_pool_size]->matrix;
                    }
                    if (stage + 1u == n_pipeline_stages) {
                        j.output = this_buffer_out->matrix;
                    } else if (frontier.program_path) {
                        j.output = sop_scratch_mat[stage % sop_n_scratch];
                    } else {
                        j.output = d_config.work_pool[stage % d_config.work_pool_size]->matrix;
                    }

	                    // Pre-stamped operand ABI: JobIssuer resolves all knowable operand
	                    // pointers and weights; the worker only materializes TileCtx.
	                    // Single-sink stages use the direct output pointer.
	                    j.in[0]          = j.input;
	                    j.n_in           = 1u;
	                    j.n_wt           = 0u;
	                    j.out_mode       = OutMode::WriteLocal;
	                    j.locality       = LocalityTag::Local;
	                    j.transpose_b    = 0u;
	                    j.out_target_idx = JOB_OUT_DIRECT;
	                    j.weight_swap_slot = JOB_WEIGHT_SWAP_NONE;

	                    WorkerDescLookup wdl = WorkerDescFor(j.func_type);
	                    const tapid::KernelDescriptor* wdesc = wdl.available ? wdl.desc : nullptr;
	                    const uint8_t needed_weights = wdl.available ? wdesc->n_weights : 1u;
	                    j.n_in = (wdl.available && wdesc->n_inputs > 0u) ? wdesc->n_inputs : 1u;
	                    j.n_wt = needed_weights;
	                    if (needed_weights > MAX_JOB_WEIGHTS) {
	                        printf("[gpu%u] WorkerOP %u requests %u weights > MAX_JOB_WEIGHTS %zu\n",
	                               d_config.self_device_id, (uint32_t)j.func_type,
	                               (uint32_t)needed_weights, MAX_JOB_WEIGHTS);
	                        failed = 1;
	                    } else if (needed_weights > 0u) {
	                        uint16_t swap_slot = JOB_WEIGHT_SWAP_NONE;
	                        float* expert_head = ResolveExpertWeightById(j.expert, &swap_slot);
	                        if (expert_head == nullptr) {
	                            printf("[gpu%u] expert %u not found while stamping WorkerOP %u weights\n",
	                                   d_config.self_device_id, j.expert, (uint32_t)j.func_type);
	                            failed = 1;
	                        } else {
	                            const uint64_t stride_elems = WorkerWeightStrideElements(
	                                wdesc, pipeline_snapshot.stages[stage],
	                                this_buffer_out->token_row_n);
	                            j.weight_swap_slot = swap_slot;
	                            for (uint32_t wi = 0; wi < needed_weights; wi++) {
	                                j.wt[wi] = expert_head + wi * stride_elems;
	                            }
	                            if (j.func_type == FuncType::Down) {
	                                j.wt[0] = expert_head + 2u * stride_elems;
	                            }
	                        }
	                    }
	                    ControlDispatch(j.directive_type, tile, j);

	                    uint32_t tgt = idx % N_WORKERS_PER_DEVICE;
	                    if (!failed) {
	                        failed = (stage == 0)
	                            ? !try_enqueue(j, this_sb, d_config.rt_cfg->omni_retry_limit, d_config.jq[tgt])
	                            : !try_enqueue_waiting(j, this_sb, d_config.rt_cfg->omni_retry_limit);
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
                    printf("  epoch_id: %d\n", j.epoch_id);
                    printf("  expert: %u\n", j.expert);
                    printf("  output_row: [%u, %u)\n", j.output_row_beg, j.output_row_end);
                    printf("  output_col: [%u, %u)\n", j.output_col_beg, j.output_col_end);
                    printf("  input ptr: %p\n", (void*)j.input);
                    printf("  output ptr: %p\n", (void*)j.output);
                    printf("  sb ptr: %p\n", (void*)j.sb);
                    printf("==============================\n");
                }
            }
            if (__syncthreads_or(failed)) {
                if (t.linear_id == 0) {
	                    printf("n jobs expected: %u\n", n_jobs_total);
                    Termination(this_sb, D_ERROR, D_FAILED_TO_ENQUEUE_JOB);
                    b_exit = true;
                }
                break;
            }
            }
        }

        __syncthreads();

        if (b_exit) {
            if (t.linear_id == 0) {
                if (this_buffer_out != nullptr) {
                    this_buffer_out->status.store(B_ERROR, cuda::memory_order_release);
                }
                ReleaseIssueClaims(frontier, this_buffer_out, this_sb);
            }
            continue;
        }

        if (t.linear_id == 0) {
            this_buffer_in->status.store(B_STALED, cuda::memory_order_release);
            d_config.ds->heartbeat.fetch_add(1u, cuda::memory_order_relaxed);
                printf("n jobs expected: %u\n", n_jobs_total);
        }
    }

    if (t.linear_id == 0) {
        if (d_config.ds->return_code.load(cuda::memory_order_acquire) == D_NULL) {
            Termination(nullptr, D_RETURNED, D_END_BY_HOST);
        }
    }
}

__device__ void BufferCleaner(float* ref, ThreadLayout t)
{
    uint32_t stride = t.stride;
    uint32_t idx = t.linear_id;
    for (uint32_t i = idx; i < N_ROWS_BUFFER * EXPERT_DIM_0; i += stride) {
        ref[i] = 0.f;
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
    for (uint32_t stage = 0; stage < MAX_PIPELINE_STAGES; stage++) {
        sb->stage_jobs_expected[stage].store(0u, cuda::memory_order_release);
        sb->stage_jobs_finished[stage].store(0u, cuda::memory_order_release);
    }
    sb->input = nullptr;
    sb->output = nullptr;
    ResetReservedSet(sb->reserved_set);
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
    sb->input = nullptr;
    sb->output = nullptr;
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

__device__ bool CheckJobDone(ScoreBoard* sb)
{
    return (sb->n_jobs_finished.load(cuda::memory_order_acquire) == sb->n_jobs_expected.load(cuda::memory_order_acquire)) &&
           (sb->in_use.load(cuda::memory_order_acquire) == 1) &&
           (sb->n_jobs_expected.load(cuda::memory_order_acquire) > 0) &&
           (check_all_zero(sb->active_workers, N_WORKERS_PER_DEVICE));
}

__device__ bool CheckJobDoneWithDebug(ScoreBoard* sb)
{
    uint32_t finished = sb->n_jobs_finished.load(cuda::memory_order_acquire);
    uint32_t expected = sb->n_jobs_expected.load(cuda::memory_order_acquire);
    uint32_t in_use_val = sb->in_use.load(cuda::memory_order_acquire);
    bool workers_zero = check_all_zero(sb->active_workers, N_WORKERS_PER_DEVICE);

    d_config.sbws->n_jobs_finished.store(finished, cuda::memory_order_relaxed);
    d_config.sbws->n_jobs_expected.store(expected, cuda::memory_order_relaxed);
    d_config.sbws->in_use.store(in_use_val, cuda::memory_order_relaxed);
    d_config.sbws->active_workers_sum.store(workers_zero ? 0u : 1u, cuda::memory_order_relaxed);

    bool result = (finished == expected) && (in_use_val == 1) && (expected > 0) && workers_zero;
    d_config.sbws->check_result.store(result ? 1u : 0u, cuda::memory_order_relaxed);

    return result;
}

__device__ bool IsStageTileDone(ScoreBoard* sb, uint32_t stage, uint32_t tile_id)
{
    uint32_t word = tile_id / 32u;
    uint32_t mask = 1u << (tile_id % 32u);
    return (sb->stage_tile_done[stage][word].load(cuda::memory_order_acquire) & mask) != 0u;
}

__device__ bool IsWaitingJobReady(ScoreBoard* sb, const Job& job)
{
    if (job.stage_idx == 0u) {
        return true;
    }

    const uint32_t prev_stage = (uint32_t)job.stage_idx - 1u;
    const StageDependency dep = sb->stage_snapshot[prev_stage].dep;
    const uint32_t row = job.output_row_beg / ROW_DIM_PER_BLOCK;
    const uint32_t col = job.output_col_beg / COL_DIM_PER_BLOCK;

    switch (dep) {
        case StageDependency::TileLocal:
            return IsStageTileDone(sb, prev_stage, job.job_id);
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

__device__ void PromoteReadyWaitingJobs(ScoreBoard* sb)
{
    JobWaitingList* wl = &sb->waiting_list;
    if (sb->in_use.load(cuda::memory_order_acquire) == 0 ||
        wl->count.load(cuda::memory_order_acquire) == 0) {
        return;
    }

    for (uint32_t slot = 0; slot < wl->capacity; slot++) {
        if (wl->slots[slot].ready.load(cuda::memory_order_acquire) != 1u) {
            continue;
        }
        Job job = wl->slots[slot].job;
        if (!IsWaitingJobReady(sb, job)) {
            continue;
        }
        uint32_t expected = 1u;
        if (!wl->slots[slot].ready.compare_exchange_strong(
                expected, 2u, cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
            continue;
        }

        uint32_t target = job.job_id % N_WORKERS_PER_DEVICE;
        // Short retry limit: if pq[target] is transiently full, back off and
        // continue scanning other slots rather than blocking the entire watcher.
        // Using OMNI_RETRY_LIMIT here would spin ~90 s on a single slot and
        // prevent promotion of all other ready jobs.
        const uint64_t PQ_ENQUEUE_RETRY = 1000000u;  // ~64 ms at 64 ns/retry
        if (try_enqueue_without_publish(job, PQ_ENQUEUE_RETRY, d_config.pq[target])) {
            wl->count.fetch_sub(1u, cuda::memory_order_release);
            wl->slots[slot].ready.store(0u, cuda::memory_order_release);
        } else {
            // pq[target] still full after ~64 ms — restore slot and skip it for now.
            // ScoreBoardWatcher will retry on the next outer-loop iteration.
            wl->slots[slot].ready.store(1u, cuda::memory_order_release);
        }
    }
}

__device__ void ScoreBoardWatcher()
{
    const ThreadLayout t = LinearThreadLayout();
    __shared__ bool do_cleaning;
    __shared__ ScoreBoard* this_sb;

    if (t.linear_id == 0) {
        d_config.sbws->status.store(SB_INITIATED, cuda::memory_order_release);
    }

    __syncthreads();

    while (ShouldRun()) {
        for (size_t i = 0; i < d_config.sb_size; i++) {
            if (t.linear_id == 0) {
                this_sb = d_config.sb[i];
                d_config.sbws->status.store(SB_IDLE, cuda::memory_order_release);
                d_config.sbws->scoreboard_id.store((uint32_t)i);
                PromoteReadyWaitingJobs(this_sb);
                for (uint32_t stage = 0; stage < this_sb->n_stages; stage++) {
                    if (this_sb->stage_jobs_expected[stage].load(cuda::memory_order_acquire) > 0 &&
                        this_sb->stage_jobs_finished[stage].load(cuda::memory_order_acquire) >=
                            this_sb->stage_jobs_expected[stage].load(cuda::memory_order_acquire)) {
                        this_sb->current_stage = stage;
                    }
                }
                do_cleaning = CheckJobDoneWithDebug(this_sb);
            }

            __syncthreads();

            if (do_cleaning) {
                if (t.linear_id == 0) {
                    bool program_path = (this_sb->output != nullptr &&
                                         this_sb->output->pc != INVALID_PC);
                    bool terminal_output = program_path &&
                                           this_sb->output->pool_id == POOL_TERMINAL;
                    this_sb->output->status.store(B_READY, cuda::memory_order_release);
                    if (program_path && this_sb->output->pool_id == POOL_WORK) {
                        this_sb->output->bound_sb = this_sb;
                    }
                    d_config.sbws->status.store(SB_WORKING, cuda::memory_order_release);
                    if (program_path) {
                        // Producer completion finalizes the §5.6.6 drop handshake: every
                        // B_DROPPED slab goes B_CLEANED, leaves the ledger, returns budget.
                        FinalizeDroppedReserved(this_sb);
                    }
                    if (program_path && terminal_output) {
                        ReleaseReservedSetToCleaned(this_sb, true);
                    }
                }
                __syncthreads();
                if (ShouldZeroCompletedInput(this_sb)) {
                    BufferCleaner(this_sb->input->matrix, t);
                }
                __syncthreads();
                if (t.linear_id == 0) {
                    bool program_path = (this_sb->output != nullptr &&
                                         this_sb->output->pc != INVALID_PC);
                    bool terminal_output = program_path &&
                                           this_sb->output->pool_id == POOL_TERMINAL;
                    if (!program_path) {
                        SubstrateReleaseToCleaned(this_sb->input);
                        ScoreBoardResetter(this_sb);
                    } else if (terminal_output) {
                        if (this_sb->input != nullptr && this_sb->input->pool_id == POOL_TERMINAL) {
                            SubstrateReleaseToCleaned(this_sb->input);
                        }
                        ScoreBoardResetter(this_sb);
                    } else {
                        if (this_sb->input != nullptr && this_sb->input->pool_id == POOL_TERMINAL) {
                            SubstrateReleaseToCleaned(this_sb->input);
                        } else if (this_sb->input != nullptr) {
                            this_sb->input->pc = INVALID_PC;
                            this_sb->input->status.store(B_INUSE, cuda::memory_order_release);
                            MarkReservedRole(this_sb, this_sb->input, ReservedRole::Spare, 0u);
                        }
                        // Step 3: the batch's ping-pong scratch is consumed — return every
                        // Scratch slab to an idle Spare for the next node / suffix drop.
                        ReleaseScratchToSpare(this_sb);
                        MarkReservedRole(this_sb, this_sb->output, ReservedRole::Source, 1u);
                        ScoreBoardParkBound(this_sb);
                    }
                    do_cleaning = false;
                    __threadfence();
                }
            }
            __syncthreads();
        }
        if (t.linear_id == 0) {
            d_config.sbws->heartbeat.fetch_add(1u);
        }
        __syncthreads();
        __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
    }
}
