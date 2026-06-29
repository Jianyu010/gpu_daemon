#include "buffer_types.cuh"
#include "scheduler_daemons.cuh"
#include "device_config.cuh"
#include "data_substrate.cuh"
#include "control_registry.cuh"

extern __constant__ DeviceConfig d_config;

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

__device__ void InitScoreboard(
    ScoreBoard* sb, int32_t epoch_id, DataBlock* input, DataBlock* output,
    const StageDirective* stages, uint32_t n_stages, uint32_t n_tiles_total,
    uint32_t tile_rows, uint32_t tile_cols)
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
    sb->n_jobs_expected.store(n_tiles_total * n_stages, cuda::memory_order_release);
    sb->n_jobs_published.store(0u, cuda::memory_order_release);
    sb->n_jobs_finished.store(0u, cuda::memory_order_release);
    for (uint32_t stage = 0; stage < MAX_PIPELINE_STAGES; stage++) {
        sb->stage_snapshot[stage] = (stage < n_stages) ? stages[stage] : StageDirective{};
        sb->stage_tile_rows[stage] = (stage < n_stages) ? tile_rows : 0u;
        sb->stage_tile_cols[stage] = (stage < n_stages) ? tile_cols : 0u;
        sb->stage_jobs_expected[stage].store((stage < n_stages) ? n_tiles_total : 0u, cuda::memory_order_release);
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
    __shared__ uint32_t n_tiles_total;
    __shared__ uint32_t n_pipeline_stages;
    __shared__ uint32_t tile_rows;
    __shared__ uint32_t tile_cols;
    __shared__ uint32_t input_buf_cursor;
    __shared__ PipelineSnapshot pipeline_snapshot;
    __shared__ bool has_pipeline_snapshot;

    if (t.linear_id == 0) {
        d_config.ds->status.store(D_INITIALIZED, cuda::memory_order_release);
        input_buf_cursor = 0;
    }

    __syncthreads();

    while (ShouldRun()) {

        if (t.linear_id == 0) {
            b_exit = false;
            d_config.ds->status.store(D_FETCHING_INPUT_DATA, cuda::memory_order_release);
            this_buffer_in = FetchBuffer(d_config.term_in, d_config.term_in_size, B_READY, B_INUSE, &input_buf_cursor);
            d_config.ds->status.store(D_FETCHING_OUTPUT_BUFFER, cuda::memory_order_release);
            this_buffer_out = FetchBuffer(d_config.term_out, d_config.term_out_size, B_CLEANED, B_FILLING, nullptr);

            if (this_buffer_in == nullptr || this_buffer_out == nullptr) {
                Termination(nullptr, D_ERROR, D_FAILED_TO_GET_BUFFER);
                b_exit = true;
            } else {
                // Step 2 — admission credit (§3d / §5.3): take one credit per admitted stage-0 source.
                // The check is `prev > 0` (credits is uint32_t: fetch_sub returns the PREVIOUS value,
                // always >= 0 for unsigned, so >= 0 would never back off and would underflow). Sized so
                // K_MAX_STUB == N_TERMINAL >= pool ⇒ never blocks here; the per-pool budget (real
                // backpressure) is Step-3 M2. SBW returns the credit on batch-complete.
                if (d_config.credits != nullptr) {
                    uint32_t prev = d_config.credits->fetch_sub(1u, cuda::memory_order_acq_rel);
                    if (prev == 0u) {
                        d_config.credits->fetch_add(1u, cuda::memory_order_acq_rel);  // undo underflow
                    }
                }
                d_config.ds->status.store(D_READY_TO_ISSUE_JOBS, cuda::memory_order_release);
                epoch_id = InitOutBuffer(this_buffer_in, this_buffer_out);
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
                // Step 2 — program output-PC stamp. When a program is loaded and the source carries a
                // valid pc, resolve program[pc] and stamp the sink with the resolved output pc (+ cached
                // node_kind/layer_idx) BEFORE B_READY. DefaultNext policy: pc_out = next_pc; a TERMINAL
                // step stamps its own pc (the result is not re-queued). This is additive — program ==
                // nullptr (Legacy) leaves the sink unstamped (pc stays INVALID_PC). The full per-step
                // re-entry circulation + Mode T/L drain is the execution refinement (DESIGN §5.2/§5.3).
                {
                    Step prog_step;
                    if (d_config.program != nullptr &&
                        this_buffer_in->pc != INVALID_PC &&
                        ReadProgramStep(this_buffer_in->pc, prog_step)) {
                        uint32_t pc_out = (prog_step.flags & STEP_FLAG_TERMINAL)
                                              ? this_buffer_in->pc
                                              : prog_step.next_pc;
                        StampOutputPc(this_buffer_out, pc_out);
                    }
                }
                d_config.ds->status.store(D_FETCHING_SCOREBOARD, cuda::memory_order_release);
                this_sb = FetchScoreBoardForPipeline(n_pipeline_stages);
                n_tiles_total = ComputeTotalTile(
                    this_buffer_out->token_row_n, this_buffer_out->token_col_n, ROW_DIM_PER_BLOCK, COL_DIM_PER_BLOCK);
                tile_rows = (this_buffer_out->token_row_n + ROW_DIM_PER_BLOCK - 1) / ROW_DIM_PER_BLOCK;
                tile_cols = (this_buffer_out->token_col_n + COL_DIM_PER_BLOCK - 1) / COL_DIM_PER_BLOCK;
                if (this_sb == nullptr) {
                    Termination(this_sb, D_ERROR, D_FAILED_TO_GET_SCOREBOARD);
                    b_exit = true;
                } else {
                    InitScoreboard(this_sb, epoch_id, this_buffer_in, this_buffer_out,
                                   pipeline_snapshot.stages, n_pipeline_stages,
                                   n_tiles_total, tile_rows, tile_cols);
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
            for (int base = 0; base < n_tiles_total; base += t.stride) {
                uint32_t idx = t.linear_id + base;
                int failed = 0;
                if (idx < n_tiles_total) {
                    (void) JobDecoder(this_buffer_out->token_row_n,
                                        this_buffer_out->token_col_n,
                                        COL_DIM_PER_BLOCK,
                                        ROW_DIM_PER_BLOCK,
                                        idx,
                                        tile,
                                        n_tiles_total);
                    Job j{};
                    j.job_id        = idx;
                    j.epoch_id      = epoch_id;
                    j.sb            = this_sb;
                    j.expert        = this_buffer_out->expert_id;
                    j.func_type     = pipeline_snapshot.stages[stage].func;
                    j.directive_type = pipeline_snapshot.stages[stage].directive;
                    j.accumulate    = 0u;
                    j.stage_idx     = (uint8_t)stage;

                    // Step-1: legacy inter-stage scratch is carved from the HBM work pool
                    // (was the ibuf ring). Per-SOP block-set claim arrives in Step 3.
                    if (stage == 0) {
                        j.input = this_buffer_in->matrix;
                    } else {
                        j.input = d_config.work_pool[(stage - 1u) % d_config.work_pool_size]->matrix;
                    }
                    if (stage + 1u == n_pipeline_stages) {
                        j.output = this_buffer_out->matrix;
                    } else {
                        j.output = d_config.work_pool[stage % d_config.work_pool_size]->matrix;
                    }
                    ControlDispatch(j.directive_type, tile, j);

                    uint32_t tgt = idx % N_WORKERS_PER_DEVICE;
                    failed = (stage == 0)
                        ? !try_enqueue(j, this_sb, d_config.rt_cfg->omni_retry_limit, d_config.jq[tgt])
                        : !try_enqueue_waiting(j, this_sb, d_config.rt_cfg->omni_retry_limit);
                if (failed) {
                    printf("=== DAEMON ENQUEUE FAILURE ===\n");
                    printf("Failed at stage/tile: %u/%u\n", stage, idx);
                    printf("Total tiles expected: %u\n", n_tiles_total);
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
                    printf("n tiles (n jobs) expected: %u\n", n_tiles_total);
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
                this_buffer_out->status.store(B_ERROR, cuda::memory_order_release);
                this_buffer_in->status.store(B_READY, cuda::memory_order_release);
            }
            continue;
        }

        if (t.linear_id == 0) {
            this_buffer_in->status.store(B_STALED, cuda::memory_order_release);
            d_config.ds->heartbeat.fetch_add(1u, cuda::memory_order_relaxed);
            printf("n tiles (n jobs) expected: %u\n", n_tiles_total);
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
    sb->in_use.store(0, cuda::memory_order_release);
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
                    this_sb->output->status.store(B_READY, cuda::memory_order_release);
                    d_config.sbws->status.store(SB_WORKING, cuda::memory_order_release);
                }
                __syncthreads();
                BufferCleaner(this_sb->input->matrix, t);
                __syncthreads();
                if (t.linear_id == 0) {
                    SubstrateReleaseToCleaned(this_sb->input);
                    // Step 2 — return the admission credit taken at stage-0 admit (§5.3).
                    if (d_config.credits != nullptr) {
                        d_config.credits->fetch_add(1u, cuda::memory_order_acq_rel);
                    }
                    ScoreBoardResetter(this_sb);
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
