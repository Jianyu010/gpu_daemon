#include "buffer_types.cuh"
#include "scheduler_daemons.cuh"
#include "device_config.cuh"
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

    while (true) {
        T* this_buffer = buf[buffer_idx];

        if (this_buffer->status.load(cuda::memory_order_acquire) == old_status) {
            this_buffer->status.store(new_status, cuda::memory_order_release);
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
    while (true) {
        ScoreBoard* this_sb = d_config.sb[sb_idx];
        if (this_sb->in_use == 0) {
            return this_sb;
        }
        sb_idx = (sb_idx + 1) % d_config.sb_size;
        if (sb_idx == 0) {
            __nanosleep(NANOSLEEP_POLL_DELAY_NS);
        }
    }
    return nullptr;
}

__device__ bool try_enqueue(const Job& j, ScoreBoard* sb, uint64_t retry_limit, JobQueue* jq)
{
	uint32_t head, tail;
    uint32_t n_retry = 0;
    while (true) {
        head = jq->head.load(cuda::memory_order_acquire);
        tail = jq->tail.load(cuda::memory_order_acquire);
        if (tail - head >= jq->capacity) {
            n_retry++;
            __nanosleep(NANOSLEEP_POLL_DELAY_NS);
            continue;
        }

        uint32_t slot = tail % jq->capacity;

        if (jq->tail.compare_exchange_strong(tail, tail + 1,
            cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
            while (jq->slots[slot].ready.load(cuda::memory_order_acquire) == 1) {
                __nanosleep(NANOSLEEP_SLOT_WAIT_NS);
            }
            jq->slots[slot].job = j;
            jq->count.fetch_add(1u, cuda::memory_order_release);
            __threadfence();
            jq->slots[slot].ready.store(1u, cuda::memory_order_release);
            sb->n_jobs_published.fetch_add(1u, cuda::memory_order_release);
            return true;
        }
        n_retry++;
    }
    return false;
}

__device__ uint32_t InitOutBuffer(TokenInBuffer* ti, TokenOutBuffer* to)
{
    int32_t epoch_id = ti->epoch_id;
    to->epoch_id       = epoch_id;
    to->expert         = ti->expert;
    to->token_col_n    = EXPERT_DIM_1;
    to->token_row_n    = ti->token_row_n;
    to->func_type      = ti->func_type;
    to->directive_type = ti->directive_type;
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
            __nanosleep(NANOSLEEP_SLOT_WAIT_NS);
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

__device__ void InitScoreboard(
    ScoreBoard* sb, int32_t epoch_id, TokenInBuffer* input, TokenOutBuffer* output, uint32_t n_jobs_expected)
{
    sb->epoch_id = epoch_id;
    sb->in_use.store(1, cuda::memory_order_release);
    sb->input = input;
    sb->output = output;
    sb->n_jobs_expected.store(n_jobs_expected, cuda::memory_order_release);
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

    __shared__ TokenInBuffer* this_buffer_in;
    __shared__ TokenOutBuffer* this_buffer_out;
    __shared__ ScoreBoard* this_sb;
    __shared__ int32_t epoch_id;
    __shared__ bool b_exit;
    __shared__ uint32_t n_tiles_total;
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
            this_buffer_in = FetchBuffer(d_config.ti, d_config.ti_size, B_READY, B_INUSE, &input_buf_cursor);
            d_config.ds->status.store(D_FETCHING_OUTPUT_BUFFER, cuda::memory_order_release);
            this_buffer_out = FetchBuffer(d_config.to, d_config.to_size, B_CLEANED, B_FILLING, nullptr);
            d_config.ds->status.store(D_FETCHING_SCOREBOARD, cuda::memory_order_release);
            this_sb = FetchScoreBoard();

            if (this_buffer_in == nullptr || this_buffer_out == nullptr) {
                Termination(this_sb, D_ERROR, D_FAILED_TO_GET_BUFFER);
                b_exit = true;
            } else if (this_sb == nullptr) {
                Termination(this_sb, D_ERROR, D_FAILED_TO_GET_SCOREBOARD);
                b_exit = true;
            } else {
                d_config.ds->status.store(D_READY_TO_ISSUE_JOBS, cuda::memory_order_release);
                epoch_id = InitOutBuffer(this_buffer_in, this_buffer_out);
                has_pipeline_snapshot = ReadPipelineSnapshot(pipeline_snapshot);
                if (has_pipeline_snapshot) {
                    this_buffer_out->func_type = pipeline_snapshot.stages[0].func;
                    this_buffer_out->directive_type = pipeline_snapshot.stages[0].directive;
                }
                n_tiles_total = ComputeTotalTile(
                    this_buffer_out->token_row_n, this_buffer_out->token_col_n, ROW_DIM_PER_BLOCK, COL_DIM_PER_BLOCK);
                InitScoreboard(this_sb, epoch_id, this_buffer_in, this_buffer_out, n_tiles_total);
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
                j.output        = this_buffer_out->matrix;
                j.input         = this_buffer_in->matrix;
                j.sb            = this_sb;
                j.expert        = this_buffer_out->expert;
                // Phase 3B: single-stage only — always stages[0].
                // Phase 3C (Task 11) replaces this with a multi-stage loop:
                // each stage issues its own job set with its own func/directive/dep,
                // and ScoreBoardWatcher unblocks stage-k jobs using per-tile readiness
                // bitmaps once the required StageDirective.dep condition is satisfied.
                j.func_type     = has_pipeline_snapshot
                    ? pipeline_snapshot.stages[0].func
                    : this_buffer_out->func_type;
                j.directive_type = has_pipeline_snapshot
                    ? pipeline_snapshot.stages[0].directive
                    : this_buffer_out->directive_type;
                // accumulate=0: plain store. accumulate=1 is for cross-worker output
                // contribution under TP/EP (each worker P2P-writes a partial result
                // into a shared output buffer via atomicAdd). Not used in Phase 3;
                // JobIssuer sets this per-stage when multi-device TP/EP routing is active.
                j.accumulate    = 0u;
                // stage_idx=0: single-stage path. Phase 3C multi-stage loop will set
                // the correct stage index for each pre-enqueued job set.
                j.stage_idx     = 0u;
                ControlDispatch(j.directive_type, tile, j);

                uint32_t tgt = idx % N_WORKERS_PER_DEVICE;
                failed = !try_enqueue(j, this_sb, OMNI_RETRY_LIMIT, d_config.jq[tgt]);
                if (failed) {
                    printf("=== DAEMON ENQUEUE FAILURE ===\n");
                    printf("Failed at tile index: %u\n", idx);
                    printf("Total tiles expected: %u\n", n_tiles_total);
                    printf("Stripe width (blockDim.x): %u\n", t.stride);
                    printf("JobQueue[%u] capacity: %u\n", tgt, d_config.jq[tgt]->capacity);
                    printf("JobQueue[%u] head: %u, tail: %u, count: %d\n", tgt,
                        d_config.jq[tgt]->head.load(cuda::memory_order_relaxed),
                        d_config.jq[tgt]->tail.load(cuda::memory_order_relaxed),
                        d_config.jq[tgt]->count.load(cuda::memory_order_relaxed));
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

__device__ void ScoreBoardWatcher()
{
    const ThreadLayout t = LinearThreadLayout();
    __shared__ bool do_cleaning;
    __shared__ ScoreBoard* this_sb;

    if (t.linear_id == 0) {
        d_config.sbws->status.store(SB_INITIATED, cuda::memory_order_release);
    }

    while (ShouldRun()) {
        for (size_t i = 0; i < d_config.sb_size; i++) {
            if (t.linear_id == 0) {
                this_sb = d_config.sb[i];
                d_config.sbws->status.store(SB_IDLE, cuda::memory_order_release);
                d_config.sbws->scoreboard_id.store((uint32_t)i);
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
                    this_sb->input->status.store(B_CLEANED, cuda::memory_order_release);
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
        __nanosleep(NANOSLEEP_POLL_DELAY_NS);
    }
}
