#include "buffer_types.cuh"
#include "daemons.cuh"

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
    uint64_t max_cycle
)
{
    uint64_t start = clock64();
    uint64_t end = clock64();

    uint32_t buffer_idx = 0;

    while (true) {//(end - start < max_cycle) {
        T* this_buffer = buf[buffer_idx];

        if (this_buffer->status.load(cuda::memory_order_acquire) == old_status) {
            this_buffer->status.store(new_status, cuda::memory_order_release);
            return this_buffer;
        } else {
            // staled or filling, try to fetch a ready one
            buffer_idx = (buffer_idx + 1) % buf_size;
        }
        end = clock64();
    }
    return nullptr;
}

__device__ ScoreBoard* FetchScoreBoard(ScoreBoard* sb[], size_t sb_size, uint64_t max_cycle)
{
    uint64_t start = clock64();
    uint64_t end = clock64();

    uint32_t sb_idx = 0;
    while (end - start < max_cycle) {
        ScoreBoard* this_sb = sb[sb_idx];
        if (this_sb->in_use == 0) {
            return this_sb;
        }
        sb_idx = (sb_idx + 1) % sb_size;
        if (sb_idx == 0) {
            // every full query, wait a bit
            __nanosleep(64);
        }
        
        end = clock64();
    }

    return nullptr;
}

__device__ bool try_enqueue(JobQueue* jq, const Job& j, ScoreBoard* sb, uint64_t retry_limit)
{
	uint32_t head, tail;
    uint32_t n_retry = 0;
    while (true) { // (n_retry <= retry_limit) {
        head = jq->head.load(cuda::memory_order_acquire);
        tail = jq->tail.load(cuda::memory_order_acquire);
        if (tail - head >= jq->capacity) {
            n_retry++;
            __nanosleep(64);
            continue;
        } // queue full, keep spinning

        uint32_t slot = tail % jq->capacity;

        if (jq->tail.compare_exchange_strong(tail, tail + 1, 
            cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
            // reserved a slot
            while (jq->slots[slot].ready.load(cuda::memory_order_acquire) == 1) {
                // job not yet finished
                __nanosleep(16);
            }
            jq->slots[slot].job = j;
            jq->count.fetch_add(1u, cuda::memory_order_release);
            __threadfence();
            jq->slots[slot].ready.store(1u, cuda::memory_order_release);
            sb->n_jobs_published.fetch_add(1u, cuda::memory_order_release);
            return true;
        }
        n_retry++;
        // else repeat until the job is queued. 
    }
    return false;
}

__device__ uint32_t InitOutBuffer(TokenInBuffer* ti, TokenOutBuffer* to)
{
    // sync output info to input info
    int32_t epoch_id = ti->epoch_id;
    to->epoch_id = epoch_id;
    to->expert = ti->expert;
    to->token_col_n = EXPERT_DIM_1;
    to->token_row_n = ti->token_row_n;
    __threadfence();

    return epoch_id;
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
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag, 
    ScoreBoard* sb,
    DaemonStatus* ds,
    DaemonStatusFlags status,
    DaemonReturnCode code
)
{
    // set used sb in-use to false, if any
    if (sb != nullptr) {
        sb->in_use.store(0, cuda::memory_order_release);
    }
    (*stop_flag).store(1u, cuda::memory_order_release);
    ds->status.store(status, cuda::memory_order_release);
    ds->return_code.store(code, cuda::memory_order_release);
    __threadfence();
}

__device__ void JobIssuer(
    JobQueue** jqs, size_t n_workers,
    ScoreBoard* sb[], // should contain a bunch of scoreboards
    size_t sb_size,
    TokenInBuffer* ti[], // should contain 2 buffers for pingpong usage
    size_t ti_size,
    TokenOutBuffer* to[], // should also contain 2 buffers
    size_t to_size,
    DaemonStatus* ds,   // daemon self-report
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag, // stop with explicit CPU flag swapping
    uint64_t max_cycle, // about 1s // frequency is about 1.41GHz
    uint64_t retry_limit
)
{
    // thread0 does all the orchestration, and other threads just publish jobs in parallel for now
    // could add more functions to specific threads. 
    // initialize

    const ThreadLayout t = LinearThreadLayout();

    if (t.linear_id == 0) {
        ds->status.store(D_INITIALIZED, cuda::memory_order_release);
    }

    // Initialized is correctly representing all threads
    __syncthreads();

    // init shared memory spaces for block-wise shared info
    __shared__ TokenInBuffer* this_buffer_in;
    __shared__ TokenOutBuffer* this_buffer_out;
    __shared__ ScoreBoard* this_sb;
    __shared__ int32_t epoch_id;
    __shared__ bool b_exit;
    __shared__ uint32_t n_tiles_total;

    while ((*stop_flag).load(cuda::memory_order_acquire) == 0) {

        // at the moment, thread0 does orchestration
        // obtain ready buffer
        if (t.linear_id == 0) {
            b_exit = false;
            ds->status.store(D_FETCHING_INPUT_DATA, cuda::memory_order_release);
            // fetch ready in buffer
            this_buffer_in = FetchBuffer(ti, ti_size, B_READY, B_INUSE, max_cycle);
            // fetch available out buffer
            ds->status.store(D_FETCHING_OUTPUT_BUFFER, cuda::memory_order_release);
            this_buffer_out = FetchBuffer(to, to_size, B_CLEANED, B_FILLING, max_cycle);
            // obtain an empty scoreboard
            ds->status.store(D_FETCHING_SCOREBOARD, cuda::memory_order_release);
            this_sb = FetchScoreBoard(sb, sb_size, max_cycle);

            if (this_buffer_in == nullptr || this_buffer_out == nullptr) {
                // failed to get a ready buffer and timed out, quit
                Termination(stop_flag, this_sb, ds, D_ERROR, D_FAILED_TO_GET_BUFFER);
                b_exit = true;
            } else if (this_sb == nullptr) {
                Termination(stop_flag, this_sb, ds, D_ERROR, D_FAILED_TO_GET_SCOREBOARD);
                b_exit = true;
            } else {
                ds->status.store(D_READY_TO_ISSUE_JOBS, cuda::memory_order_release);
                // setup buffer out
                epoch_id = InitOutBuffer(this_buffer_in, this_buffer_out);
                // compute total number of tiles (ugly, do it for now)
                n_tiles_total = ComputeTotalTile(
                    this_buffer_out->token_row_n, this_buffer_out->token_col_n, ROW_DIM_PER_BLOCK, COL_DIM_PER_BLOCK);
                // setup scoreboard
                InitScoreboard(this_sb, epoch_id, this_buffer_in, this_buffer_out, n_tiles_total);
            }
        }

        // all threads must reach here
        __syncthreads();

        if (b_exit) {
            continue;
        }

        // got ready buffers, start to issue jobs to job queue
        if (t.linear_id == 0) {
            ds->status.store(D_ISSUING_JOBS, cuda::memory_order_release);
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
                j.job_id = idx;
                j.epoch_id = epoch_id;
                j.output = this_buffer_out->matrix;
                j.input = this_buffer_in->matrix;
                j.sb = this_sb;
                j.output_col_beg = tile.col_start;
                j.output_col_end = tile.col_end;
                j.output_row_beg = tile.row_start;
                j.output_row_end = tile.row_end;
                j.expert = this_buffer_out->expert;
                
                failed = !try_enqueue(jqs[idx % n_workers], j, this_sb, retry_limit);
                if (failed) {
                    printf("=== DAEMON ENQUEUE FAILURE ===\n");
                    printf("Failed at tile index: %u\n", idx);
                    printf("Total tiles expected: %u\n", n_tiles_total);
                    printf("Stripe width (blockDim.x): %u\n", t.stride);
                    JobQueue* dbg_jq = jqs[idx % n_workers];
                    printf("JobQueue[%u] capacity: %u\n", idx % n_workers, dbg_jq->capacity);
                    printf("JobQueue[%u] head: %u, tail: %u, count: %d\n",
                        idx % n_workers,
                        dbg_jq->head.load(cuda::memory_order_relaxed),
                        dbg_jq->tail.load(cuda::memory_order_relaxed),
                        dbg_jq->count.load(cuda::memory_order_relaxed));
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
                    Termination(stop_flag, this_sb, ds, D_ERROR, D_FAILED_TO_ENQUEUE_JOB);
                    b_exit = true;
                }
                break;
            }
        }
        
        __syncthreads();

        if (b_exit) {
            // computation failed, input data should not move, but output data should be marked staled
            if (t.linear_id == 0) {
                this_buffer_out->status.store(B_ERROR, cuda::memory_order_release);
                this_buffer_in->status.store(B_READY, cuda::memory_order_release);
            }
            // end job
            continue;
        }
        
        // all jobs pushed to JobQueue, mark input buffer as staled
        if (t.linear_id == 0) {
            this_buffer_in->status.store(B_STALED, cuda::memory_order_release);
            ds->heartbeat.fetch_add(1u, cuda::memory_order_relaxed);
            printf("n tiles (n jobs) expected: %u\n", n_tiles_total);
        }
        
        //start again
    }

    if (t.linear_id == 0) {
        if (ds->return_code.load(cuda::memory_order_acquire) == D_NULL) {
            // healthy Host return
            Termination(stop_flag, nullptr, ds, D_RETURNED, D_END_BY_HOST);
        }
    }
}

// another daemon to keep an eye on scoreboard and clean input buffer properly
__device__ void BufferCleaner(float* ref, ThreadLayout t)
{
    // this is good for now, need to switch to Host cudaMemset for better performance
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

__device__ bool CheckJobDoneWithDebug(ScoreBoard* sb, ScoreBoardWatcherStatus* sbws)
{
    uint32_t finished = sb->n_jobs_finished.load(cuda::memory_order_acquire);
    uint32_t expected = sb->n_jobs_expected.load(cuda::memory_order_acquire);
    uint32_t in_use_val = sb->in_use.load(cuda::memory_order_acquire);
    bool workers_zero = check_all_zero(sb->active_workers, N_WORKERS_PER_DEVICE);

    sbws->n_jobs_finished.store(finished, cuda::memory_order_relaxed);
    sbws->n_jobs_expected.store(expected, cuda::memory_order_relaxed);
    sbws->in_use.store(in_use_val, cuda::memory_order_relaxed);
    sbws->active_workers_sum.store(workers_zero ? 0u : 1u, cuda::memory_order_relaxed);
    
    bool result = (finished == expected) && (in_use_val == 1) && (expected > 0) && workers_zero;
    sbws->check_result.store(result ? 1u : 0u, cuda::memory_order_relaxed);
    
    return result;
}

// ---------------------------------------------------------------------------
// ReportBusyStatus daemon  (block 2 in omni_entry)
//
// Sliding-window algorithm:
//   • Maintains a 1-second window tracked by clock64().
//   • Every iteration it reads jq->count.
//   • If count == 0 at any point inside the window the queue is draining fine;
//     we record that we saw an empty queue and reset the window start.
//   • When a full window elapses without count ever being 0 the device is
//     saturated: write bsr->triggered=1 so the host BusyWatcher thread can
//     launch the whole system on the next device.
//   • After triggering (whether or not the host has acked) always open a new
//     window — we don't want to spam triggers.
//
// Thread coordination mirrors ScoreBoardWatcher:
//   thread 0  — drives all logic via __shared__ state
//   all 256t  — hit __syncthreads() each iteration to keep the block alive
//              and __nanosleep() together to reduce power draw while polling.
// ---------------------------------------------------------------------------
__device__ void ReportBusyStatus(
    JobQueue** jqs, size_t n_workers,
    BusyStatusReport* bsr,
    BusyWatcherStatus* bws,
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag,
    uint64_t timer_cycles
)
{
    const ThreadLayout t = LinearThreadLayout();

    __shared__ uint64_t window_start;
    __shared__ bool     saw_zero_in_window;

    if (t.linear_id == 0) {
        bws->status.store(BW_INITIATED, cuda::memory_order_release);
        window_start       = clock64();
        saw_zero_in_window = false;
    }
    __syncthreads();

    while ((*stop_flag).load(cuda::memory_order_acquire) == 0) {

        if (t.linear_id == 0) {
            bws->status.store(BW_MONITORING, cuda::memory_order_release);
            bws->heartbeat.fetch_add(1u, cuda::memory_order_relaxed);

            uint32_t count = 0;
            for (size_t i = 0; i < n_workers; i++) {
                count += jqs[i]->count.load(cuda::memory_order_acquire);
            }
            if (count == 0) {
                // Queue drained at least once — healthy; slide the window forward.
                saw_zero_in_window = true;
                window_start       = clock64();
            }

            uint64_t elapsed = clock64() - window_start;
            if (elapsed >= timer_cycles) {
                if (!saw_zero_in_window) {
                    // Full 1-s window without an empty queue → signal host.
                    bsr->triggered.store(1u, cuda::memory_order_release);
                    bws->status.store(BW_TRIGGERED, cuda::memory_order_release);
                    bws->n_triggered.fetch_add(1u, cuda::memory_order_relaxed);
                    __threadfence_system(); // ensure host sees the write
                }
                // Open a fresh window regardless of whether we triggered.
                window_start       = clock64();
                saw_zero_in_window = false;
            }
        }

        __syncthreads();
        __nanosleep(64); // same cadence as ScoreBoardWatcher
    }

    if (t.linear_id == 0) {
        bws->status.store(BW_RETURNED, cuda::memory_order_release);
    }
}

__device__ void ScoreBoardWatcher(
    ScoreBoard* sb[], // should contain a bunch of scoreboards  
    size_t sb_size,
    ScoreBoardWatcherStatus* sbws,
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag
)
{
    // iterate through all scoreboards
    const ThreadLayout t = LinearThreadLayout();
    __shared__ bool do_cleaning;
    __shared__ ScoreBoard* this_sb;

    if (t.linear_id == 0) {
        sbws->status.store(SB_INITIATED, cuda::memory_order_release);
    }
    
    while ((*stop_flag).load(cuda::memory_order_acquire) == 0) {
        for (int i = 0; i < sb_size; i++) {
            if (t.linear_id == 0){
                this_sb = sb[i];
                sbws->status.store(SB_IDLE, cuda::memory_order_release);
                sbws->scoreboard_id.store((uint32_t)i);
                do_cleaning = CheckJobDoneWithDebug(this_sb, sbws);
            }

            __syncthreads();

            if (do_cleaning) {
                if (t.linear_id == 0) {
                    this_sb->output->status.store(B_READY, cuda::memory_order_release);
                    sbws->status.store(SB_WORKING, cuda::memory_order_release);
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
            sbws->heartbeat.fetch_add(1u);
        }
        __syncthreads();
        __nanosleep(64);
    }
}
