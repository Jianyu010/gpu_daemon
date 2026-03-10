#ifndef AUXILIARY_H
#define AUXILIARY_H

#include "buffer_types.cuh"

struct ThreadLayout {
    uint32_t linear_id;
    uint32_t x, y;
    uint32_t stride;
};

enum WorkerStatusFlags {
    W_NOT_INITIATED,
    W_INITIALIZED,
    W_FETCHING_JOB,
    W_JOB_FETCHED,
    W_JOB_DONE,
    W_RETURNED,
    W_ERROR
};

enum WorkerReturnCode {
    W_NULL,
    W_END_BY_STOP_FLAG,
    W_FAILED_TO_FINISH_A_JOB
};

struct WorkerStatus {
    cuda::atomic<WorkerStatusFlags, cuda::thread_scope_device> status{W_NOT_INITIATED};
    cuda::atomic<WorkerReturnCode, cuda::thread_scope_device> return_code{W_NULL};
    cuda::atomic<uint64_t, cuda::thread_scope_device> heartbeat{0};
};

struct WorkerStatusBoard {
    WorkerStatus ws[N_WORKERS_PER_DEVICE];

    __host__ __device__ WorkerStatus& operator[](uint32_t id) {
        return ws[id];
    }

    __host__ __device__ const WorkerStatus& operator[](uint32_t id) const {
        return ws[id];
    }

    __host__ __device__ uint32_t count_running() const {
        uint32_t count = 0;
        for (int i = 0; i < N_WORKERS_PER_DEVICE; i++) {
            if (ws[i].status.load(cuda::memory_order_relaxed) == W_JOB_FETCHED) {
                count++;
            }
        }
        return count;
    }
};

struct Tile {
    uint32_t row_start;
    uint32_t col_start;
    uint32_t row_end;
    uint32_t col_end;
};

enum DaemonStatusFlags {
    D_NOT_INITIATED,
    D_INITIALIZED,
    D_FETCHING_INPUT_DATA,
    D_FETCHING_OUTPUT_BUFFER,
    D_FETCHING_SCOREBOARD,
    D_READY_TO_ISSUE_JOBS,
    D_ISSUING_JOBS,
    D_JOBS_ISSUED,
    D_JOBS_DONE,
    D_RETURNED,
    D_ERROR
};

enum DaemonReturnCode {
    D_NULL,
    D_END_BY_HOST,
    D_FAILED_TO_GET_BUFFER,
    D_FAILED_TO_ENQUEUE_JOB,
    D_FAILED_TO_GET_SCOREBOARD
};

struct DaemonStatus {
    cuda::atomic<DaemonStatusFlags, cuda::thread_scope_block> status{D_NOT_INITIATED};
    cuda::atomic<DaemonReturnCode, cuda::thread_scope_block> return_code{D_NULL};
    cuda::atomic<uint64_t, cuda::thread_scope_block> heartbeat{0};
};

enum ScoreBoardWatcherFlags {
    SB_NOT_INITIATED,
    SB_INITIATED,
    SB_WORKING,
    SB_IDLE
};

struct ScoreBoardWatcherStatus {
    cuda::atomic<ScoreBoardWatcherFlags, cuda::thread_scope_block> status{SB_NOT_INITIATED};
    cuda::atomic<uint64_t, cuda::thread_scope_block> heartbeat{0};
    cuda::atomic<uint32_t, cuda::thread_scope_block> scoreboard_id{0};

    cuda::atomic<uint32_t, cuda::thread_scope_block> n_jobs_finished{0};
    cuda::atomic<uint32_t, cuda::thread_scope_block> n_jobs_expected{0};
    cuda::atomic<uint32_t, cuda::thread_scope_block> in_use{0};
    cuda::atomic<uint32_t, cuda::thread_scope_block> active_workers_sum{0};
    cuda::atomic<uint32_t, cuda::thread_scope_block> check_result{0};
};

// Status flags for the ReportBusyStatus device daemon (block 2 in omni_entry).
// Mirrors ScoreBoardWatcherFlags in structure and purpose.
enum BusyWatcherFlags {
    BW_NOT_INITIATED,
    BW_INITIATED,
    BW_MONITORING,  // actively polling JobQueue count each iteration
    BW_TRIGGERED,   // busy detected: set flag to host, reset window
    BW_RETURNED
};

struct BusyWatcherStatus {
    cuda::atomic<BusyWatcherFlags, cuda::thread_scope_block> status{BW_NOT_INITIATED};
    cuda::atomic<uint64_t, cuda::thread_scope_block> heartbeat{0};
    cuda::atomic<uint32_t, cuda::thread_scope_block> n_triggered{0}; // cumulative trigger count
};

__device__ __host__ const char* BufferStatusToString(BufferStatus status);

const char* WorkerStatusFlagsToString(WorkerStatusFlags status);

const char* WorkerReturnCodeToString(WorkerReturnCode code);

const char* DaemonStatusFlagsToString(DaemonStatusFlags status);

const char* DaemonReturnCodeToString(DaemonReturnCode code);

const char* ScoreBoardWatcherStatusFlagsToString(ScoreBoardWatcherFlags status);

const char* BusyWatcherFlagsToString(BusyWatcherFlags status);

__device__ ThreadLayout LinearThreadLayout();

#endif
