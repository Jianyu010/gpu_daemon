#ifndef BUFFER_TYPES_CUH
#define BUFFER_TYPES_CUH

#include <cstdint>
#include <cuda/atomic>

static const size_t N_DEVICES = 2;

// dummy expert dimensions
static const size_t EXPERT_DIM_0 = 8192;
static const size_t EXPERT_DIM_1 = EXPERT_DIM_0;
static const size_t N_LOCAL_EXPERT_PER_DEVICE = 32;
static const size_t MATRIX_BYTES = sizeof(float) * EXPERT_DIM_0 * EXPERT_DIM_1;
static const size_t TOTAL_NUM_EXPERT = N_DEVICES * N_LOCAL_EXPERT_PER_DEVICE; // total number of experts across 

// worker dimensions. All workers are just GEMM machines
static const size_t N_WORKERS_PER_DEVICE = 100; // each worker occupies a block. Being conservative here
static const size_t N_THREADS_PER_WORKER = 256; // 16 x 16
static const size_t ROW_DIM_PER_BLOCK = 128;
static const size_t COL_DIM_PER_BLOCK = 128;
static const size_t ROW_DIM_PER_THREAD = 8;
static const size_t COL_DIM_PER_THREAD = 8;

static const size_t N_MAX_SWAP_EXPERT = 8;
static const size_t JOBQUEUE_CAPACITY = 2048;

static const size_t N_ROWS_BUFFER = 8192; // max number of columns per buffer allowed for token block
static const size_t BUFFER_SIZE = sizeof(float) * N_ROWS_BUFFER * EXPERT_DIM_0;
static const size_t N_MAX_TILE = N_ROWS_BUFFER / ROW_DIM_PER_BLOCK * EXPERT_DIM_0 / COL_DIM_PER_BLOCK;

// token buffer setups
static const size_t N_TOKEN_BUFFER = 2; // make sure to set in pairs: one for incoming, one for outgoing
static const size_t N_SCORE_BOARD = N_TOKEN_BUFFER; // each score board corresponds to one token buffer

// help config
static const size_t MAX_HELP_BLOCK_DURATION = 1000 * 1000; // 1ms

enum BufferStatus {
    B_READY, // data ready to be used
    B_INUSE, // read-only access happening to this buffer
    B_FILLING, // write-only access happening to this buffer
    B_STALED, // data used, but not necessarily safe to remove
    B_CLEANED, // buffer zeroed out, safe to write new data in
    B_ERROR // specifically for output buffer to be cleaned
};

// let's just assume it is fully loaded beforehand. Status could wait
struct TokenInBuffer {
    float* matrix;
    int32_t epoch_id; // which layer this data is at
    uint32_t expert; // which expert this block of data is to. For now let's just say it is assigned when received by this GEMM device
    uint32_t token_row_n; // would be fixed buffer region, the hidden dimension. 
    uint32_t token_col_n; // would be fixed buffer region, pre-allocated buffer size
    cuda::atomic<BufferStatus, cuda::thread_scope_system> status{B_STALED};
};

struct TokenOutBuffer {
    float* matrix;
    int32_t epoch_id; // which layer this data is at
    uint32_t expert; // which expert this block of data is to
    uint32_t token_row_n; // would be fixed buffer region, the hidden dimension. 
    uint32_t token_col_n; // would be fixed buffer region, pre-allocated buffer size
    cuda::atomic<BufferStatus, cuda::thread_scope_system> status{B_STALED};
};

struct ExpertMapLocal {
    float* matrices;
    uint32_t ids[N_LOCAL_EXPERT_PER_DEVICE];
    uint32_t offsets[N_LOCAL_EXPERT_PER_DEVICE];
};

// enum ExpertStatusSwap {
//     SE_READY;
//     SE_STALED;
//     SE_MIGRATING;
// };

// struct ExpertMapSwap {
//     float* matrices;
//     uint32_t ids[N_MAX_SWAP_EXPERT] = -1;
//     uint32_t offsets[N_MAX_SWAP_EXPERT] = -1;
//     uint32_t status[N_MAX_SWAP_EXPERT] = SE_STALED;
// };

struct ScoreBoard {
    int32_t epoch_id;
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_expected{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_published{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_finished{0};
    TokenInBuffer* input; // to be cleaned when jobs are all finished
    TokenOutBuffer* output; // to be used in ScoreBoardWatcher
    volatile uint32_t active_workers[N_WORKERS_PER_DEVICE]; // bit map for workers working on this job
    cuda::atomic<uint32_t, cuda::thread_scope_device> in_use;
};

struct Job {
    uint32_t job_id;
    int32_t epoch_id;

    // tiling info. computing the tile of COL_DIM X ROW_DIM starting at input beg at the output matrix
    // marked as logical locations. Need to convert to offsets by each worker
    uint32_t output_row_beg;
    uint32_t output_col_beg;
    uint32_t output_row_end;
    uint32_t output_col_end;

    uint32_t expert;
    const float* input; // head pointer. At the moment the offsets need to be computed by each worker
    float* output; // head pointer
    ScoreBoard* sb; // scoreboard of this job
};

struct Slot {
    Job job;
    cuda::atomic<uint32_t, cuda::thread_scope_device> ready{0};
};

struct JobQueue {
    Slot slots[JOBQUEUE_CAPACITY];
    uint32_t capacity;
    cuda::atomic<uint32_t, cuda::thread_scope_device> head{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> tail{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> count{0};
};

// IPC flag written by the device ReportBusyStatus daemon, read by the host BusyWatcher thread.
// Allocated as pinned mapped memory so both sides can access it directly.
struct BusyStatusReport {
    // Device sets triggered=1 after a full timer window with count never hitting 0.
    // Host resets to 0 after handling (launching next device).
    cuda::atomic<uint32_t, cuda::thread_scope_system> triggered{0};
};

// mailbox communication on one device, among host, daemons and workers
// struct Mailbox_Local {
//     JobQueue* jq;
//     ScoreBoard* sb;
// };

// mailbox that needs to be synced across devices
// struct Mailbox_Global {
//     // device_busy_status: 0 for idle, 1 for busy, 2 for saturated
//     // no need to be atomic as each device will only modify its own bit -- no conflicts
//     volatile uint32_t device_busy_status[N_DEVICES];
//     // help_provided: all devices could help all devices, marked by a bit map. 
//     volatile uint32_t help_provided[N_DEVICES][N_DEVICES];
//     // recent_help: whether a recent help is provided. If 1, then no devices provides help
//     volatile uint32_t recent_help = 0;
//     // recent_help_duration: max duration for recent_help to stay on 1. Will revert to 0 once this time is passed.
//     uint32_t recent_help_duration = MAX_HELP_BLOCK_DURATION; 
// }

#endif
