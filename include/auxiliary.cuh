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
    D_FAILED_TO_GET_SCOREBOARD,
    D_SOP_NOT_AVAILABLE,        // Step 3: program node_kind has no registered SOP (error, not fallback)
    D_SOP_UNSUPPORTED           // Step 3: SOP declares capability reserved beyond the 5a slice
};

struct DaemonStatus {
    cuda::atomic<DaemonStatusFlags, cuda::thread_scope_device> status{D_NOT_INITIATED};
    cuda::atomic<DaemonReturnCode, cuda::thread_scope_device> return_code{D_NULL};
    cuda::atomic<uint64_t, cuda::thread_scope_device> heartbeat{0};
};

enum ScoreBoardWatcherFlags {
    SB_NOT_INITIATED,
    SB_INITIATED,
    SB_WORKING,
    SB_IDLE
};

struct ScoreBoardWatcherStatus {
    cuda::atomic<ScoreBoardWatcherFlags, cuda::thread_scope_device> status{SB_NOT_INITIATED};
    cuda::atomic<uint64_t, cuda::thread_scope_device> heartbeat{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> scoreboard_id{0};

    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_finished{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_expected{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> in_use{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> active_workers_sum{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> check_result{0};
};

__device__ __host__ const char* BufferStatusToString(BufferStatus status);

const char* WorkerStatusFlagsToString(WorkerStatusFlags status);

const char* WorkerReturnCodeToString(WorkerReturnCode code);

const char* DaemonStatusFlagsToString(DaemonStatusFlags status);

const char* DaemonReturnCodeToString(DaemonReturnCode code);

const char* ScoreBoardWatcherStatusFlagsToString(ScoreBoardWatcherFlags status);

__device__ ThreadLayout LinearThreadLayout();

// Returns true while the persistent kernel should keep running.
// Centralises the stop-flag load so the expression is not duplicated
// in every daemon and worker loop.
__device__ bool ShouldRun();

// Issue #122 latency probe: device-global monotonic nanosecond clock.
// %globaltimer is a single clock domain across all SMs on Ada/Hopper, so a
// timestamp from the JobIssuer CTA is directly comparable to one from the
// SBW CTA — unlike clock64(), which is per-SM and cannot cross CTAs.
// Used only inside TAPID_TEST_PIPELINE_TRACE builds; emits no code otherwise.
__device__ __forceinline__ uint64_t TapidGlobalClockNs()
{
    uint64_t t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Issue #122 latency probe: per-SM cycle counter.
// clock64() is per-SM and only advances while THIS CTA's threads are actually
// executing on the SM. Comparing its delta against TapidGlobalClockNs's delta
// over the same interval tells us what fraction of wall time the CTA was
// scheduled. If clock64 advances ~1.5 ticks per ns of wall (1.5 GHz SM clock),
// the CTA was running flat-out; if it advances ~0 ticks, the CTA was
// descheduled by the GPU's CTA scheduler (e.g., pushed out by 100 spinning
// worker CTAs competing for the same SMs).
__device__ __forceinline__ uint64_t TapidSmClock()
{
    return clock64();
}

#endif
