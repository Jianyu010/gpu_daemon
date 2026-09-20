#ifndef AUXILIARY_H
#define AUXILIARY_H

#include "buffer_types.cuh"
#include "tools/thread_layout.cuh"
#include "tools/tile_staging.cuh"
#include "tools/device_clock.cuh"

// ---------------------------------------------------------------------------
// Idle-poll backoff (issues #130, #134).
//
// CTA-LOCAL STATE ONLY. The current delay lives in a register on the polling CTA; there
// is no HBM cell, no atomic, and no cross-CTA coupling -- adding shared state to fix a
// memory-traffic problem would defeat the point.
//
// Contract: hold one PollBackoff per polling loop. Sleep through PollBackoffSleep when the
// round was IDLE; call PollBackoffReset the moment the round saw activity. Base and ceiling
// are read from RuntimeConfig at the call site so the knob stays runtime-tunable (and so
// this stays a pure function testable on the host).
//
// APPLIES TO IDLE POLLS ONLY (#134). A wait for a specific already-committed event -- a
// claimed slot being published, a seqlock leaving its odd version, a host-signal
// completion, a drain ack -- resolves in ns to us, and a 1 ms sleep there would be three
// to four orders of magnitude longer than the event. Those sites keep their flat delay;
// do not "finish the job" by extending backoff into them.
//
// PollBackoffNext is the whole policy, kept separate from __nanosleep so the arithmetic --
// saturation at the ceiling, the disable case, and the multiply overflow -- is checked by
// the pipeline Gate A host cases rather than only on a GPU.
// ---------------------------------------------------------------------------
struct PollBackoff {
    uint32_t delay_ns;
};

// Next delay after an idle round. max_ns <= base_ns disables backoff (the A/B control).
// SATURATES: once current_ns reaches max_ns it stays there for every subsequent idle round.
__host__ __device__ inline uint32_t PollBackoffNext(
    uint32_t current_ns, uint32_t base_ns, uint32_t max_ns, uint32_t growth)
{
    if (max_ns <= base_ns || growth <= 1u) return base_ns;
    if (current_ns < base_ns) return base_ns;
    if (current_ns >= max_ns) return max_ns;   // saturated: never grows past the ceiling
    const uint32_t next = current_ns * growth;
    // Overflow check must come first: a wrapped product can land below max_ns and would
    // otherwise be accepted as a legitimate -- and much shorter -- delay.
    if (next / growth != current_ns || next > max_ns) return max_ns;
    return next;
}

__host__ __device__ inline PollBackoff MakePollBackoff(uint32_t base_ns)
{
    return PollBackoff{base_ns};
}

__host__ __device__ inline void PollBackoffReset(PollBackoff& b, uint32_t base_ns)
{
    b.delay_ns = base_ns;
}

// Sleep one poll interval and update the delay for the next one.
//
// `idle_round` is the whole policy input: true means this CTA swept its entire work source
// and found nothing, false means it saw activity. An active round resets to base BEFORE
// sleeping and does not grow, so a CTA that is merely losing races stays at the tight
// cadence instead of drifting upward. An idle round sleeps the current delay and only then
// grows -- sleeping before growing means the FIRST idle round still waits only base_ns, so
// a CTA that misses by a hair is not punished.
//
// Not guarded by __CUDA_ARCH__: nvcc still parses __device__ bodies during the host pass,
// so a guarded definition would leave the call sites undeclared there.
__device__ inline void PollBackoffSleep(
    PollBackoff& b, bool idle_round,
    uint32_t base_ns, uint32_t max_ns, uint32_t growth)
{
    if (!idle_round) b.delay_ns = base_ns;
    __nanosleep(b.delay_ns);
    if (idle_round) {
        b.delay_ns = PollBackoffNext(b.delay_ns, base_ns, max_ns, growth);
    }
}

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
    D_SOP_UNSUPPORTED,          // Step 3: SOP declares capability reserved beyond the 5a slice
    D_GRAPH_SHADOW_MISMATCH     // S1: shadow graph instance disagrees with the legacy job count
};

struct DaemonStatus {
    cuda::atomic<DaemonStatusFlags, cuda::thread_scope_device> status{D_NOT_INITIATED};
    cuda::atomic<DaemonReturnCode, cuda::thread_scope_device> return_code{D_NULL};
    cuda::atomic<uint64_t, cuda::thread_scope_device> heartbeat{0};
    // HBM-only source handoff doorbell. CleanupTail increments this after
    // publishing a local continuation B_READY; JobIssuer uses it as a wake hint
    // and still performs the authoritative pool scan and claim.
    cuda::atomic<uint64_t, cuda::thread_scope_device> source_epoch{0};
};

// S6: ScoreBoardWatcherStatus is gone with the daemon. The device-local
// watchdog's 64-byte DeviceHealth record (graph_instance.cuh) is what the host
// polls for completion and stall state now.

__device__ __host__ const char* BufferStatusToString(BufferStatus status);

const char* WorkerStatusFlagsToString(WorkerStatusFlags status);

const char* WorkerReturnCodeToString(WorkerReturnCode code);

const char* DaemonStatusFlagsToString(DaemonStatusFlags status);

const char* DaemonReturnCodeToString(DaemonReturnCode code);


__device__ ThreadLayout LinearThreadLayout();

// Returns true while the persistent kernel should keep running.
// Centralises the stop-flag load so the expression is not duplicated
// in every daemon and worker loop.
__device__ bool ShouldRun();

#endif
