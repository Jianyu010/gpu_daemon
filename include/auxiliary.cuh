#ifndef AUXILIARY_H
#define AUXILIARY_H

#include <cuda_pipeline_primitives.h>

#include "buffer_types.cuh"

struct ThreadLayout {
    uint32_t linear_id;
    uint32_t x, y;
    uint32_t stride;
};

// ---------------------------------------------------------------------------
// Shared-tile staging (issue #139).
//
// Every GEMM-shaped WorkerOP stages its K-tile with the same loop, and every one
// of them was written so the shared store consumes the global load issued on the
// same line:
//
//     for (i = t.linear_id; i < total; i += t.stride)
//         sB[...] = W[...];               // the STS reads the LDG's destination
//
// An LDG is asynchronous at ISSUE; the warp only stalls at the first USE of the
// destination register. Consuming it immediately means eating a full HBM latency
// inside every iteration -- ONE load in flight per thread. And t.stride is
// blockDim-derived, so the trip count is runtime-unknown: ptxas cannot unroll the
// loop and so cannot pipeline across iterations either. PTX confirms it --
// GemmMicroTile emits exactly one ld / one st.shared for a whole staging loop,
// against 1024 fully unrolled fma for the accumulate.
//
// Little's law on an L20X (~864 GB/s, ~700 ns latency) wants ~605 KB in flight to
// cover the latency. Spread over 96 SMs x 1 persistent CTA x 256 threads that is
// ~25 B, i.e. ~6 four-byte loads, PER THREAD. We had one.
//
// StageTile splits the loop into a load phase and a store phase so U loads are in
// flight at once. It stays stride-agnostic -- the residual loop covers any
// blockDim -- and uses no arch-specific intrinsic, so sm_80 and sm_89 compile the
// same code. The cost is U live registers across the staging phase. That does NOT
// cost occupancy here: omni_entry is a persistent launch of 97 blocks on 96 SMs,
// so warps-per-SM is fixed by geometry, not by register count. The real risk is
// crossing the 255-register cap into more local-memory spill, which is why every
// arm is checked with `cuobjdump -res-usage` before it is believed.
// ---------------------------------------------------------------------------
#ifndef TAPID_STAGE_UNROLL
#define TAPID_STAGE_UNROLL 8
#endif

// V is the staged value type: float for a single tile, float2 where one index
// feeds two tiles (GateUp stages the gate and up weights together).
template <uint32_t U, typename V, typename Load, typename Store>
__device__ __forceinline__ void StageTileU(
    uint32_t total, const ThreadLayout& t, Load load, Store store)
{
    uint32_t i = t.linear_id;
    for (; i + (U - 1u) * t.stride < total; i += U * t.stride) {
        V v[U];
        #pragma unroll
        for (uint32_t u = 0; u < U; u++) v[u] = load(i + u * t.stride);
        #pragma unroll
        for (uint32_t u = 0; u < U; u++) store(i + u * t.stride, v[u]);
    }
    for (; i < total; i += t.stride) store(i, load(i));
}

template <typename Load, typename Store>
__device__ __forceinline__ void StageTile(
    uint32_t total, const ThreadLayout& t, Load load, Store store)
{
    StageTileU<TAPID_STAGE_UNROLL, float>(total, t, load, store);
}

template <uint32_t Slots>
struct PrefetchedTile {
    float values[Slots];
};

template <uint32_t Slots, typename Load>
__device__ __forceinline__ void PrefetchTile(
    uint32_t total, const ThreadLayout& t, Load load,
    PrefetchedTile<Slots>& prefetched)
{
    #pragma unroll
    for (uint32_t slot = 0; slot < Slots; slot++) {
        const uint32_t i = t.linear_id + slot * t.stride;
        float value = i < total ? load(i) : 0.f;
        asm volatile("" : "+f"(value));
        prefetched.values[slot] = value;
    }
}

template <uint32_t Slots, typename Store>
__device__ __forceinline__ void CommitPrefetchedTile(
    uint32_t total, const ThreadLayout& t,
    const PrefetchedTile<Slots>& prefetched, Store store)
{
    #pragma unroll
    for (uint32_t slot = 0; slot < Slots; slot++) {
        const uint32_t i = t.linear_id + slot * t.stride;
        if (i < total) store(i, prefetched.values[slot]);
    }
}

// Stage a row-major B tile directly from global to shared memory. BF16 copies
// are paired so every instruction satisfies cp.async's 4-byte minimum.
// `source(i)` must return an aligned address for element i; `valid(i)` controls
// zero-fill at ragged K/N edges.
template <typename T, typename Source, typename Valid>
__device__ __forceinline__ void AsyncStageBTile(
    uint32_t total, const ThreadLayout& t, T* destination,
    Source source, Valid valid)
{
    if constexpr (sizeof(T) == 2) {
        const uint32_t pairs = (total + 1u) / 2u;
        for (uint32_t pair = t.linear_id; pair < pairs; pair += t.stride) {
            const uint32_t i = 2u * pair;
            const uint32_t valid_bytes = valid(i) ? (valid(i + 1u) ? 4u : 2u) : 0u;
            const T* src = valid_bytes ? source(i) : source(0u);
            __pipeline_memcpy_async(
                reinterpret_cast<uint32_t*>(destination + i),
                reinterpret_cast<const uint32_t*>(src), 4u, 4u - valid_bytes);
        }
    } else {
        for (uint32_t i = t.linear_id; i < total; i += t.stride) {
            const bool is_valid = valid(i);
            const T* src = is_valid ? source(i) : source(0u);
            __pipeline_memcpy_async(destination + i, src, 4u, is_valid ? 0u : 4u);
        }
    }
    __pipeline_commit();
}

__device__ __forceinline__ void WaitAsyncStage(uint32_t prior = 0u)
{
    __pipeline_wait_prior(prior);
}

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
