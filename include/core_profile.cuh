#ifndef CORE_PROFILE_CUH
#define CORE_PROFILE_CUH

#include <cstdint>
#include <climits>

#include "config.cuh"

#ifdef TAPID_TEST_CORE_PROFILE

#include <cuda/atomic>

struct ScoreBoard;

static constexpr uint32_t CORE_PROFILE_SCHEMA_VERSION = 4u;
static constexpr uint32_t CORE_PROFILE_FUNC_CAPACITY = 256u;
static constexpr uint32_t CORE_PROFILE_EVENT_CAPACITY = 8192u;
static constexpr uint32_t CORE_PROFILE_SCOREBOARD_MAP_CAPACITY = 32u;
// Issue #122 per-SOP profiling: sample every job so each of the 89 workers'
// per-operator timing slots (workers[w].op[func]) are fully populated, not
// 1/8-sampled. The hooks stay microsecond-cheap (a clock read + a few atomic
// adds), so the extra 8x probe density is acceptable for SOP-gate workloads.
static constexpr uint32_t CORE_PROFILE_WORKER_SAMPLE_RATE = 1u;
static_assert(CORE_PROFILE_SCOREBOARD_MAP_CAPACITY >= 2u * N_TOKEN_BUFFER,
              "scoreboard profile map must stay below 50% load");

enum class CoreProfileMode : uint32_t {
    Off = 0,
    Aggregate = 1,
    SampledEvents = 2,
};

enum class CoreWorkerState : uint8_t {
    Inactive = 0,
    WorkerOp,
    JobReady,
    ReadyQueuesEmpty,
    Count,
};

enum class CoreProfileEventType : uint8_t {
    JobQueueBecameEmpty = 0,
    JobQueueBecameNonempty,
    LongIssuerWait,
    LongPromotionLag,
    LongWorkerGap,
};

enum class CoreIssuerPhase : uint8_t {
    SourcePoll = 0,
    SinkClaim,
    ScoreboardClaim,
    PlanAndBind,
    PreIssue,
    StageIssue,
    Count,
};

enum class CoreEnqueueStall : uint8_t {
    JobQueueFull = 0,
    SlotContention,
};

struct CoreDurationAggregate {
    uint64_t count{0};
    uint64_t total_ns{0};
    uint64_t min_ns{0};
    uint64_t max_ns{0};
};

__host__ __device__ inline uint64_t CoreSaturatingAdd(uint64_t a, uint64_t b)
{
    return (UINT64_MAX - a < b) ? UINT64_MAX : a + b;
}

__host__ __device__ inline void CoreDurationAdd(
    CoreDurationAggregate& dst, uint64_t ns)
{
    dst.count = CoreSaturatingAdd(dst.count, 1u);
    dst.total_ns = CoreSaturatingAdd(dst.total_ns, ns);
    if (dst.min_ns == 0u || ns < dst.min_ns) dst.min_ns = ns;
    if (ns > dst.max_ns) dst.max_ns = ns;
}

struct CoreStateDurations {
    uint64_t total_ns[(uint32_t)CoreWorkerState::Count]{};
    uint64_t longest_ns[(uint32_t)CoreWorkerState::Count]{};
};

struct CoreStateTracker {
    CoreWorkerState state{CoreWorkerState::Inactive};
    uint64_t entered_ns{0};
};

__host__ __device__ inline void CoreStateClose(
    CoreStateTracker& tracker, CoreStateDurations& durations, uint64_t now_ns)
{
    const uint32_t state = (uint32_t)tracker.state;
    if (state == (uint32_t)CoreWorkerState::Inactive || tracker.entered_ns == 0u ||
        now_ns < tracker.entered_ns) {
        tracker.entered_ns = now_ns;
        return;
    }
    const uint64_t elapsed = now_ns - tracker.entered_ns;
    durations.total_ns[state] = CoreSaturatingAdd(durations.total_ns[state], elapsed);
    if (elapsed > durations.longest_ns[state]) durations.longest_ns[state] = elapsed;
    tracker.entered_ns = now_ns;
}

__host__ __device__ inline void CoreStateEnter(
    CoreStateTracker& tracker, CoreStateDurations& durations,
    CoreWorkerState state, uint64_t now_ns)
{
    if (tracker.state == state && tracker.entered_ns != 0u) return;
    CoreStateClose(tracker, durations, now_ns);
    tracker.state = state;
    tracker.entered_ns = now_ns;
}

struct CoreEnqueueProbe {
    uint64_t attempted{0};
    uint64_t published{0};
    uint64_t queue_full_retries{0};
    uint64_t slot_contention_retries{0};
    uint64_t queue_full_ns{0};
    uint64_t slot_contention_ns{0};
};

__host__ __device__ inline void CoreEnqueueAccumulate(
    CoreEnqueueProbe& dst, const CoreEnqueueProbe& src)
{
    dst.attempted = CoreSaturatingAdd(dst.attempted, src.attempted);
    dst.published = CoreSaturatingAdd(dst.published, src.published);
    dst.queue_full_retries = CoreSaturatingAdd(
        dst.queue_full_retries, src.queue_full_retries);
    dst.slot_contention_retries = CoreSaturatingAdd(
        dst.slot_contention_retries, src.slot_contention_retries);
    dst.queue_full_ns = CoreSaturatingAdd(dst.queue_full_ns, src.queue_full_ns);
    dst.slot_contention_ns = CoreSaturatingAdd(
        dst.slot_contention_ns, src.slot_contention_ns);
}

__device__ __forceinline__ uint64_t CoreWarpSum(uint64_t value)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

__device__ inline CoreEnqueueProbe CoreBlockReduceEnqueue(
    CoreEnqueueProbe local, uint32_t linear_id, CoreEnqueueProbe* warp_scratch)
{
    CoreEnqueueProbe warp{};
#define TAPID_CORE_REDUCE_FIELD(field) warp.field = CoreWarpSum(local.field)
    TAPID_CORE_REDUCE_FIELD(attempted);
    TAPID_CORE_REDUCE_FIELD(published);
    TAPID_CORE_REDUCE_FIELD(queue_full_retries);
    TAPID_CORE_REDUCE_FIELD(slot_contention_retries);
    TAPID_CORE_REDUCE_FIELD(queue_full_ns);
    TAPID_CORE_REDUCE_FIELD(slot_contention_ns);
#undef TAPID_CORE_REDUCE_FIELD
    const uint32_t lane = linear_id & 31u;
    const uint32_t warp_id = linear_id >> 5u;
    if (lane == 0u) warp_scratch[warp_id] = warp;
    __syncthreads();
    if (linear_id == 0u) {
        CoreEnqueueProbe block{};
        const uint32_t n_warps = (N_THREADS_PER_WORKER + 31u) / 32u;
        for (uint32_t i = 0; i < n_warps; i++) {
            CoreEnqueueAccumulate(block, warp_scratch[i]);
        }
        warp_scratch[0] = block;
    }
    __syncthreads();
    return warp_scratch[0];
}

__host__ __device__ inline uint64_t CoreMinNonzero(uint64_t a, uint64_t b)
{
    if (a == 0u) return b;
    if (b == 0u) return a;
    return a < b ? a : b;
}

__device__ __forceinline__ uint64_t CoreWarpMinNonzero(uint64_t value)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = CoreMinNonzero(
            value, __shfl_down_sync(0xFFFFFFFFu, value, offset));
    }
    return value;
}

__device__ __forceinline__ uint64_t CoreWarpMax(uint64_t value)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint64_t other = __shfl_down_sync(0xFFFFFFFFu, value, offset);
        if (other > value) value = other;
    }
    return value;
}

struct CoreIssuerFuncProfile {
    CoreDurationAggregate stage_issue_wall;
    CoreEnqueueProbe enqueue;
};

struct CoreIssuerProfile {
    CoreDurationAggregate phase[(uint32_t)CoreIssuerPhase::Count];
    CoreIssuerFuncProfile func[CORE_PROFILE_FUNC_CAPACITY];
    uint64_t source_poll_misses{0};
    uint64_t sop_count{0};
    // Issue #122 per-SOP profile: break the existing PreIssue phase into
    // sub-buckets so we can see what makes pre-stamp slow and what is on
    // thread 0 only (parallelizable).  All written by JobIssuer thread 0.
    //   preissue_reserved_claim  — BindEntry/BindMidReservedSet +
    //                              ClaimScratchFromReserved + ClaimFanoutOutputs
    //   preissue_init_scoreboard — InitScoreboard (16 stages × 384 atomic
    //                              stores + internal __threadfence, all thread 0)
    //   preissue_threadfence    — the explicit __threadfence_system() before
    //                              InitScoreboard (system-wide visibility fence)
    //   preissue_other          — Mode-L setup, token stamping, scoreboard
    //                              field writes (computed as
    //                              PreIssue - the three above)
    CoreDurationAggregate preissue_reserved_claim;
    CoreDurationAggregate preissue_init_scoreboard;
    CoreDurationAggregate preissue_threadfence;
    CoreDurationAggregate preissue_other;
};

struct CoreSbwProfile {
    CoreDurationAggregate completion_check;
    CoreDurationAggregate cleanup;
    CoreDurationAggregate inactive_scan;
    CoreDurationAggregate active_visit_gap;
    // Issue #122 per-SOP profile: time during which every worker was
    // simultaneously not executing a computation task (active_workers[] == 0
    // on every scoreboard for one full SBW scan round). Only SBW thread 0
    // reads/writes these — no atomics needed. Host reads after stream sync.
    uint64_t all_workers_idle_ns{0};
    uint64_t all_workers_idle_longest_ns{0};
    uint64_t all_workers_idle_entries{0};
    uint64_t all_workers_idle_entered_ns{0};
};

struct CoreWorkerOpProfile {
    CoreDurationAggregate dequeue_to_dispatch;
    CoreDurationAggregate body;
    CoreDurationAggregate retirement;
    CoreDurationAggregate retirement_to_next_dequeue;
    uint64_t jobs_seen{0};
    uint64_t first_start_ns{0};
    uint64_t last_end_ns{0};
    uint64_t output_elements{0};
    uint64_t mnk{0};
};

struct CoreWorkerProfile {
    CoreWorkerOpProfile op[CORE_PROFILE_FUNC_CAPACITY];
    CoreStateDurations states;
    CoreStateTracker tracker;
    uint64_t last_retirement_ns{0};
    uint8_t last_retired_func{0};
    uint8_t _pad[7]{};
};

struct CoreScoreboardProfile {
    uint64_t last_visit_ns{0};
    // Issue #122 per-SOP profile: peak number of workers simultaneously
    // active on this scoreboard (high-water mark of popcount(active_workers[])).
    // Per-SOP testing typically has exactly one sb in flight, so this is also
    // the device-wide peak concurrent worker count for that SOP.
    uint32_t peak_active_workers{0};
    uint32_t _pad{0};
};

struct CoreScoreboardMapEntry {
    uintptr_t key{0};
    uint16_t scoreboard_index{UINT16_MAX};
    uint16_t _pad0{0};
    uint32_t _pad1{0};
};

struct CoreProfileEvent {
    uint64_t clock_ns{0};
    uint64_t duration_ns{0};
    uint32_t subject_id{0};
    uint16_t stage{UINT16_MAX};
    CoreProfileEventType type{CoreProfileEventType::LongWorkerGap};
    uint8_t detail{0};
};

struct CoreProfileEventRing {
    CoreProfileEvent records[CORE_PROFILE_EVENT_CAPACITY];
    cuda::atomic<uint32_t, cuda::thread_scope_device> index{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> dropped{0};
};

struct CoreProfile {
    uint32_t schema_version{CORE_PROFILE_SCHEMA_VERSION};
    cuda::atomic<uint32_t, cuda::thread_scope_device> mode{
        (uint32_t)CoreProfileMode::Off};
    uint32_t _pad0{0};
    uint64_t capture_start_ns{0};
    uint64_t capture_end_ns{0};
    // Issue #143 Phase 0: per-op device-wide concurrent CTA counter and peak.
    // Incremented on body entry, decremented on body exit. Peak is the
    // high-water mark of the counter. Both are indexed by FuncType.
    cuda::atomic<uint32_t, cuda::thread_scope_device>
        concurrent_ctas[CORE_PROFILE_FUNC_CAPACITY];
    cuda::atomic<uint32_t, cuda::thread_scope_device>
        peak_concurrent_ctas[CORE_PROFILE_FUNC_CAPACITY];
    CoreIssuerProfile issuer;
    CoreSbwProfile sbw;
    CoreWorkerProfile workers[N_WORKERS_PER_DEVICE];
    CoreScoreboardMapEntry scoreboard_map[CORE_PROFILE_SCOREBOARD_MAP_CAPACITY];
    CoreScoreboardProfile scoreboards[N_TOKEN_BUFFER];
    CoreProfileEventRing events;
};

__device__ __forceinline__ bool CoreProfileEnabled(const CoreProfile* profile)
{
    return profile != nullptr &&
        profile->mode.load(cuda::memory_order_relaxed) !=
            (uint32_t)CoreProfileMode::Off;
}

__device__ __forceinline__ bool CoreProfileCaptureActive(const CoreProfile* profile)
{
    return CoreProfileEnabled(profile) && profile->capture_start_ns != 0u &&
           profile->capture_end_ns == 0u;
}

__device__ inline void CoreEmitEvent(
    CoreProfile* profile, CoreProfileEventType type, uint64_t clock_ns,
    uint64_t duration_ns, uint32_t subject_id, uint16_t stage = UINT16_MAX,
    uint8_t detail = 0u)
{
    if (profile == nullptr ||
        profile->mode.load(cuda::memory_order_relaxed) !=
            (uint32_t)CoreProfileMode::SampledEvents ||
        !CoreProfileCaptureActive(profile)) {
        return;
    }
    const uint32_t index = profile->events.index.fetch_add(
        1u, cuda::memory_order_relaxed);
    if (index >= CORE_PROFILE_EVENT_CAPACITY) {
        profile->events.dropped.fetch_add(1u, cuda::memory_order_relaxed);
        return;
    }
    CoreProfileEvent& event = profile->events.records[index];
    event.clock_ns = clock_ns;
    event.duration_ns = duration_ns;
    event.subject_id = subject_id;
    event.stage = stage;
    event.type = type;
    event.detail = detail;
}

__device__ __forceinline__ uint16_t CoreLookupScoreboardIndex(
    const CoreProfile* profile, const ScoreBoard* scoreboard)
{
    if (profile == nullptr || scoreboard == nullptr) return UINT16_MAX;
    const uintptr_t key = reinterpret_cast<uintptr_t>(scoreboard);
    uint32_t slot = (uint32_t)(((key >> 7u) ^ (key >> 19u)) &
                               (CORE_PROFILE_SCOREBOARD_MAP_CAPACITY - 1u));
    for (uint32_t probe = 0; probe < CORE_PROFILE_SCOREBOARD_MAP_CAPACITY; probe++) {
        const CoreScoreboardMapEntry& entry = profile->scoreboard_map[slot];
        if (entry.key == key) return entry.scoreboard_index;
        if (entry.key == 0u) return UINT16_MAX;
        slot = (slot + 1u) & (CORE_PROFILE_SCOREBOARD_MAP_CAPACITY - 1u);
    }
    return UINT16_MAX;
}

static_assert(sizeof(CoreProfileMode) == sizeof(uint32_t), "profile mode ABI drift");
static_assert(sizeof(CoreWorkerState) == sizeof(uint8_t), "worker state ABI drift");
static_assert(sizeof(cuda::atomic<uint32_t, cuda::thread_scope_device>) == sizeof(uint32_t),
              "profile ctypes mirror requires 32-bit CUDA atomics");

#endif  // TAPID_TEST_CORE_PROFILE

#endif  // CORE_PROFILE_CUH
