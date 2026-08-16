#ifndef CORE_PROFILE_CUH
#define CORE_PROFILE_CUH

#include <cstdint>
#include <climits>

#include "config.cuh"

#ifdef TAPID_TEST_CORE_PROFILE

#include <cuda/atomic>

struct ScoreBoard;

static constexpr uint32_t CORE_PROFILE_SCHEMA_VERSION = 1u;
static constexpr uint32_t CORE_PROFILE_FUNC_CAPACITY = 256u;
static constexpr uint32_t CORE_PROFILE_EVENT_CAPACITY = 8192u;
static constexpr uint32_t CORE_PROFILE_SCOREBOARD_MAP_CAPACITY = 32u;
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
    PromotionReady,
    JobReady,
    ReadyQueuesEmptyWaitListEmpty,
    ReadyQueuesEmptyWaitListNonempty,
    Count,
};

enum class CoreProfileEventType : uint8_t {
    JobQueueBecameEmpty = 0,
    JobQueueBecameNonempty,
    PromotionQueueBecameEmpty,
    PromotionQueueBecameNonempty,
    WaitListBecameEmpty,
    WaitListBecameNonempty,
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
    Count,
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
    uint64_t waitlist_full_retries{0};
    uint64_t slot_contention_retries{0};
    uint64_t queue_full_ns{0};
    uint64_t waitlist_full_ns{0};
    uint64_t slot_contention_ns{0};
};

struct CoreIssuerFuncProfile {
    CoreDurationAggregate stage_issue_wall;
    CoreEnqueueProbe enqueue;
};

struct CoreIssuerProfile {
    CoreDurationAggregate phase[(uint32_t)CoreIssuerPhase::Count];
    CoreIssuerFuncProfile func[CORE_PROFILE_FUNC_CAPACITY];
    uint64_t source_poll_misses{0};
    uint64_t sop_count{0};
};

struct CoreSbwProfile {
    CoreDurationAggregate promotion_scan;
    CoreDurationAggregate completion_check;
    CoreDurationAggregate cleanup;
    CoreDurationAggregate inactive_scan;
    CoreDurationAggregate active_visit_gap;
    CoreDurationAggregate readiness_to_promotion;
    uint64_t slots_scanned{0};
    uint64_t dependencies_ready{0};
    uint64_t promoted{0};
    uint64_t promotion_cas_failures{0};
    uint64_t promotion_queue_failures{0};
};

struct CoreWorkerOpProfile {
    CoreDurationAggregate dequeue_to_dispatch;
    CoreDurationAggregate body;
    CoreDurationAggregate retirement;
    CoreDurationAggregate retirement_to_next_dequeue;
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
};

struct CoreScoreboardProfile {
    uint64_t tile_ready_ns[MAX_PIPELINE_STAGES][MAX_JOBS_PER_STAGE]{};
    uint64_t row_ready_ns[MAX_PIPELINE_STAGES][MAX_COMPLETION_ROW_GROUPS]{};
    uint64_t col_ready_ns[MAX_PIPELINE_STAGES][MAX_COMPLETION_COL_GROUPS]{};
    uint64_t stage_ready_ns[MAX_PIPELINE_STAGES]{};
    uint64_t last_visit_ns{0};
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
    cuda::atomic<uint32_t, cuda::thread_scope_device> active_waitlist_jobs{0};
    uint32_t _pad0{0};
    uint64_t capture_start_ns{0};
    uint64_t capture_end_ns{0};
    CoreIssuerProfile issuer;
    CoreSbwProfile sbw;
    CoreWorkerProfile workers[N_WORKERS_PER_DEVICE];
    CoreScoreboardMapEntry scoreboard_map[CORE_PROFILE_SCOREBOARD_MAP_CAPACITY];
    CoreScoreboardProfile scoreboards[N_TOKEN_BUFFER];
    CoreProfileEventRing events;
};

static_assert(sizeof(CoreProfileMode) == sizeof(uint32_t), "profile mode ABI drift");
static_assert(sizeof(CoreWorkerState) == sizeof(uint8_t), "worker state ABI drift");
static_assert(sizeof(cuda::atomic<uint32_t, cuda::thread_scope_device>) == sizeof(uint32_t),
              "profile ctypes mirror requires 32-bit CUDA atomics");

#endif  // TAPID_TEST_CORE_PROFILE

#endif  // CORE_PROFILE_CUH
