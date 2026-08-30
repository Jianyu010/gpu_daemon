#ifndef CORE_PROFILE_CUH
#define CORE_PROFILE_CUH

#include <cstdint>
#include <climits>

#include "config.cuh"

#ifdef TAPID_TEST_CORE_PROFILE

#include <cuda/atomic>

struct ScoreBoard;

static constexpr uint32_t CORE_PROFILE_SCHEMA_VERSION = 5u;
static constexpr uint32_t CORE_PROFILE_FUNC_CAPACITY = 256u;
static constexpr uint32_t CORE_PROFILE_EVENT_CAPACITY = 8192u;
static constexpr uint32_t CORE_PROFILE_SCOREBOARD_MAP_CAPACITY = 32u;
// Issue #122 per-SOP profiling: sample every job so each production worker's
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
    StageIssue,
    Count,
};

enum class CoreEnqueueStall : uint8_t {
    JobQueueFull = 0,
    WaitListFull,
    SlotContention,
};

enum class CoreQueueKind : uint8_t {
    JobQueue = 0,
    PromotionQueue,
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

struct CorePromotionProbe {
    uint64_t slots_scanned{0};
    uint64_t dependencies_ready{0};
    uint64_t cas_failures{0};
    uint64_t promoted{0};
    uint64_t queue_failures{0};
    uint64_t lag_count{0};
    uint64_t lag_total_ns{0};
    uint64_t lag_min_ns{0};
    uint64_t lag_max_ns{0};
    CoreEnqueueProbe enqueue;
};

__host__ __device__ inline void CoreEnqueueAccumulate(
    CoreEnqueueProbe& dst, const CoreEnqueueProbe& src)
{
    dst.attempted = CoreSaturatingAdd(dst.attempted, src.attempted);
    dst.published = CoreSaturatingAdd(dst.published, src.published);
    dst.queue_full_retries = CoreSaturatingAdd(
        dst.queue_full_retries, src.queue_full_retries);
    dst.waitlist_full_retries = CoreSaturatingAdd(
        dst.waitlist_full_retries, src.waitlist_full_retries);
    dst.slot_contention_retries = CoreSaturatingAdd(
        dst.slot_contention_retries, src.slot_contention_retries);
    dst.queue_full_ns = CoreSaturatingAdd(dst.queue_full_ns, src.queue_full_ns);
    dst.waitlist_full_ns = CoreSaturatingAdd(
        dst.waitlist_full_ns, src.waitlist_full_ns);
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
    TAPID_CORE_REDUCE_FIELD(waitlist_full_retries);
    TAPID_CORE_REDUCE_FIELD(slot_contention_retries);
    TAPID_CORE_REDUCE_FIELD(queue_full_ns);
    TAPID_CORE_REDUCE_FIELD(waitlist_full_ns);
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

__host__ __device__ inline void CorePromotionAccumulate(
    CorePromotionProbe& dst, const CorePromotionProbe& src)
{
    dst.slots_scanned = CoreSaturatingAdd(dst.slots_scanned, src.slots_scanned);
    dst.dependencies_ready = CoreSaturatingAdd(
        dst.dependencies_ready, src.dependencies_ready);
    dst.cas_failures = CoreSaturatingAdd(dst.cas_failures, src.cas_failures);
    dst.promoted = CoreSaturatingAdd(dst.promoted, src.promoted);
    dst.queue_failures = CoreSaturatingAdd(dst.queue_failures, src.queue_failures);
    dst.lag_count = CoreSaturatingAdd(dst.lag_count, src.lag_count);
    dst.lag_total_ns = CoreSaturatingAdd(dst.lag_total_ns, src.lag_total_ns);
    dst.lag_min_ns = CoreMinNonzero(dst.lag_min_ns, src.lag_min_ns);
    if (src.lag_max_ns > dst.lag_max_ns) dst.lag_max_ns = src.lag_max_ns;
    CoreEnqueueAccumulate(dst.enqueue, src.enqueue);
}

__device__ __forceinline__ void CoreAtomicMinNonzero(
    uint64_t* address, uint64_t value)
{
    if (value == 0u) return;
    auto* word = reinterpret_cast<unsigned long long*>(address);
    unsigned long long observed = *word;
    while ((observed == 0u || value < observed)) {
        const unsigned long long prior = atomicCAS(word, observed, value);
        if (prior == observed) return;
        observed = prior;
    }
}

__device__ __forceinline__ void CoreEnqueueAtomicAccumulate(
    CoreEnqueueProbe* dst, const CoreEnqueueProbe& src)
{
#define TAPID_CORE_ATOMIC_ENQUEUE(field) \
    if (src.field != 0u) atomicAdd( \
        reinterpret_cast<unsigned long long*>(&dst->field), src.field)
    TAPID_CORE_ATOMIC_ENQUEUE(attempted);
    TAPID_CORE_ATOMIC_ENQUEUE(published);
    TAPID_CORE_ATOMIC_ENQUEUE(queue_full_retries);
    TAPID_CORE_ATOMIC_ENQUEUE(waitlist_full_retries);
    TAPID_CORE_ATOMIC_ENQUEUE(slot_contention_retries);
    TAPID_CORE_ATOMIC_ENQUEUE(queue_full_ns);
    TAPID_CORE_ATOMIC_ENQUEUE(waitlist_full_ns);
    TAPID_CORE_ATOMIC_ENQUEUE(slot_contention_ns);
#undef TAPID_CORE_ATOMIC_ENQUEUE
}

__device__ __forceinline__ void CorePromotionAtomicAccumulate(
    CorePromotionProbe* dst, const CorePromotionProbe& src)
{
#define TAPID_CORE_ATOMIC_PROMOTION(field) \
    if (src.field != 0u) atomicAdd( \
        reinterpret_cast<unsigned long long*>(&dst->field), src.field)
    TAPID_CORE_ATOMIC_PROMOTION(slots_scanned);
    TAPID_CORE_ATOMIC_PROMOTION(dependencies_ready);
    TAPID_CORE_ATOMIC_PROMOTION(cas_failures);
    TAPID_CORE_ATOMIC_PROMOTION(promoted);
    TAPID_CORE_ATOMIC_PROMOTION(queue_failures);
    TAPID_CORE_ATOMIC_PROMOTION(lag_count);
    TAPID_CORE_ATOMIC_PROMOTION(lag_total_ns);
#undef TAPID_CORE_ATOMIC_PROMOTION
    CoreAtomicMinNonzero(&dst->lag_min_ns, src.lag_min_ns);
    if (src.lag_max_ns != 0u) {
        atomicMax(reinterpret_cast<unsigned long long*>(&dst->lag_max_ns),
                  src.lag_max_ns);
    }
    CoreEnqueueAtomicAccumulate(&dst->enqueue, src.enqueue);
}

__device__ inline CorePromotionProbe CoreBlockReducePromotion(
    CorePromotionProbe local, uint32_t linear_id, CorePromotionProbe* warp_scratch)
{
    CorePromotionProbe warp{};
#define TAPID_CORE_PROMOTION_SUM(field) warp.field = CoreWarpSum(local.field)
    TAPID_CORE_PROMOTION_SUM(slots_scanned);
    TAPID_CORE_PROMOTION_SUM(dependencies_ready);
    TAPID_CORE_PROMOTION_SUM(cas_failures);
    TAPID_CORE_PROMOTION_SUM(promoted);
    TAPID_CORE_PROMOTION_SUM(queue_failures);
    TAPID_CORE_PROMOTION_SUM(lag_count);
    TAPID_CORE_PROMOTION_SUM(lag_total_ns);
#undef TAPID_CORE_PROMOTION_SUM
    warp.lag_min_ns = CoreWarpMinNonzero(local.lag_min_ns);
    warp.lag_max_ns = CoreWarpMax(local.lag_max_ns);
    CoreEnqueueProbe enqueue_warp{};
#define TAPID_CORE_PROMOTION_ENQUEUE(field) \
    enqueue_warp.field = CoreWarpSum(local.enqueue.field)
    TAPID_CORE_PROMOTION_ENQUEUE(attempted);
    TAPID_CORE_PROMOTION_ENQUEUE(published);
    TAPID_CORE_PROMOTION_ENQUEUE(queue_full_retries);
    TAPID_CORE_PROMOTION_ENQUEUE(waitlist_full_retries);
    TAPID_CORE_PROMOTION_ENQUEUE(slot_contention_retries);
    TAPID_CORE_PROMOTION_ENQUEUE(queue_full_ns);
    TAPID_CORE_PROMOTION_ENQUEUE(waitlist_full_ns);
    TAPID_CORE_PROMOTION_ENQUEUE(slot_contention_ns);
#undef TAPID_CORE_PROMOTION_ENQUEUE
    warp.enqueue = enqueue_warp;
    const uint32_t lane = linear_id & 31u;
    const uint32_t warp_id = linear_id >> 5u;
    if (lane == 0u) warp_scratch[warp_id] = warp;
    __syncthreads();
    if (linear_id == 0u) {
        CorePromotionProbe block{};
        const uint32_t n_warps = (N_THREADS_PER_WORKER + 31u) / 32u;
        for (uint32_t i = 0; i < n_warps; i++) {
            CorePromotionAccumulate(block, warp_scratch[i]);
        }
        warp_scratch[0] = block;
    }
    __syncthreads();
    return warp_scratch[0];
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
    CoreDurationAggregate promotion_scan;
    CoreDurationAggregate completion_check;
    CoreDurationAggregate cleanup;
    CoreDurationAggregate inactive_scan;
    CoreDurationAggregate active_visit_gap;
    CoreDurationAggregate readiness_to_promotion;
    CoreEnqueueProbe promotion_enqueue;
    uint64_t slots_scanned{0};
    uint64_t dependencies_ready{0};
    uint64_t promoted{0};
    uint64_t promotion_cas_failures{0};
    uint64_t promotion_queue_failures{0};
    // Issue #152: time during which every worker is a member of the idle fleet.
    // Workers join after an empty full-board acquisition sweep and leave at
    // dequeue. Boundary timestamps are serialized by idle_workers_state; the
    // duration fields then have exactly one writer per boundary.
    uint64_t all_workers_idle_ns{0};
    uint64_t all_workers_idle_longest_ns{0};
    uint64_t all_workers_idle_entries{0};
    uint64_t all_workers_idle_entered_ns{0};
    // Low bits are the number of workers that completed an empty full-board
    // sweep. The high bit serializes only the 79->80 and 80->79 timestamp
    // transitions; repeated empty polls do not touch this word.
    cuda::atomic<uint32_t, cuda::thread_scope_device> idle_workers_state{
        (uint32_t)N_WORKERS_PER_DEVICE};
    uint32_t _idle_pad{0};
};

// Issue #136 rework: flush a THREAD-LOCAL CorePromotionProbe straight into the
// shared CoreSbwProfile with device atomics.
//
// The pre-existing route was local probe -> __shared__ CorePromotionProbe ->
// thread 0 copies into sbw, which needs __syncthreads() to publish. Every barrier
// must be reached by all 256 threads, so it forced JobPromoter's loop conditions
// block-uniform -- the structure #127 measured at ~15% of prefill and #136 then
// shipped into production by deleting the barrier-free variant.
//
// Going straight to the global removes the shared state, so it removes the
// barriers, so the profile and production promoters can be the SAME code. There
// is no warp shuffle here on purpose: threads in this daemon leave the poll loop
// independently, so a full-mask __shfl_down_sync at flush time would be unsound.
// One atomic per thread per round is cheap -- the promoter is a single CTA, the
// flush is once per round, and each field is skipped when the thread contributed
// nothing to it.
__device__ __forceinline__ void CoreSbwAtomicAccumulatePromotion(
    CoreSbwProfile* sbw, const CorePromotionProbe& src)
{
#define TAPID_CORE_ATOMIC_SBW(dst_field, src_field) \
    if (src.src_field != 0u) atomicAdd( \
        reinterpret_cast<unsigned long long*>(&sbw->dst_field), src.src_field)
    TAPID_CORE_ATOMIC_SBW(slots_scanned, slots_scanned);
    TAPID_CORE_ATOMIC_SBW(dependencies_ready, dependencies_ready);
    TAPID_CORE_ATOMIC_SBW(promoted, promoted);
    TAPID_CORE_ATOMIC_SBW(promotion_cas_failures, cas_failures);
    TAPID_CORE_ATOMIC_SBW(promotion_queue_failures, queue_failures);
    TAPID_CORE_ATOMIC_SBW(readiness_to_promotion.count, lag_count);
    TAPID_CORE_ATOMIC_SBW(readiness_to_promotion.total_ns, lag_total_ns);
#undef TAPID_CORE_ATOMIC_SBW
    CoreAtomicMinNonzero(&sbw->readiness_to_promotion.min_ns, src.lag_min_ns);
    if (src.lag_max_ns != 0u) {
        atomicMax(
            reinterpret_cast<unsigned long long*>(
                &sbw->readiness_to_promotion.max_ns),
            src.lag_max_ns);
    }
    CoreEnqueueAtomicAccumulate(&sbw->promotion_enqueue, src.enqueue);
}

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
    uint64_t tile_ready_ns[MAX_PIPELINE_STAGES][MAX_JOBS_PER_STAGE]{};
    uint64_t row_ready_ns[MAX_PIPELINE_STAGES][MAX_COMPLETION_ROW_GROUPS]{};
    uint64_t col_ready_ns[MAX_PIPELINE_STAGES][MAX_COMPLETION_COL_GROUPS]{};
    uint64_t stage_ready_ns[MAX_PIPELINE_STAGES]{};
    uint64_t last_visit_ns{0};
    // Issue #152: exact profile-only body concurrency for this scoreboard.
    // Dispatch increments, body completion decrements, and dispatch updates
    // the high-water mark.
    cuda::atomic<uint32_t, cuda::thread_scope_device>
        current_active_workers{0};
    uint32_t peak_active_workers{0};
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
    cuda::atomic<uint32_t, cuda::thread_scope_device> reset_epoch{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> reset_acks{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> reset_pause{0};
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

// Every persistent worker CTA and the single JobIssuer CTA can write the
// sidecar. Reset may replace the blob only after all of them have crossed a
// post-write acknowledgement point for the published epoch.
static constexpr uint32_t CORE_PROFILE_RESET_PARTICIPANTS =
    (uint32_t)N_WORKERS_PER_DEVICE + 1u;
static constexpr uint32_t CORE_PROFILE_RESET_ISSUER_ACK = 1u << 31u;
static constexpr uint32_t CORE_PROFILE_RESET_WORKER_MASK =
    ~CORE_PROFILE_RESET_ISSUER_ACK;

__device__ inline bool CoreProfileAcknowledgeReset(
    CoreProfile* profile, uint32_t& reset_epoch_seen,
    uint32_t acknowledgement = 1u)
{
    if (profile == nullptr) return false;
    const uint32_t epoch = profile->reset_epoch.load(cuda::memory_order_acquire);
    if (epoch == reset_epoch_seen) return false;
    // Callers place this after their last possible write for the old epoch.
    // Release orders those writes before the host-visible acknowledgement.
    __threadfence();
    reset_epoch_seen = epoch;
    if (acknowledgement == CORE_PROFILE_RESET_ISSUER_ACK) {
        profile->reset_acks.fetch_or(
            CORE_PROFILE_RESET_ISSUER_ACK, cuda::memory_order_release);
    } else {
        profile->reset_acks.fetch_add(1u, cuda::memory_order_release);
    }
    return true;
}

__device__ inline void CoreProfileWaitForResetRelease(CoreProfile* profile)
{
    while (profile != nullptr &&
           profile->reset_pause.load(cuda::memory_order_acquire) != 0u) {
        __nanosleep(100u);
    }
}

static constexpr uint32_t CORE_PROFILE_IDLE_TRANSITION_LOCK = 1u << 31u;
static constexpr uint32_t CORE_PROFILE_IDLE_COUNT_MASK =
    ~CORE_PROFILE_IDLE_TRANSITION_LOCK;

__device__ inline void CoreFleetIdleEnter(CoreProfile* profile, uint64_t now_ns)
{
    if (profile == nullptr || profile->capture_start_ns == 0u ||
        profile->capture_end_ns != 0u) {
        return;
    }
    CoreSbwProfile& sbw = profile->sbw;
    uint32_t old = sbw.idle_workers_state.load(cuda::memory_order_acquire);
    while (profile->capture_end_ns == 0u) {
        if ((old & CORE_PROFILE_IDLE_TRANSITION_LOCK) != 0u) {
            old = sbw.idle_workers_state.load(cuda::memory_order_acquire);
            continue;
        }
        const uint32_t count = old & CORE_PROFILE_IDLE_COUNT_MASK;
        if (count >= (uint32_t)N_WORKERS_PER_DEVICE) return;
        const uint32_t next = count + 1u;
        const bool opens_interval = next == (uint32_t)N_WORKERS_PER_DEVICE;
        const uint32_t desired = opens_interval
            ? CORE_PROFILE_IDLE_TRANSITION_LOCK | next : next;
        if (!sbw.idle_workers_state.compare_exchange_weak(
                old, desired, cuda::memory_order_acq_rel,
                cuda::memory_order_acquire)) {
            continue;
        }
        if (opens_interval) {
            sbw.all_workers_idle_entered_ns = now_ns;
            sbw.all_workers_idle_entries = CoreSaturatingAdd(
                sbw.all_workers_idle_entries, 1u);
            sbw.idle_workers_state.store(next, cuda::memory_order_release);
        }
        return;
    }
}

__device__ inline void CoreFleetIdleLeave(CoreProfile* profile, uint64_t now_ns)
{
    if (profile == nullptr || profile->capture_start_ns == 0u ||
        profile->capture_end_ns != 0u) {
        return;
    }
    CoreSbwProfile& sbw = profile->sbw;
    uint32_t old = sbw.idle_workers_state.load(cuda::memory_order_acquire);
    while (profile->capture_end_ns == 0u) {
        if ((old & CORE_PROFILE_IDLE_TRANSITION_LOCK) != 0u) {
            old = sbw.idle_workers_state.load(cuda::memory_order_acquire);
            continue;
        }
        const uint32_t count = old & CORE_PROFILE_IDLE_COUNT_MASK;
        if (count == 0u) return;
        const uint32_t next = count - 1u;
        const bool closes_interval = count == (uint32_t)N_WORKERS_PER_DEVICE;
        const uint32_t desired = closes_interval
            ? CORE_PROFILE_IDLE_TRANSITION_LOCK | next : next;
        if (!sbw.idle_workers_state.compare_exchange_weak(
                old, desired, cuda::memory_order_acq_rel,
                cuda::memory_order_acquire)) {
            continue;
        }
        if (closes_interval) {
            const uint64_t entered = sbw.all_workers_idle_entered_ns;
            if (entered != 0u && now_ns > entered) {
                const uint64_t elapsed = now_ns - entered;
                sbw.all_workers_idle_ns = CoreSaturatingAdd(
                    sbw.all_workers_idle_ns, elapsed);
                if (elapsed > sbw.all_workers_idle_longest_ns) {
                    sbw.all_workers_idle_longest_ns = elapsed;
                }
            }
            sbw.all_workers_idle_entered_ns = 0u;
            sbw.idle_workers_state.store(next, cuda::memory_order_release);
        }
        return;
    }
}

__device__ inline void CoreFleetIdleCloseCapture(
    CoreProfile* profile, uint64_t now_ns)
{
    if (profile == nullptr || profile->capture_end_ns != 0u) return;
    CoreSbwProfile& sbw = profile->sbw;
    uint32_t old = sbw.idle_workers_state.load(cuda::memory_order_acquire);
    while (true) {
        if ((old & CORE_PROFILE_IDLE_TRANSITION_LOCK) != 0u) {
            old = sbw.idle_workers_state.load(cuda::memory_order_acquire);
            continue;
        }
        const uint32_t count = old & CORE_PROFILE_IDLE_COUNT_MASK;
        if (!sbw.idle_workers_state.compare_exchange_weak(
                old, CORE_PROFILE_IDLE_TRANSITION_LOCK | count,
                cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
            continue;
        }
        if (profile->capture_end_ns != 0u) {
            sbw.idle_workers_state.store(count, cuda::memory_order_release);
            return;
        }
        if (count == (uint32_t)N_WORKERS_PER_DEVICE) {
            const uint64_t entered = sbw.all_workers_idle_entered_ns;
            if (entered != 0u && now_ns > entered) {
                const uint64_t elapsed = now_ns - entered;
                sbw.all_workers_idle_ns = CoreSaturatingAdd(
                    sbw.all_workers_idle_ns, elapsed);
                if (elapsed > sbw.all_workers_idle_longest_ns) {
                    sbw.all_workers_idle_longest_ns = elapsed;
                }
            }
        }
        sbw.all_workers_idle_entered_ns = 0u;
        profile->capture_end_ns = now_ns;
        sbw.idle_workers_state.store(count, cuda::memory_order_release);
        return;
    }
}

__device__ __forceinline__ void CoreScoreboardWorkerEnter(
    CoreScoreboardProfile& scoreboard)
{
    const uint32_t active = scoreboard.current_active_workers.fetch_add(
        1u, cuda::memory_order_relaxed) + 1u;
    atomicMax(reinterpret_cast<unsigned int*>(&scoreboard.peak_active_workers),
              active);
}

__device__ __forceinline__ void CoreScoreboardWorkerLeave(
    CoreScoreboardProfile& scoreboard)
{
    scoreboard.current_active_workers.fetch_sub(
        1u, cuda::memory_order_relaxed);
}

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
