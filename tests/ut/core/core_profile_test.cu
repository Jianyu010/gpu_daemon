#include <cassert>
#include <cstdio>
#include <cstdint>

#include "core/shared/core_profile.cuh"

int main()
{
    CoreDurationAggregate agg{};
    CoreDurationAdd(agg, 17u);
    CoreDurationAdd(agg, 5u);
    CoreDurationAdd(agg, 31u);
    assert(agg.count == 3u);
    assert(agg.total_ns == 53u);
    assert(agg.min_ns == 5u);
    assert(agg.max_ns == 31u);

    agg.total_ns = UINT64_MAX - 2u;
    CoreDurationAdd(agg, 7u);
    assert(agg.total_ns == UINT64_MAX);

    CoreStateTracker tracker{};
    CoreStateDurations durations{};
    CoreStateEnter(tracker, durations, CoreWorkerState::JobReady, 100u);
    CoreStateEnter(tracker, durations, CoreWorkerState::WorkerOp, 145u);
    CoreStateClose(tracker, durations, 205u);
    assert(durations.total_ns[(uint32_t)CoreWorkerState::JobReady] == 45u);
    assert(durations.longest_ns[(uint32_t)CoreWorkerState::WorkerOp] == 60u);

    // The real sidecar lives in HBM and is intentionally several MiB. Keep the
    // schema smoke object out of the small host process stack as well.
    static CoreProfile profile{};
    assert(profile.schema_version == CORE_PROFILE_SCHEMA_VERSION);
    assert(profile.mode.load(cuda::memory_order_relaxed) ==
           (uint32_t)CoreProfileMode::Off);

    std::puts("core_profile_test: PASS");
    return 0;
}
