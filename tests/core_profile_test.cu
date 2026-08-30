#include <cassert>
#include <cstdio>
#include <cstdint>

#include "core_profile.cuh"

#define CUDA_OK(call)                                                        \
    do {                                                                     \
        const cudaError_t _rc = (call);                                      \
        if (_rc != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(_rc)); \
            assert(false);                                                   \
        }                                                                    \
    } while (0)

__global__ void KnownIdleWindowKernel(CoreProfile* profile)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;

    // Reset begins with every worker idle. The first dequeue closes a 100 ns
    // interval; the last worker's return opens a second interval for 500 ns.
    CoreFleetIdleLeave(profile, 200u);
    CoreFleetIdleEnter(profile, 300u);
    CoreFleetIdleCloseCapture(profile, 800u);
    CoreFleetIdleCloseCapture(profile, 900u);  // duplicate terminal cleanup

    CoreScoreboardWorkerEnter(profile->scoreboards[0]);
    CoreScoreboardWorkerEnter(profile->scoreboards[0]);
    CoreScoreboardWorkerLeave(profile->scoreboards[0]);
    CoreScoreboardWorkerLeave(profile->scoreboards[0]);
}

__global__ void ConcurrentIdleBoundaryKernel(CoreProfile* profile)
{
    if (blockIdx.x != 0u || threadIdx.x >= (uint32_t)N_WORKERS_PER_DEVICE) return;
    CoreFleetIdleEnter(profile, 300u);
    __syncthreads();
    if (threadIdx.x == 0u) CoreFleetIdleCloseCapture(profile, 800u);
}

__global__ void ConcurrentIdleLeaveKernel(CoreProfile* profile)
{
    if (blockIdx.x != 0u || threadIdx.x >= (uint32_t)N_WORKERS_PER_DEVICE) return;
    CoreFleetIdleLeave(profile, 200u);
}

__global__ void ActivityCaptureBoundaryKernel(CoreProfile* profile)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    CoreScoreboardProfile& scoreboard = profile->scoreboards[0];

    // Capture starts while a pre-existing body is running: no dispatch token,
    // therefore completion must not decrement.
    bool dispatch_counted = false;
    if (CoreProfileCaptureActive(profile)) {
        CoreScoreboardWorkerEnter(scoreboard);
        dispatch_counted = true;
    }
    profile->capture_end_ns = 0u;
    if (dispatch_counted) CoreScoreboardWorkerLeave(scoreboard);

    // Capture ends while a counted body is running: its dispatch token still
    // owns the matching decrement after capture becomes inactive.
    if (CoreProfileCaptureActive(profile)) {
        CoreScoreboardWorkerEnter(scoreboard);
        dispatch_counted = true;
    }
    profile->capture_end_ns = 200u;
    if (dispatch_counted) CoreScoreboardWorkerLeave(scoreboard);
}

__global__ void DelayedProfileWriterKernel(CoreProfile* profile)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    uint32_t reset_epoch_seen = 0u;

    // Model an issuer phase that captured its timestamp before the host
    // published Off. Its delayed write must precede its reset acknowledgement.
    CoreDurationAdd(profile->issuer.phase[(uint32_t)CoreIssuerPhase::SinkClaim], 77u);
    if (CoreProfileAcknowledgeReset(profile, reset_epoch_seen)) {
        CoreProfileWaitForResetRelease(profile);
    }
}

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

    CoreProfile* device = nullptr;
    CUDA_OK(cudaMalloc(&device, sizeof(CoreProfile)));
    CUDA_OK(cudaMemset(device, 0, sizeof(CoreProfile)));

    profile.mode.store(
        (uint32_t)CoreProfileMode::Aggregate, cuda::memory_order_relaxed);
    profile.capture_start_ns = 100u;
    profile.sbw.idle_workers_state.store(
        (uint32_t)N_WORKERS_PER_DEVICE, cuda::memory_order_relaxed);
    profile.sbw.all_workers_idle_entered_ns = 100u;
    profile.sbw.all_workers_idle_entries = 1u;
    CUDA_OK(cudaMemcpy(
        device, &profile, sizeof(CoreProfile), cudaMemcpyHostToDevice));

    KnownIdleWindowKernel<<<1, 1>>>(device);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(
        &profile, device, sizeof(CoreProfile), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaFree(device));

    assert(profile.sbw.all_workers_idle_ns == 600u);
    assert(profile.sbw.all_workers_idle_longest_ns == 500u);
    assert(profile.sbw.all_workers_idle_entries == 2u);
    assert(profile.sbw.all_workers_idle_entered_ns == 0u);
    assert(profile.sbw.idle_workers_state.load(cuda::memory_order_relaxed) ==
           (uint32_t)N_WORKERS_PER_DEVICE);
    assert(profile.capture_end_ns == 800u);
    assert(profile.scoreboards[0].current_active_workers.load(
               cuda::memory_order_relaxed) == 0u);
    assert(profile.scoreboards[0].peak_active_workers == 2u);

    std::memset(&profile, 0, sizeof(CoreProfile));
    profile.schema_version = CORE_PROFILE_SCHEMA_VERSION;
    profile.mode.store(
        (uint32_t)CoreProfileMode::Aggregate, cuda::memory_order_relaxed);
    profile.capture_start_ns = 100u;
    profile.sbw.idle_workers_state.store(
        (uint32_t)N_WORKERS_PER_DEVICE, cuda::memory_order_relaxed);
    profile.sbw.all_workers_idle_entered_ns = 100u;
    profile.sbw.all_workers_idle_entries = 1u;
    CUDA_OK(cudaMalloc(&device, sizeof(CoreProfile)));
    CUDA_OK(cudaMemcpy(
        device, &profile, sizeof(CoreProfile), cudaMemcpyHostToDevice));
    ConcurrentIdleLeaveKernel<<<1, N_WORKERS_PER_DEVICE>>>(device);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(
        &profile, device, sizeof(CoreProfile), cudaMemcpyDeviceToHost));
    assert(profile.sbw.all_workers_idle_ns == 100u);
    assert(profile.sbw.all_workers_idle_longest_ns == 100u);
    assert(profile.sbw.all_workers_idle_entries == 1u);
    assert(profile.sbw.idle_workers_state.load(cuda::memory_order_relaxed) == 0u);

    profile.capture_end_ns = 50u;
    profile.scoreboards[0].current_active_workers.store(
        0u, cuda::memory_order_relaxed);
    CUDA_OK(cudaMemcpy(
        device, &profile, sizeof(CoreProfile), cudaMemcpyHostToDevice));
    ActivityCaptureBoundaryKernel<<<1, 1>>>(device);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(
        &profile, device, sizeof(CoreProfile), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaFree(device));
    assert(profile.scoreboards[0].current_active_workers.load(
               cuda::memory_order_relaxed) == 0u);
    assert(profile.scoreboards[0].peak_active_workers == 1u);

    // Exercise the packed CAS with the production fleet entering concurrently.
    std::memset(&profile, 0, sizeof(CoreProfile));
    profile.schema_version = CORE_PROFILE_SCHEMA_VERSION;
    profile.mode.store(
        (uint32_t)CoreProfileMode::Aggregate, cuda::memory_order_relaxed);
    profile.capture_start_ns = 100u;
    profile.sbw.idle_workers_state.store(0u, cuda::memory_order_relaxed);
    CUDA_OK(cudaMalloc(&device, sizeof(CoreProfile)));
    CUDA_OK(cudaMemcpy(
        device, &profile, sizeof(CoreProfile), cudaMemcpyHostToDevice));
    ConcurrentIdleBoundaryKernel<<<1, N_WORKERS_PER_DEVICE>>>(device);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(
        &profile, device, sizeof(CoreProfile), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaFree(device));
    assert(profile.sbw.all_workers_idle_ns == 500u);
    assert(profile.sbw.all_workers_idle_longest_ns == 500u);
    assert(profile.sbw.all_workers_idle_entries == 1u);
    assert(profile.sbw.idle_workers_state.load(cuda::memory_order_relaxed) ==
           (uint32_t)N_WORKERS_PER_DEVICE);
    assert(profile.capture_end_ns == 800u);

    // A delayed sidecar writer and the resetter run concurrently. The resetter
    // may replace data only after the writer acknowledges, and the writer must
    // remain paused until that replacement releases it.
    std::memset(&profile, 0, sizeof(CoreProfile));
    profile.schema_version = CORE_PROFILE_SCHEMA_VERSION;
    profile.reset_epoch.store(1u, cuda::memory_order_relaxed);
    profile.reset_pause.store(1u, cuda::memory_order_relaxed);
    CUDA_OK(cudaMalloc(&device, sizeof(CoreProfile)));
    CUDA_OK(cudaMemcpy(
        device, &profile, sizeof(CoreProfile), cudaMemcpyHostToDevice));
    cudaStream_t writer_stream = nullptr;
    cudaStream_t reset_stream = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&writer_stream, cudaStreamNonBlocking));
    CUDA_OK(cudaStreamCreateWithFlags(&reset_stream, cudaStreamNonBlocking));
    DelayedProfileWriterKernel<<<1, 1, 0, writer_stream>>>(device);

    uint32_t* host_acks = nullptr;
    CUDA_OK(cudaMallocHost(&host_acks, sizeof(uint32_t)));
    *host_acks = 0u;
    for (uint32_t poll = 0u; poll < 10000u && *host_acks == 0u; poll++) {
        CUDA_OK(cudaMemcpyAsync(
            host_acks,
            reinterpret_cast<const char*>(device) + offsetof(CoreProfile, reset_acks),
            sizeof(uint32_t), cudaMemcpyDeviceToHost, reset_stream));
        CUDA_OK(cudaStreamSynchronize(reset_stream));
    }
    assert(*host_acks == 1u);
    CUDA_OK(cudaFreeHost(host_acks));

    const CoreDurationAggregate reset_aggregate{};
    const uint32_t reset_release = 0u;
    CUDA_OK(cudaMemcpyAsync(
        reinterpret_cast<char*>(device) + offsetof(CoreProfile, issuer) +
            offsetof(CoreIssuerProfile, phase) +
            (uint32_t)CoreIssuerPhase::SinkClaim * sizeof(CoreDurationAggregate),
        &reset_aggregate, sizeof(reset_aggregate), cudaMemcpyHostToDevice,
        reset_stream));
    CUDA_OK(cudaMemcpyAsync(
        reinterpret_cast<char*>(device) + offsetof(CoreProfile, reset_pause),
        &reset_release, sizeof(reset_release), cudaMemcpyHostToDevice,
        reset_stream));
    CUDA_OK(cudaStreamSynchronize(reset_stream));
    CUDA_OK(cudaStreamSynchronize(writer_stream));
    CUDA_OK(cudaStreamDestroy(writer_stream));
    CUDA_OK(cudaStreamDestroy(reset_stream));
    CUDA_OK(cudaMemcpy(
        &profile, device, sizeof(CoreProfile), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaFree(device));
    assert(profile.reset_acks.load(cuda::memory_order_relaxed) == 1u);
    assert(profile.reset_pause.load(cuda::memory_order_relaxed) == 0u);
    assert(profile.issuer.phase[(uint32_t)CoreIssuerPhase::SinkClaim].count == 0u);
    assert(profile.issuer.phase[(uint32_t)CoreIssuerPhase::SinkClaim].total_ns == 0u);

    std::puts("core_profile_test: PASS");
    return 0;
}
