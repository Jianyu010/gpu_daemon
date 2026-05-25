#ifndef HOST_SCHEDULER_CUH
#define HOST_SCHEDULER_CUH

#include <memory>
#include <thread>
#include <chrono>
#include <cstdio>
#include <vector>

#include "device_agent.cuh"
#include "coordinate_daemons.cuh"

class HostScheduler {
public:
    HostScheduler() = default;
    ~HostScheduler();

    // gpu_ids: array of N_DEVICES physical GPU indices, mapping logical 0..N_DEVICES-1
    bool Initialize(const int* gpu_ids);
    void LaunchAll();
    void WaitForStop();
    void Shutdown();

    bool IsAllStopped() const;

    void CheckInputBufferStatus();
    void CheckOutputBufferStatus();
    void CheckTokenQueueStatus();
    void CheckHelpCoordStatus();
    void CheckRouterMapStatus();
    void PrintFinalStatus();

    HostCommandResult set_pipeline(
        const std::vector<StageDirective>& stages,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));
    HostCommandResult update_directive(
        uint32_t stage_idx,
        const StageDirective& directive,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));

    // Phase 3B / Task 8: scan every device for the first B_READY TokenOutBuffer
    // and DtoH-copy its output[0] into *out_value. Returns true on success, the
    // device index in *out_device_idx (if non-null). Used by the
    // TAPID_PHASE3_TWO_PIPELINE exercise to verify FuncType switches change the
    // observed output value (MatrixSum -> ~2.0, Gemm -> ~EXPERT_DIM_0).
    bool SampleFirstReadyOutput(float* out_value, int* out_device_idx = nullptr);

private:
    void EnablePeerAccess();
    void AllocateSharedRouterMap();
    void WireUpCrossDevicePointers();
    void StartMemcpyMonitors();
    void StartDataFeeder();

    int                          gpu_ids_[N_DEVICES]{};
    std::unique_ptr<DeviceAgent> agents_[N_DEVICES];
    cudaStream_t                 streams_[N_DEVICES]{};

    // Shared ExpertRouterMap — one pinned-mapped copy; all devices write own column, host reads
    ExpertRouterMap*             h_router_map_{nullptr};

    // Dedicated streams for cudaMemcpyPeerAsync per device
    cudaStream_t                 memcpy_streams_[N_DEVICES]{};

    // Centralized data feeder — routes token batches to target devices via router_map
    float*       h_feed_data_{nullptr};
    std::thread  data_feeder_thread_;
};

#endif // HOST_SCHEDULER_CUH
