#ifndef HOST_SCHEDULER_CUH
#define HOST_SCHEDULER_CUH

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#include "device_agent.cuh"
#include "coordinate_daemons.cuh"
#include "result_store.cuh"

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

    // Submit a token batch for inference. Copies data, returns immediately.
    // expert_hint routes to an eligible device; ignored if expert has no device mapping.
    void SubmitToken(uint64_t request_id, const float* data,
                     size_t n_elements, uint32_t expert_hint);

    // Block until request_id result is ready or timeout fires.
    // Returns empty vector on timeout. One-shot: entry removed on success.
    std::vector<float> FetchResult(uint64_t request_id,
                                   std::chrono::milliseconds timeout =
                                       std::chrono::milliseconds(5000));

    // Activate self-test mode: generates synthetic SubmitToken calls with
    // TEST_INPUT_VALUE data and auto-incrementing request_ids.
    void StartSelfTest();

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
    void StartFeederThread();    // always started by LaunchAll; drains feeder_queue_

    // Route data to shortest-queue eligible device. Called by DataFeeder thread.
    void RouteToDevice(uint64_t request_id, const float* data,
                       size_t n_elements, uint32_t expert_hint);

    int                          gpu_ids_[N_DEVICES]{};
    std::unique_ptr<DeviceAgent> agents_[N_DEVICES];
    cudaStream_t                 streams_[N_DEVICES]{};

    ExpertRouterMap*             h_router_map_{nullptr};
    cudaStream_t                 memcpy_streams_[N_DEVICES]{};

    // Shared result store — all DeviceAgents write here; callers FetchResult from here
    ResultStore                  result_store_;

    // Feeder queue: SubmitToken pushes here; DataFeeder thread drains
    struct FeedRequest {
        uint64_t          request_id;
        std::vector<float> data;
        uint32_t          expert_hint;
    };
    std::queue<FeedRequest>  feeder_queue_;
    std::mutex               feeder_mutex_;
    std::condition_variable  feeder_cv_;
    bool                     feeder_stop_{false};

    std::thread  feeder_thread_;
    std::thread  self_test_thread_;
    std::atomic<uint64_t> next_auto_id_{0};
};

#endif // HOST_SCHEDULER_CUH
