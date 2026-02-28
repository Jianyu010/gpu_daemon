#ifndef HOST_MAIN_CUH
#define HOST_MAIN_CUH

#include <atomic>
#include <chrono>
#include <cuda_runtime.h>
#include <iostream>
#include <thread>
#include <vector>

#include "buffer_types.cuh"
#include "daemons.cuh"
#include "workers.cuh"

#ifdef ScoreBoard
    #error "ScoreBoard is defined as a macro!"
#endif

// ============================================
// Daemon Kernel - 128 threads, 2 blocks (Issuer + Watcher)
// ============================================
__global__ void __launch_bounds__(256, 1) daemon_kernel(
    JobQueue* jq,
    ScoreBoard* sb[], size_t sb_size,
    TokenInBuffer* ti[], size_t ti_size,
    TokenOutBuffer* to[], size_t to_size,
    DaemonStatus* ds,
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag
);

// ============================================
// Worker Kernel - 16x16 blocks, 150 blocks
// ============================================
__global__ void __launch_bounds__(256, 1) worker_kernel(
    JobQueue* jq,
    WorkerStatusBoard* wsb,
    ExpertMapLocal* eml,
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag
);

__global__ void __launch_bounds__(256, 1) omni_entry (
    JobQueue* jq,
    ScoreBoard* sb[], size_t sb_size,
    TokenInBuffer* ti[], size_t ti_size,
    TokenOutBuffer* to[], size_t to_size,
    DaemonStatus* ds,
    ScoreBoardWatcherStatus* sbws,
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag,
    WorkerStatusBoard* wsb,
    ExpertMapLocal* eml
);

class HostToDeviceCommunicator {
public:
    HostToDeviceCommunicator(int gpu);
    ~HostToDeviceCommunicator();

    bool Initialize();
    void LaunchKernels(cudaStream_t ws, cudaStream_t ds);
    void StartMoveIn();
    void StartMoveOut();

    bool IsMoveInRunning() const { return move_in_running_.load(); }
    bool IsMoveOutRunning() const { return move_out_running_.load(); }
    void CheckInputBufferStatus();
    void CheckOutputBufferStatus(); 
    void CheckJobQueueInfo();
    void CheckDaemonStatus();
    void CheckWorkerStatus();
    void CheckScoreBoardStatus();
    void CheckScoreBoardWatcherStatus();

    void PrintInputBuffers();
    void PrintOutputBuffers();

    uint32_t IsStopped() const { return (*h_stopFlag_).load(cuda::memory_order_relaxed); };

private:

    bool DeviceMemAlloc();

    void CreateExperts();
    void MonitorAndMoveDataToDevice();
    void MonitorAndMoveDataToHost();

    void MoveDataToDevice(float* dst);
    void MoveDataToHostAndCompare(float* src, size_t buf_size);
    void CompareResults(const float* data, float target, size_t n);

    void StopAllThreads();

    int gpu_;
    uint32_t nDevices_ = 1; // let's do 1 for now

    // per device memory allocation
    TokenInBuffer* h_tib_[N_TOKEN_BUFFER];
    TokenInBuffer* d_tib_container_[N_TOKEN_BUFFER]; // host pointer that holds the device pointers
    TokenInBuffer** d_tib_ = nullptr;
    TokenOutBuffer* h_tob_[N_TOKEN_BUFFER];
    TokenOutBuffer* d_tob_container_[N_TOKEN_BUFFER];
    TokenOutBuffer** d_tob_ = nullptr;

    ExpertMapLocal* d_expMapLocal_;

    float* d_matrices_;
    float* d_inBuf_[N_TOKEN_BUFFER];
    float* d_outBuf_[N_TOKEN_BUFFER];

    int32_t h_expert_ids_[N_LOCAL_EXPERT_PER_DEVICE];
    size_t h_expert_offsets_[N_LOCAL_EXPERT_PER_DEVICE];
    float* h_matrices_;

    JobQueue* h_jq_;
    JobQueue* d_jq_;
    ScoreBoard* h_sb_[N_TOKEN_BUFFER];
    ScoreBoard* d_sb_container_[N_TOKEN_BUFFER];
    ScoreBoard** d_sb_ = nullptr;
    DaemonStatus* h_ds_;
    DaemonStatus* d_ds_;
    WorkerStatusBoard* h_wsb_;
    WorkerStatusBoard* d_wsb_;

    ScoreBoardWatcherStatus* h_sbws_;
    ScoreBoardWatcherStatus* d_sbws_;

    cuda::atomic<uint32_t, cuda::thread_scope_system>* h_stopFlag_{0};
    cuda::atomic<uint32_t, cuda::thread_scope_system>* d_stopFlag_{0};

    std::thread move_in_thread_;
    std::thread move_out_thread_;

    std::atomic<bool> move_in_running_{false};
    std::atomic<bool> move_out_running_{false};
};

#endif
