#ifndef HOST_MAIN_CUH
#define HOST_MAIN_CUH

#include <atomic>
#include <chrono>
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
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

// omni_entry block layout:
//   block 0               – JobIssuer
//   block 1               – ScoreBoardWatcher
//   block 2               – ReportBusyStatus  (NEW)
//   blocks 3 .. 3+N_WORKERS_PER_DEVICE-1 – Workers
__global__ void __launch_bounds__(256, 1) omni_entry (
    JobQueue* jq,
    ScoreBoard* sb[], size_t sb_size,
    TokenInBuffer* ti[], size_t ti_size,
    TokenOutBuffer* to[], size_t to_size,
    DaemonStatus* ds,
    ScoreBoardWatcherStatus* sbws,
    BusyStatusReport* bsr,
    BusyWatcherStatus* bws,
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
    // Starts the host-side BusyWatcher thread.  Mirrors StartMoveOut: runs
    // MonitorBusyAndLaunchOnNewDevice() in a loop until stop_flag is set.
    void StartBusyWatcher();

    bool IsMoveInRunning()      const { return move_in_running_.load(); }
    bool IsMoveOutRunning()     const { return move_out_running_.load(); }
    bool IsBusyWatcherRunning() const { return busy_watcher_running_.load(); }
    void CheckInputBufferStatus();
    void CheckOutputBufferStatus();
    void CheckJobQueueInfo();
    void CheckDaemonStatus();
    void CheckWorkerStatus();
    void CheckScoreBoardStatus();
    void CheckScoreBoardWatcherStatus();
    void CheckBusyWatcherStatus();

    void PrintInputBuffers();
    void PrintOutputBuffers();

    uint32_t IsStopped() const { return (*h_stopFlag_).load(cuda::memory_order_relaxed); };
    // Propagate stop to this device and any cascaded next device.
    void Stop();

private:

    bool DeviceMemAlloc();

    void CreateExperts();
    void MonitorAndMoveDataToDevice();
    void MonitorAndMoveDataToHost();
    // Host thread body: polls bsr->triggered; when set, resets it and calls
    // LaunchOnNewDevice().  Mirrors MonitorAndMoveDataToHost in pattern.
    void MonitorBusyAndLaunchOnNewDevice();
    // Creates, initialises, and launches a full HostToDeviceCommunicator on
    // device `device_id`.  Also starts all its host threads.
    void LaunchOnNewDevice(int device_id);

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

    // BusyStatusReport: device writes, host reads (pinned mapped memory).
    BusyStatusReport* h_bsr_{nullptr};
    BusyStatusReport* d_bsr_{nullptr};

    // BusyWatcherStatus: observability for the ReportBusyStatus daemon.
    BusyWatcherStatus* h_bws_{nullptr};
    BusyWatcherStatus* d_bws_{nullptr};

    cuda::atomic<uint32_t, cuda::thread_scope_system>* h_stopFlag_{0};
    cuda::atomic<uint32_t, cuda::thread_scope_system>* d_stopFlag_{0};

    std::thread move_in_thread_;
    std::thread move_out_thread_;
    std::thread busy_watcher_thread_;

    std::atomic<bool> move_in_running_{false};
    std::atomic<bool> move_out_running_{false};
    std::atomic<bool> busy_watcher_running_{false};

    // Communicator for the next device, created when busy is detected.
    std::unique_ptr<HostToDeviceCommunicator> next_device_comm_;
    // Streams owned by this communicator when launched via LaunchOnNewDevice.
    cudaStream_t ws_{0};
    cudaStream_t ds_{0};
    bool owns_streams_{false};
};

#endif
