#include <atomic>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <thread>
#include <cmath>
#include <limits>

#include "auxiliary.cuh"
#include "host_main.cuh"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

HostToDeviceCommunicator::HostToDeviceCommunicator(int gpu): gpu_(gpu)
{
    CUDA_CHECK(cudaSetDevice(gpu_));
}

HostToDeviceCommunicator::~HostToDeviceCommunicator()
{
    printf("[Host] entered destructor\n");

    int current_device;
    cudaError_t err = cudaGetDevice(&current_device);
    printf("[Host] current device: %d (error: %s)\n", current_device, cudaGetErrorString(err));
    
    printf("[Host] expected device: %d\n", gpu_);
    
    if (current_device != gpu_) {
        printf("[Host] switching to device %d\n", gpu_);
        cudaSetDevice(gpu_);
    }

    // CUDA_CHECK(cudaFree(d_jq_));
    // CUDA_CHECK(cudaFree(d_ds_));
    // CUDA_CHECK(cudaFree(d_wsb_));
    // CUDA_CHECK(cudaFree(d_stopFlag_));

    // Destroy streams we own (created for cascaded-device launch).
    if (owns_streams_) {
        cudaStreamDestroy(ws_);
        cudaStreamDestroy(ds_);
        printf("[Host] streams destroyed for device %d\n", gpu_);
    }

    cudaPointerAttributes attr;
    err = cudaPointerGetAttributes(&attr, d_matrices_);
    printf("[Host] d_matrices_=%p attributes: type=%d device=%d (error: %s)\n",
           d_matrices_, attr.type, attr.device, cudaGetErrorString(err));
    cudaGetLastError();

    printf("[Host] attempting cudaFree...\n");
    cudaFree(d_matrices_);
    printf("[Host] d_matrices_ freed\n");
    free(h_matrices_);

    printf("[Host] h_matrices_ freed\n");
    for (int i = 0; i < N_TOKEN_BUFFER; i++) {
    //     CUDA_CHECK(cudaFree(d_tib_container_[i]));
    //     CUDA_CHECK(cudaFree(d_tob_container_[i]));
        cudaFree(d_inBuf_[i]);
        cudaFree(d_outBuf_[i]);
    //     CUDA_CHECK(cudaFree(d_sb_container_[i]));
    }
    printf("[Host] d_inBuf_ and d_outBuf_ freed\n");
    cudaFree(d_tib_);
    cudaFree(d_tob_);
    cudaFree(d_sb_);

    StopAllThreads();
}

bool HostToDeviceCommunicator::Initialize()
{
    std::cout << "Initializing communicator..." << std::endl;
    if (!DeviceMemAlloc())
    {
        std::cerr << "Failed to allocate device memory" << std::endl;
        return false;
    }

    std::cout << "Initialization complete" << std::endl;
    return true;
}

void HostToDeviceCommunicator::LaunchKernels(cudaStream_t ws, cudaStream_t ds)
{
    // daemon_kernel<<<2, 128, 0, ds>>>(
    //     d_jq_,
    //     d_sb_, N_TOKEN_BUFFER,
    //     d_tib_, N_TOKEN_BUFFER,
    //     d_tob_, N_TOKEN_BUFFER,
    //     d_ds_,
    //     d_stopFlag_
    // );

    // dim3 worker_block(16, 16);
    // worker_kernel<<<N_WORKERS_PER_DEVICE, worker_block, 0, ws>>>(
    //     d_jq_, d_wsb_, d_expMapLocal_, d_stopFlag_
    // );

    dim3 worker_block(16, 16);
    // Block layout: 0=JobIssuer, 1=ScoreBoardWatcher, 2=ReportBusyStatus,
    //               3..N_WORKERS_PER_DEVICE+2 = Workers
    omni_entry<<<N_WORKERS_PER_DEVICE + 3, worker_block, 0, ds>>> (
        d_jqs_, N_WORKERS_PER_DEVICE,
        d_sb_, N_TOKEN_BUFFER,
        d_tib_, N_TOKEN_BUFFER,
        d_tob_, N_TOKEN_BUFFER,
        d_ds_,
        d_sbws_,
        d_bsr_,
        d_bws_,
        d_stopFlag_,
        d_wsb_,
        d_expMapLocal_
    );
}

void HostToDeviceCommunicator::CheckInputBufferStatus()
{
    BufferStatus bs;
    for (int i = 0; i < N_TOKEN_BUFFER; i ++) {
        bs = h_tib_[i]->status.load(cuda::memory_order_acquire);
        printf("[Buffer] Input Buffer #%d at status %s\n", i, BufferStatusToString(bs));
    }
}

void HostToDeviceCommunicator::CheckOutputBufferStatus()
{
    BufferStatus bs;
    for (int i = 0; i < N_TOKEN_BUFFER; i ++) {
        bs = h_tob_[i]->status.load(cuda::memory_order_acquire);
        printf("[Buffer] Output Buffer #%d at status %s\n", i, BufferStatusToString(bs));
    }
}

void HostToDeviceCommunicator::CheckJobQueueInfo()
{
    JobQueue h_jq;
    CUDA_CHECK(cudaMemcpy(&h_jq, d_jq_container_[0], sizeof(JobQueue), cudaMemcpyDeviceToHost));
    printf("[JobQueue 0/%zu] capacity=%u | head=%u | tail=%u | count=%u\n",
        N_WORKERS_PER_DEVICE,
        h_jq.capacity,
        h_jq.head.load(cuda::memory_order_relaxed),
        h_jq.tail.load(cuda::memory_order_relaxed),
        h_jq.count.load(cuda::memory_order_relaxed));
}

void HostToDeviceCommunicator::CheckDaemonStatus()
{
    printf("[Daemon] status %s, return code %s\n", 
        DaemonStatusFlagsToString(h_ds_->status.load(cuda::memory_order_relaxed)),
        DaemonReturnCodeToString(h_ds_->return_code.load(cuda::memory_order_relaxed)));
    printf("[Daemon] HeartBeat %lu\n", h_ds_->heartbeat.load(cuda::memory_order_relaxed));
}

void HostToDeviceCommunicator::CheckWorkerStatus()
{
    WorkerStatusBoard h_wsb;
    CUDA_CHECK(cudaMemcpy(&h_wsb, d_wsb_, sizeof(WorkerStatusBoard), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 3; i++){
        printf("[Worker%d] status %s, return code %s\n",
            i,
            WorkerStatusFlagsToString(h_wsb[i].status.load(cuda::memory_order_relaxed)),
            WorkerReturnCodeToString(h_wsb[i].return_code.load(cuda::memory_order_relaxed)));
        printf("[Worker] HeartBeat %lu\n", h_wsb[i].heartbeat.load(cuda::memory_order_relaxed));
    }
}

void HostToDeviceCommunicator::CheckScoreBoardStatus()
{
  for (int i = 0; i < N_TOKEN_BUFFER; i++) {
      ScoreBoard* sb = h_sb_[i];
      
      uint32_t jobs_expected = sb->n_jobs_expected.load(cuda::memory_order_relaxed);
      uint32_t jobs_published = sb->n_jobs_published.load(cuda::memory_order_relaxed);
      uint32_t jobs_finished = sb->n_jobs_finished.load(cuda::memory_order_relaxed);
      
      char workers_str[64] = {0};
      int pos = 0;
      for (int w = 0; w < N_WORKERS_PER_DEVICE && pos < 60; w++) {
          if (sb->active_workers[w]) {
              pos += sprintf(workers_str + pos, "%d,", w);
          }
      }
      if (pos > 0) workers_str[pos-1] = '\0'; 
      
      printf("[ScoreBoard] #%d | epoch=%d | in_use=%u | jobs=%u/%u/%u | workers=[%s]\n",
          i,
          sb->epoch_id,
          sb->in_use.load(),
          jobs_finished,
          jobs_published,
          jobs_expected,
          workers_str[0] ? workers_str : "none");
  }
}

void HostToDeviceCommunicator::CheckBusyWatcherStatus()
{
    BusyWatcherStatus h_bws;
    CUDA_CHECK(cudaMemcpy(&h_bws, d_bws_, sizeof(BusyWatcherStatus), cudaMemcpyDeviceToHost));
    auto status      = h_bws.status.load(cuda::memory_order_relaxed);
    auto heartbeat   = h_bws.heartbeat.load(cuda::memory_order_relaxed);
    auto n_triggered = h_bws.n_triggered.load(cuda::memory_order_relaxed);
    auto triggered   = h_bsr_->triggered.load(cuda::memory_order_acquire);

    printf("[BusyWatcher] device=%d | status: %s | heartbeat: %lu | n_triggered: %u | flag: %u\n",
           gpu_, BusyWatcherFlagsToString(status), heartbeat, n_triggered, triggered);
}

void HostToDeviceCommunicator::CheckScoreBoardWatcherStatus()
{
    ScoreBoardWatcherStatus h_sbws;
    CUDA_CHECK(cudaMemcpy(&h_sbws, d_sbws_, sizeof(ScoreBoardWatcherStatus), cudaMemcpyDeviceToHost));
    auto status = h_sbws.status.load(cuda::memory_order_relaxed);
    auto heartbeat = h_sbws.heartbeat.load(cuda::memory_order_relaxed);
    auto sb_id = h_sbws.scoreboard_id.load(cuda::memory_order_relaxed);

    auto finished = h_sbws.n_jobs_finished.load(cuda::memory_order_relaxed);
    auto expected = h_sbws.n_jobs_expected.load(cuda::memory_order_relaxed);
    auto in_use = h_sbws.in_use.load(cuda::memory_order_relaxed);
    auto workers_sum = h_sbws.active_workers_sum.load(cuda::memory_order_relaxed);
    auto check_result = h_sbws.check_result.load(cuda::memory_order_relaxed);

    printf("[ScoreBoardWatcher] status: %s | heartbeat: %lu | current_sb: %u\n",
           ScoreBoardWatcherStatusFlagsToString(status), heartbeat, sb_id);
    
    printf("  [CheckJobDone Debug] finished=%u expected=%u in_use=%u workers_zero=%s result=%s\n",
           finished, expected, in_use,
           workers_sum == 0 ? "true" : "false",
           check_result ? "TRUE" : "FALSE");
    
    printf("  [Conditions Analysis]\n");
    if (finished != expected) 
        printf("    ❌ n_jobs_finished(%u) != n_jobs_expected(%u)\n", finished, expected);
    else 
        printf("    ✅ n_jobs_finished == n_jobs_expected (%u)\n", finished);
        
    if (in_use != 1) 
        printf("    ❌ in_use != 1 (actual: %u)\n", in_use);
    else 
        printf("    ✅ in_use == 1\n");
        
    if (expected == 0) 
        printf("    ❌ n_jobs_expected == 0\n");
    else 
        printf("    ✅ n_jobs_expected > 0 (%u)\n", expected);
        
    if (workers_sum != 0) 
        printf("    ❌ active_workers not all zero (sum_check: %u)\n", workers_sum);
    else 
        printf("    ✅ active_workers all zero\n");
}

void HostToDeviceCommunicator::PrintInputBuffers()
{
    const int n_print = 10;
    float h_temp[10]; 
    
    for (int i = 0; i < N_TOKEN_BUFFER; i++) {
        CUDA_CHECK(cudaMemcpy(h_temp, d_inBuf_[i], n_print * sizeof(float), 
                   cudaMemcpyDeviceToHost));
        
        printf("Input Buffer %d: ", i);
        for (int j = 0; j < n_print; j++) {
            printf("%.4f ", h_temp[j]);
        }
        printf("\n");
    }
}

void HostToDeviceCommunicator::PrintOutputBuffers()
{
    const int n_print = 10;
    float h_temp[10]; 
    
    for (int i = 0; i < N_TOKEN_BUFFER; i++) {
        CUDA_CHECK(cudaMemcpy(h_temp, d_outBuf_[i], n_print * sizeof(float), 
                   cudaMemcpyDeviceToHost));
        
        printf("Output Buffer %d: ", i);
        for (int j = 0; j < n_print; j++) {
            printf("%.4f ", h_temp[j]);
        }
        printf("\n");
    }
}

bool HostToDeviceCommunicator::DeviceMemAlloc()
{
    // create stop_flag buffer
    CUDA_CHECK(cudaHostAlloc((void**)&h_stopFlag_, sizeof(cuda::atomic<uint32_t, cuda::thread_scope_system>), 
        cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_stopFlag_, (void*)h_stopFlag_, 0));
    printf("[DeviceMemAlloc] stop flag set\n");

    // create InputBuffers as pinned mapped buffer
    for (int i = 0; i < N_TOKEN_BUFFER; i++) {
        CUDA_CHECK(cudaHostAlloc((void**)&h_tib_[i], sizeof(TokenInBuffer), cudaHostAllocMapped));
        memset(h_tib_[i], 0, sizeof(TokenInBuffer));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_tib_container_[i], (void*)h_tib_[i], 0));

        h_tib_[i]->epoch_id = -1;
        h_tib_[i]->expert = (uint32_t)N_LOCAL_EXPERT_PER_DEVICE + 1;
        h_tib_[i]->token_col_n = (uint32_t)EXPERT_DIM_1;
        h_tib_[i]->token_row_n = (uint32_t)EXPERT_DIM_0;
        h_tib_[i]->status.store(B_CLEANED, cuda::memory_order_release);
    }
    CUDA_CHECK(cudaMalloc(&d_tib_, N_TOKEN_BUFFER * sizeof(TokenInBuffer*)));
    CUDA_CHECK(cudaMemcpy(d_tib_, d_tib_container_, N_TOKEN_BUFFER * sizeof(TokenInBuffer*), cudaMemcpyHostToDevice));
    printf("[DeviceMemAlloc] input buffer info set\n");

    // create OutputBuffers as pinned mapped buffer
    for (int i = 0; i < N_TOKEN_BUFFER; i++) {
        CUDA_CHECK(cudaHostAlloc((void**)&h_tob_[i], sizeof(TokenOutBuffer), cudaHostAllocMapped));
        memset(h_tob_[i], 0, sizeof(TokenOutBuffer));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_tob_container_[i], (void*)h_tob_[i], 0));

        h_tob_[i]->epoch_id = -1;
        h_tob_[i]->expert = (uint32_t)N_LOCAL_EXPERT_PER_DEVICE + 1;
        h_tob_[i]->token_col_n = 0;
        h_tob_[i]->token_row_n = 0;
        h_tob_[i]->status.store(B_CLEANED, cuda::memory_order_release);
    }
    CUDA_CHECK(cudaMalloc(&d_tob_, N_TOKEN_BUFFER * sizeof(TokenOutBuffer*)));
    CUDA_CHECK(cudaMemcpy(d_tob_, d_tob_container_, N_TOKEN_BUFFER * sizeof(TokenOutBuffer*), cudaMemcpyHostToDevice));
    printf("[DeviceMemAlloc] output buffer info set\n");

    // create device-specific memories
    for (int i = 0; i < N_TOKEN_BUFFER; i++) {
        // prepare in and out buffer regions
        cudaMalloc(&d_inBuf_[i], BUFFER_SIZE);
        cudaMalloc(&d_outBuf_[i], BUFFER_SIZE);

        h_tib_[i]->matrix = d_inBuf_[i];
        h_tob_[i]->matrix = d_outBuf_[i];
    }
    printf("[DeviceMemAlloc] actual buffers set\n");

    // create expert map
    cudaMalloc(&d_expMapLocal_, sizeof(ExpertMapLocal));
    printf("[DeviceMemAlloc] expert map set\n");

    // create huge expert buffer. 
    CreateExperts();
    printf("[DeviceMemAlloc] host expert matrices generated\n");
    CUDA_CHECK(cudaMalloc(&d_matrices_, MATRIX_BYTES * N_LOCAL_EXPERT_PER_DEVICE));
    printf("[DeviceMemAlloc] device matrices pointer allocated on GPU\n");
    CUDA_CHECK(cudaMemcpy(d_matrices_, h_matrices_, N_LOCAL_EXPERT_PER_DEVICE * MATRIX_BYTES, cudaMemcpyHostToDevice));
    printf("[DeviceMemAlloc] matrices moved to GPU\n");
    
    // copy expert map info to device
    ExpertMapLocal h_expMapLocal{};
    h_expMapLocal.matrices = d_matrices_;
    for (int i = 0; i < N_LOCAL_EXPERT_PER_DEVICE; i++) {
        h_expMapLocal.ids[i] = h_expert_ids_[i];
        h_expMapLocal.offsets[i] = h_expert_offsets_[i];
    }
    
    CUDA_CHECK(cudaMemcpy(d_expMapLocal_, &h_expMapLocal, sizeof(ExpertMapLocal), cudaMemcpyHostToDevice));
    printf("[DeviceMemAlloc] expert map copied to device\n");

    // create job queue
    // JobQueue h_jq{};
    // h_jq.capacity = JOBQUEUE_CAPACITY;
    // h_jq.head = 0;
    // h_jq.tail = 0;
    // h_jq.count = 0;
    // cudaMalloc(&d_jq_, sizeof(JobQueue));
    // cudaMemcpy(d_jq_, &h_jq, sizeof(JobQueue), cudaMemcpyHostToDevice);
    {
        const size_t cap_offset = offsetof(JobQueue, capacity);
        const uint32_t cap = JOBQUEUE_CAPACITY;
        for (int i = 0; i < (int)N_WORKERS_PER_DEVICE; i++) {
            CUDA_CHECK(cudaMalloc(&d_jq_container_[i], sizeof(JobQueue)));
            CUDA_CHECK(cudaMemset(d_jq_container_[i], 0, sizeof(JobQueue)));
            CUDA_CHECK(cudaMemcpy((char*)d_jq_container_[i] + cap_offset, &cap, sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMalloc(&d_jqs_, N_WORKERS_PER_DEVICE * sizeof(JobQueue*)));
        CUDA_CHECK(cudaMemcpy(d_jqs_, d_jq_container_, N_WORKERS_PER_DEVICE * sizeof(JobQueue*), cudaMemcpyHostToDevice));
    }
    printf("[DeviceMemAlloc] JobQueues set (%zu workers)\n", N_WORKERS_PER_DEVICE);

    // create scoreboards
    // ScoreBoard h_sb{};
    // h_sb.epoch_id = -1;
    // h_sb.n_jobs_expected = 0;
    // h_sb.n_jobs_finished = 0;
    // h_sb.input = nullptr;
    // h_sb.output = nullptr;
    // h_sb.in_use = false;
    for (int i = 0; i < N_TOKEN_BUFFER; i++) {
        // cudaMalloc(&d_sb_[i], sizeof(ScoreBoard));
        // cudaMemcpy(d_sb_[i], &h_sb, sizeof(ScoreBoard), cudaMemcpyHostToDevice);
        CUDA_CHECK(cudaHostAlloc((void**)&h_sb_[i], sizeof(ScoreBoard), cudaHostAllocMapped));
        memset(h_sb_[i], 0, sizeof(ScoreBoard));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_sb_container_[i], (void*)h_sb_[i], 0));

        h_sb_[i]->epoch_id = -1;
        h_sb_[i]->n_jobs_expected = 0;
        h_sb_[i]->n_jobs_finished = 0;
        h_sb_[i]->input = nullptr;
        h_sb_[i]->output = nullptr;
        h_sb_[i]->in_use = false;
    }
    CUDA_CHECK(cudaMalloc(&d_sb_, N_TOKEN_BUFFER * sizeof(ScoreBoard*)));
    CUDA_CHECK(cudaMemcpy(d_sb_, d_sb_container_, N_TOKEN_BUFFER * sizeof(ScoreBoard*), cudaMemcpyHostToDevice));
    printf("[DeviceMemAlloc] Scoreboards set\n");

    // create daemon status
    // cudaMalloc(&d_ds_, sizeof(DaemonStatus));
    // DaemonStatus h_ds{};
    // cudaMemcpy(d_ds_, &h_ds, sizeof(DaemonStatus), cudaMemcpyHostToDevice);
    CUDA_CHECK(cudaHostAlloc((void**)&h_ds_, sizeof(DaemonStatus), cudaHostAllocMapped));
    memset(h_ds_, 0, sizeof(DaemonStatus));
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_ds_, (void*)h_ds_, 0));
    printf("[DeviceMemAlloc] Daemon status set\n");

    // create worker status
    // cudaMalloc(&d_wsb_, sizeof(WorkerStatusBoard));
    // WorkerStatusBoard h_wsb{};
    // cudaMemcpy(d_wsb_, &h_wsb, sizeof(WorkerStatusBoard), cudaMemcpyHostToDevice);
    CUDA_CHECK(cudaMalloc(&d_wsb_, sizeof(WorkerStatusBoard)));
    CUDA_CHECK(cudaMemset(d_wsb_, 0, sizeof(WorkerStatusBoard)));
    printf("[DeviceMemAlloc] WorkerStatusBoard set\n");

    CUDA_CHECK(cudaMalloc(&d_sbws_, sizeof(ScoreBoardWatcherStatus)));
    CUDA_CHECK(cudaMemset(d_sbws_, 0, sizeof(ScoreBoardWatcherStatus)));
    printf("[DeviceMemAlloc] ScoreBoardWatcherStatus set\n");

    // BusyStatusReport: device ReportBusyStatus daemon writes; host BusyWatcher reads.
    CUDA_CHECK(cudaHostAlloc((void**)&h_bsr_, sizeof(BusyStatusReport), cudaHostAllocMapped));
    memset(h_bsr_, 0, sizeof(BusyStatusReport));
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_bsr_, (void*)h_bsr_, 0));
    printf("[DeviceMemAlloc] BusyStatusReport set\n");

    // BusyWatcherStatus: observability for the device daemon.
    CUDA_CHECK(cudaMalloc(&d_bws_, sizeof(BusyWatcherStatus)));
    CUDA_CHECK(cudaMemset(d_bws_, 0, sizeof(BusyWatcherStatus)));
    printf("[DeviceMemAlloc] BusyWatcherStatus set\n");

    return true;
}

void HostToDeviceCommunicator::StartMoveIn() {
    if (move_in_running_.exchange(true)) {
        std::cerr << "MoveIn thread already running!" << std::endl;
        return;
    }
    
    move_in_thread_ = std::thread([this]() {
        #ifdef __linux__
        pthread_setname_np(pthread_self(), "DataMoveIn");
        #endif
        
        std::cout << "MoveIn thread started" << std::endl;
        
        while ((*h_stopFlag_).load() == 0) {
            MonitorAndMoveDataToDevice();
            // std::this_thread::sleep_for(std::chrono::microseconds(1));
        }
        
        std::cout << "MoveIn thread stopping" << std::endl;
        move_in_running_.store(false);
    });
}

void HostToDeviceCommunicator::StartMoveOut() {
    if (move_out_running_.exchange(true)) {
        std::cerr << "MoveOut thread already running!" << std::endl;
        return;
    }
    
    move_out_thread_ = std::thread([this]() {
        #ifdef __linux__
        pthread_setname_np(pthread_self(), "DataMoveOut");
        #endif

        std::cout << "MoveOut thread started" << std::endl;
        
        while ((*h_stopFlag_).load() == 0) {
            MonitorAndMoveDataToHost();
            // std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        
        std::cout << "MoveOut thread stopping" << std::endl;
        move_out_running_.store(false);
    });
}

void HostToDeviceCommunicator::StartBusyWatcher() {
    if (busy_watcher_running_.exchange(true)) {
        std::cerr << "BusyWatcher thread already running!" << std::endl;
        return;
    }

    busy_watcher_thread_ = std::thread([this]() {
        #ifdef __linux__
        pthread_setname_np(pthread_self(), "BusyWatcher");
        #endif

        std::cout << "[BusyWatcher] thread started on device " << gpu_ << std::endl;

        while ((*h_stopFlag_).load() == 0) {
            MonitorBusyAndLaunchOnNewDevice();
        }

        std::cout << "[BusyWatcher] thread stopping on device " << gpu_ << std::endl;
        busy_watcher_running_.store(false);
    });
}

void HostToDeviceCommunicator::MonitorBusyAndLaunchOnNewDevice() {
    while ((*h_stopFlag_).load(cuda::memory_order_relaxed) == 0) {
        if (h_bsr_->triggered.load(cuda::memory_order_acquire) == 1) {
            int next_device = gpu_ + 1;

            if (nDevices_ < (int)N_DEVICES && next_device_comm_ == nullptr) {
                printf("[BusyWatcher] Device %d sustained busy — launching system on device %d\n",
                       gpu_, next_device);
                // Acknowledge (reset) the flag before launching so the device
                // daemon can continue opening fresh windows without re-triggering.
                h_bsr_->triggered.store(0u, cuda::memory_order_release);
                LaunchOnNewDevice(next_device);
                nDevices_ += 1;
            } else {
                // Either no more devices or already launched; just clear the flag.
                h_bsr_->triggered.store(0u, cuda::memory_order_release);
                if (next_device >= (int)N_DEVICES) {
                    printf("[BusyWatcher] Device %d busy but no more devices available (N_DEVICES=%zu)\n",
                           gpu_, N_DEVICES);
                }
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

void HostToDeviceCommunicator::LaunchOnNewDevice(int device_id) {
    printf("[Host] Launching full system on device %d\n", device_id);

    CUDA_CHECK(cudaSetDevice(device_id));

    next_device_comm_ = std::make_unique<HostToDeviceCommunicator>(device_id);
    if (!next_device_comm_->Initialize()) {
        fprintf(stderr, "[Host] Failed to initialize communicator for device %d\n", device_id);
        next_device_comm_.reset();
        CUDA_CHECK(cudaSetDevice(gpu_));
        return;
    }

    // Create streams on the new device; the new communicator owns them.
    CUDA_CHECK(cudaStreamCreateWithFlags(&next_device_comm_->ws_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&next_device_comm_->ds_, cudaStreamNonBlocking));
    next_device_comm_->owns_streams_ = true;

    next_device_comm_->LaunchKernels(next_device_comm_->ws_, next_device_comm_->ds_);
    next_device_comm_->StartMoveIn();
    next_device_comm_->StartMoveOut();
    next_device_comm_->StartBusyWatcher();

    printf("[Host] System launched on device %d\n", device_id);

    // Switch back to original device context.
    CUDA_CHECK(cudaSetDevice(gpu_));
}

void HostToDeviceCommunicator::Stop() {
    if (h_stopFlag_) {
        h_stopFlag_->store(1u, cuda::memory_order_release);
    }
    if (next_device_comm_) {
        next_device_comm_->Stop();
    }
}

void HostToDeviceCommunicator::StopAllThreads() {

    if (move_in_thread_.joinable()) {
        move_in_thread_.join();
        std::cout << "MoveIn thread joined" << std::endl;
    }

    if (move_out_thread_.joinable()) {
        move_out_thread_.join();
        std::cout << "MoveOut thread joined" << std::endl;
    }

    if (busy_watcher_thread_.joinable()) {
        busy_watcher_thread_.join();
        std::cout << "BusyWatcher thread joined" << std::endl;
    }

    if (next_device_comm_) {
        next_device_comm_->StopAllThreads();
    }
}

void HostToDeviceCommunicator::CreateExperts()
{
    h_matrices_ =  new float[N_LOCAL_EXPERT_PER_DEVICE * EXPERT_DIM_0 * EXPERT_DIM_1]();
    fprintf(stderr, "Generating dummy expert contents on Host...\n");
    for (size_t i = 0; i < N_LOCAL_EXPERT_PER_DEVICE; i++) {
        size_t matrix_offset = i * EXPERT_DIM_0 * EXPERT_DIM_1;
        float expert_value = static_cast<float>(i+33);
        for (size_t j = 0; j < EXPERT_DIM_0 * EXPERT_DIM_1; j++) {
            h_matrices_[matrix_offset + j] = expert_value;
        }
        h_expert_ids_[i] = i + 33;
        h_expert_offsets_[i] = matrix_offset;
    }
}

void HostToDeviceCommunicator::MonitorAndMoveDataToDevice()
{
    printf("[DEBUG] MonitorAndMoveDataToDevice entered\n");
    fflush(stdout);

    while ((*h_stopFlag_).load(cuda::memory_order_relaxed) == 0) {
        // iterate over the token in buffers and fill data into the CLEANED ones
        for (auto& this_ti: h_tib_) {
            if (this_ti->status.load(cuda::memory_order_acquire) == B_CLEANED) {
                // found a clean place, move data in
                this_ti->status.store(B_FILLING, cuda::memory_order_release);
                MoveDataToDevice(this_ti->matrix);
                this_ti->epoch_id = 0;
                this_ti->token_row_n = EXPERT_DIM_0;
                this_ti->token_col_n = N_TOKEN_BUFFER;
                this_ti->expert = 33;
                this_ti->status.store(B_READY, cuda::memory_order_release);
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void HostToDeviceCommunicator::MoveDataToDevice(float* dst)
{
    // just copy 2345 as data to buffer
    // fill the whole buffer region
    const size_t n_elements = N_TOKEN_BUFFER * EXPERT_DIM_0;
    const size_t bytes = n_elements * sizeof(float);
    
    std::vector<float> h_data(n_elements, 2345.0f);
    cudaMemcpy(dst, h_data.data(), bytes, cudaMemcpyHostToDevice);
}

void HostToDeviceCommunicator::MonitorAndMoveDataToHost()
{
    printf("[DEBUG] MonitorAndMoveDataToHost entered\n");
    fflush(stdout);

    while ((*h_stopFlag_).load(cuda::memory_order_relaxed) == 0) {
        // iterate over the token in buffers and fill data into the CLEANED ones
        for (auto& this_to: h_tob_) {
            if (this_to->status.load(cuda::memory_order_acquire) == B_READY) {
                // found a clean place, move data in
                this_to->status.store(B_INUSE, cuda::memory_order_release);
                MoveDataToHostAndCompare(this_to->matrix, BUFFER_SIZE);
                this_to->status.store(B_CLEANED, cuda::memory_order_release);
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void HostToDeviceCommunicator::MoveDataToHostAndCompare(float* src, size_t buf_size)
{
    const size_t n_elements = N_TOKEN_BUFFER * EXPERT_DIM_0;
    const size_t bytes = n_elements * sizeof(float);
    
    std::vector<float> h_data(n_elements);
    cudaMemcpy(h_data.data(), src, bytes, cudaMemcpyDeviceToHost);
    cudaMemset(src, 0, buf_size);

    CompareResults(h_data.data(), 2378.0f, n_elements);
}

bool FloatEquals(float a, float b, float epsilon = 1e-5f)
{
    return std::fabs(a - b) < epsilon;
}

void HostToDeviceCommunicator::CompareResults(const float* data, float target, size_t n)
{
    int errors = 0;
    float max_diff = 0.0f;
    
    for (size_t i = 0; i < n; i++) {
        float diff = std::fabs(data[i] - target);
        if (diff > max_diff) max_diff = diff;
        
        if (!FloatEquals(data[i], target)) {
            if (errors < 10) {
                std::cerr << "Error at [" << i << "]: got " << data[i] 
                          << ", expected " << target << " (diff=" << diff << ")\n";
            }
            errors++;
        }
    }
    
    std::cout << (errors == 0 ? "✅ PASS" : "❌ FAIL") 
              << ": " << (n - errors) << "/" << n << " correct"
              << ", max_diff=" << max_diff << "\n";
}

__global__ void __launch_bounds__(256, 1) worker_kernel(
    JobQueue** jqs, size_t n_workers,
    WorkerStatusBoard* wsb,
    ExpertMapLocal* eml,
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag
)
{
    const uint32_t worker_id = blockIdx.x;

    if (worker_id >= N_WORKERS_PER_DEVICE) return;

    PersistentCore(
        jqs[worker_id],
        wsb,
        eml,
        worker_id,
        stop_flag,
        100          // retry_limit
    );
}

__global__ void __launch_bounds__(256, 1) daemon_kernel(
    JobQueue** jqs, size_t n_workers,
    ScoreBoard* sb[], size_t sb_size,
    TokenInBuffer* ti[], size_t ti_size,
    TokenOutBuffer* to[], size_t to_size,
    DaemonStatus* ds,
    ScoreBoardWatcherStatus* sbws,
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag
)
{
    const uint32_t role = blockIdx.x;  // 0 = Issuer, 1 = Watcher

    if (role == 0) {
        // JobIssuer
        JobIssuer(jqs, n_workers, sb, sb_size, ti, ti_size, to, to_size, ds, stop_flag, 141000000, 100);
    }
    else if (role == 1) {
        // ScoreBoardWatcher
        ScoreBoardWatcher(sb, sb_size, sbws, stop_flag);
    }
}


__global__ void __launch_bounds__(256, 1) omni_entry (
    JobQueue** jqs, size_t n_workers,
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
)
{
    const uint32_t role = blockIdx.x;
    if (role == 0) {
        // JobIssuer
        JobIssuer(jqs, n_workers, sb, sb_size, ti, ti_size, to, to_size, ds, stop_flag, 1410000000, 1410000000);
    }
    else if (role == 1) {
        // ScoreBoardWatcher
        ScoreBoardWatcher(sb, sb_size, sbws, stop_flag);
    }
    else if (role == 2) {
        // ReportBusyStatus — monitors JobQueue saturation, triggers host on sustained load
        ReportBusyStatus(jqs, n_workers, bsr, bws, stop_flag);
    }
    else {
        if (role >= N_WORKERS_PER_DEVICE + 3) return;
        const uint32_t worker_id = role - 3;
        PersistentCore(
            jqs[worker_id],
            wsb,
            eml,
            worker_id,
            stop_flag,
            1410000000      // retry_limit
        );
    }
}
