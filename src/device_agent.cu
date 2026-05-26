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
#include "coordinate_daemons.cuh"
#include "device_agent.cuh"

// One __constant__ symbol per device; each device's copy is populated independently
// by HostScheduler via cudaMemcpyToSymbol after all agents are initialized.
__constant__ DeviceConfig d_config;

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

DeviceAgent::DeviceAgent(int physical_gpu, int logical_id)
    : gpu_(physical_gpu), logical_id_(logical_id)
{
    CUDA_CHECK(cudaSetDevice(gpu_));
}

DeviceAgent::~DeviceAgent()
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

    {
        JobQueue* h_jq_ptrs[N_WORKERS_PER_DEVICE];
        CUDA_CHECK(cudaMemcpy(h_jq_ptrs, d_jq_, N_WORKERS_PER_DEVICE * sizeof(JobQueue*), cudaMemcpyDeviceToHost));
        for (int i = 0; i < (int)N_WORKERS_PER_DEVICE; i++) {
            CUDA_CHECK(cudaFree(h_jq_ptrs[i]));
        }
        CUDA_CHECK(cudaFree(d_jq_));
    }
    {
        PromotionQueue* h_pq_ptrs[N_WORKERS_PER_DEVICE];
        CUDA_CHECK(cudaMemcpy(h_pq_ptrs, d_pq_, N_WORKERS_PER_DEVICE * sizeof(PromotionQueue*), cudaMemcpyDeviceToHost));
        for (int i = 0; i < (int)N_WORKERS_PER_DEVICE; i++) {
            CUDA_CHECK(cudaFree(h_pq_ptrs[i]));
        }
        CUDA_CHECK(cudaFree(d_pq_));
    }
    CUDA_CHECK(cudaFree(d_ds_));
    CUDA_CHECK(cudaFree(d_wsb_));
    CUDA_CHECK(cudaFree(d_sbws_));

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
        cudaFree(d_inBuf_[i]);
        cudaFree(d_outBuf_[i]);
        CUDA_CHECK(cudaFree(d_sb_container_[i]));
    }
    printf("[Host] d_inBuf_ and d_outBuf_ freed\n");
    cudaFree(d_tib_);
    cudaFree(d_tob_);
    cudaFree(d_sb_);

    CUDA_CHECK(cudaFree(d_hrq_));
    CUDA_CHECK(cudaFree(d_hgl_));
    CUDA_CHECK(cudaFree(d_swapBuf_));
    CUDA_CHECK(cudaFree(d_sem_));
    CUDA_CHECK(cudaFreeHost(h_hmq_));
    CUDA_CHECK(cudaFreeHost(h_drain_sig_));
    CUDA_CHECK(cudaFreeHost(h_pipeline_));
    CUDA_CHECK(cudaFreeHost(h_hcq_));
    CUDA_CHECK(cudaFreeHost(h_batch_ctx_));
    for (size_t i = 0; i < MAX_BARRIER_FREE_DEPTH + 1; i++) {
        if (d_ibuf_[i]) CUDA_CHECK(cudaFree(d_ibuf_[i]));
    }

    StopAllThreads();
}

bool DeviceAgent::Initialize()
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

void DeviceAgent::LaunchKernels(cudaStream_t ws, cudaStream_t ds)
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
    // Block layout: 0=JobIssuer, 1=ScoreBoardWatcher,
    //               2=HelpRequester, 3=HelpRequestTracker,
    //               4=HelpProvider,  5=HelpGrantTracker,
    //               6=HostCommandDecoder,
    //               N_DAEMON_BLOCKS..N_DAEMON_BLOCKS+N_WORKERS_PER_DEVICE-1 = Workers
    // All state is accessed via __constant__ d_config; kernel is zero-arg.
    omni_entry<<<N_WORKERS_PER_DEVICE + N_DAEMON_BLOCKS, worker_block, 0, ds>>>();
}

void DeviceAgent::CheckInputBufferStatus()
{
    for (int i = 0; i < N_TOKEN_BUFFER; i++) {
        printf("[Buffer] Input  #%d: %s\n", i,
            BufferStatusToString(h_tib_[i]->status.load(cuda::memory_order_acquire)));
    }
}

void DeviceAgent::CheckOutputBufferStatus()
{
    for (int i = 0; i < N_TOKEN_BUFFER; i++) {
        printf("[Buffer] Output #%d: %s\n", i,
            BufferStatusToString(h_tob_[i]->status.load(cuda::memory_order_acquire)));
    }
}

bool DeviceAgent::SampleFirstReadyOutput(float* out_value)
{
    if (out_value == nullptr) return false;

    cudaSetDevice(gpu_);
    // B_READY is the only unambiguous completed-output state. MoveOut changes
    // B_READY -> B_INUSE, copies to host, then cudaMemset()s the device buffer
    // before flipping it back to B_CLEANED; sampling B_INUSE can therefore race
    // with that zeroing path and observe stale zeros.
    int seen_counts[6] = {0, 0, 0, 0, 0, 0};  // index = BufferStatus value
    for (int attempt = 0; attempt < 20000; attempt++) {
        for (int i = 0; i < N_TOKEN_BUFFER; i++) {
            BufferStatus st = h_tob_[i]->status.load(cuda::memory_order_acquire);
            int sti = static_cast<int>(st);
            if (sti >= 0 && sti < 6) seen_counts[sti]++;
            if (st != B_READY) continue;
            float* d_ptr = h_tob_[i]->matrix;
            if (d_ptr == nullptr) continue;
            cudaError_t err = cudaMemcpy(out_value, d_ptr, sizeof(float),
                                         cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) {
                fprintf(stderr,
                    "[DeviceAgent gpu=%d] SampleFirstReadyOutput cudaMemcpy failed: %s\n",
                    gpu_, cudaGetErrorString(err));
                return false;
            }
            return true;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    fprintf(stderr,
        "[DeviceAgent gpu=%d] SampleFirstReadyOutput timed out. status histogram: "
        "READY=%d INUSE=%d FILLING=%d STALED=%d CLEANED=%d ERROR=%d\n",
        gpu_, seen_counts[0], seen_counts[1], seen_counts[2],
        seen_counts[3], seen_counts[4], seen_counts[5]);
    return false;
}

void DeviceAgent::CheckTokenQueueStatus()
{
    std::lock_guard<std::mutex> lock(token_queue_mutex_);
    printf("[TokenQueue] gpu %d: size=%zu / %u\n", gpu_,
        token_queue_.size(), (uint32_t)N_TOKEN_BUFFER);
}

void DeviceAgent::CheckHelpCoordStatus()
{
    cudaSetDevice(gpu_);

    // Copy own HRQ from device
    HelpRequestQueue h_hrq{};
    CUDA_CHECK(cudaMemcpy(&h_hrq, d_hrq_, sizeof(HelpRequestQueue), cudaMemcpyDeviceToHost));
    uint32_t hrq_head  = h_hrq.head.load(cuda::memory_order_relaxed);
    uint32_t hrq_tail  = h_hrq.tail.load(cuda::memory_order_relaxed);
    uint32_t hrq_count = h_hrq.count.load(cuda::memory_order_relaxed);
    printf("[HRQ gpu%d] head=%u tail=%u count=%u\n", gpu_, hrq_head, hrq_tail, hrq_count);
    for (uint32_t s = hrq_head; s != hrq_tail; s++) {
        uint32_t slot = s % HR_QUEUE_CAPACITY;
        auto& req = h_hrq.slots[slot];
        printf("  slot[%u] expert=%u status=%d prov_dev=%u grant_slot=%u\n",
            slot, req.expert_id,
            (int)req.status.load(cuda::memory_order_relaxed),
            req.provider_device_id, req.grant_slot_idx);
    }

    // Copy own HGL from device
    HelpGrantList h_hgl{};
    CUDA_CHECK(cudaMemcpy(&h_hgl, d_hgl_, sizeof(HelpGrantList), cudaMemcpyDeviceToHost));
    uint32_t hgl_count = h_hgl.count.load(cuda::memory_order_relaxed);
    printf("[HGL gpu%d] count=%u\n", gpu_, hgl_count);
    for (int i = 0; i < (int)GRANT_LIST_CAPACITY; i++) {
        auto& g = h_hgl.slots[i];
        auto gs = g.status.load(cuda::memory_order_relaxed);
        if (gs == HG_EMPTY) continue;
        printf("  grant[%d] expert=%u status=%d req_dev=%u hr_slot=%u swap_slot=%u\n",
            i, g.expert_id, (int)gs,
            g.requester_device_id, g.hr_slot_idx, g.swap_slot_idx);
    }

    // Copy ScoreBoardWatcher status from device
    ScoreBoardWatcherStatus h_sbws{};
    CUDA_CHECK(cudaMemcpy(&h_sbws, d_sbws_, sizeof(ScoreBoardWatcherStatus), cudaMemcpyDeviceToHost));
    printf("[SBW  gpu%d] finished=%u expected=%u in_use=%u heartbeat=%lu\n", gpu_,
        h_sbws.n_jobs_finished.load(cuda::memory_order_relaxed),
        h_sbws.n_jobs_expected.load(cuda::memory_order_relaxed),
        h_sbws.in_use.load(cuda::memory_order_relaxed),
        h_sbws.heartbeat.load(cuda::memory_order_relaxed));
}

void DeviceAgent::PrintFinalStatus(cudaStream_t stream)
{
    // Drain the kernel stream so all device writes are visible before copying
    cudaStreamSynchronize(stream);

    printf("\n[DeviceAgent gpu=%d] === Final Status ===\n", gpu_);

    // --- Buffer statuses (pinned, read directly) ---
    CheckInputBufferStatus();
    CheckOutputBufferStatus();

    // --- JobQueues (per-worker) ---
    {
        JobQueue* h_jq_ptrs[N_WORKERS_PER_DEVICE];
        CUDA_CHECK(cudaMemcpy(h_jq_ptrs, d_jq_, N_WORKERS_PER_DEVICE * sizeof(JobQueue*), cudaMemcpyDeviceToHost));
        uint32_t total_count = 0;
        for (int i = 0; i < (int)N_WORKERS_PER_DEVICE; i++) {
            JobQueue h_jq;
            CUDA_CHECK(cudaMemcpy(&h_jq, h_jq_ptrs[i], sizeof(JobQueue), cudaMemcpyDeviceToHost));
            total_count += h_jq.count.load(cuda::memory_order_relaxed);
        }
        printf("[JobQueue] %d per-worker queues, total pending count=%u\n", (int)N_WORKERS_PER_DEVICE, total_count);
    }

    // --- JobIssuer (DaemonStatus) ---
    DaemonStatus h_ds;
    CUDA_CHECK(cudaMemcpy(&h_ds, d_ds_, sizeof(DaemonStatus), cudaMemcpyDeviceToHost));
    printf("[JobIssuer] status=%s return_code=%s heartbeat=%lu\n",
        DaemonStatusFlagsToString(h_ds.status.load(cuda::memory_order_relaxed)),
        DaemonReturnCodeToString(h_ds.return_code.load(cuda::memory_order_relaxed)),
        h_ds.heartbeat.load(cuda::memory_order_relaxed));

    // --- ScoreBoardWatcher ---
    ScoreBoardWatcherStatus h_sbws;
    CUDA_CHECK(cudaMemcpy(&h_sbws, d_sbws_, sizeof(ScoreBoardWatcherStatus), cudaMemcpyDeviceToHost));
    {
        auto status     = h_sbws.status.load(cuda::memory_order_relaxed);
        auto heartbeat  = h_sbws.heartbeat.load(cuda::memory_order_relaxed);
        auto sb_id      = h_sbws.scoreboard_id.load(cuda::memory_order_relaxed);
        auto finished   = h_sbws.n_jobs_finished.load(cuda::memory_order_relaxed);
        auto expected   = h_sbws.n_jobs_expected.load(cuda::memory_order_relaxed);
        auto in_use     = h_sbws.in_use.load(cuda::memory_order_relaxed);
        auto workers_sum = h_sbws.active_workers_sum.load(cuda::memory_order_relaxed);
        auto check_result = h_sbws.check_result.load(cuda::memory_order_relaxed);

        printf("[ScoreBoardWatcher] status=%s heartbeat=%lu current_sb=%u\n",
            ScoreBoardWatcherStatusFlagsToString(status), heartbeat, sb_id);
        printf("  finished=%u expected=%u in_use=%u workers_zero=%s check_result=%s\n",
            finished, expected, in_use,
            workers_sum == 0 ? "true" : "false",
            check_result ? "TRUE" : "FALSE");
        printf("  %s n_jobs_finished %s n_jobs_expected (%u vs %u)\n",
            finished == expected ? "[OK]" : "[!!]",
            finished == expected ? "==" : "!=", finished, expected);
        printf("  %s in_use=%u  %s n_jobs_expected>0  %s active_workers_zero\n",
            in_use == 1 ? "[OK]" : "[!!]", in_use,
            expected > 0 ? "[OK]" : "[!!]",
            workers_sum == 0 ? "[OK]" : "[!!]");
    }

    // --- First 5 Worker statuses ---
    WorkerStatusBoard h_wsb;
    CUDA_CHECK(cudaMemcpy(&h_wsb, d_wsb_, sizeof(WorkerStatusBoard), cudaMemcpyDeviceToHost));
    for (int i = 0; i < DEBUG_CHECK_WORKER_LIMIT; i++) {
        printf("[Worker%d] status=%s return_code=%s heartbeat=%lu\n", i,
            WorkerStatusFlagsToString(h_wsb[i].status.load(cuda::memory_order_relaxed)),
            WorkerReturnCodeToString(h_wsb[i].return_code.load(cuda::memory_order_relaxed)),
            h_wsb[i].heartbeat.load(cuda::memory_order_relaxed));
    }

    // --- All ScoreBoards ---
    for (int i = 0; i < N_TOKEN_BUFFER; i++) {
        ScoreBoard h_sb;
        CUDA_CHECK(cudaMemcpy(&h_sb, d_sb_container_[i], sizeof(ScoreBoard), cudaMemcpyDeviceToHost));

        char workers_str[SCOREBOARD_STR_BUF_SIZE] = {0};
        int pos = 0;
        for (int w = 0; w < N_WORKERS_PER_DEVICE && pos < SCOREBOARD_STR_MAX_LEN; w++) {
            if (h_sb.active_workers[w])
                pos += sprintf(workers_str + pos, "%d,", w);
        }
        if (pos > 0) workers_str[pos - 1] = '\0';

        printf("[ScoreBoard#%d] epoch=%d in_use=%u jobs(done/pub/exp)=%u/%u/%u workers=[%s]\n", i,
            h_sb.epoch_id,
            h_sb.in_use.load(cuda::memory_order_relaxed),
            h_sb.n_jobs_finished.load(cuda::memory_order_relaxed),
            h_sb.n_jobs_published.load(cuda::memory_order_relaxed),
            h_sb.n_jobs_expected.load(cuda::memory_order_relaxed),
            workers_str[0] ? workers_str : "none");
    }

    // --- Buffer contents ---
    printf("\n[DeviceAgent gpu=%d] Buffer Contents:\n", gpu_);
    PrintInputBuffers();
    PrintOutputBuffers();
}

void DeviceAgent::PrintInputBuffers()
{
    const int n_print = DEBUG_PRINT_BUFFER_ELEMENTS;
    float h_temp[DEBUG_PRINT_BUFFER_ELEMENTS];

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

void DeviceAgent::PrintOutputBuffers()
{
    const int n_print = DEBUG_PRINT_BUFFER_ELEMENTS;
    float h_temp[DEBUG_PRINT_BUFFER_ELEMENTS];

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

bool DeviceAgent::DeviceMemAlloc()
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

    // create per-worker job queues
    {
        JobQueue* h_jq_ptrs[N_WORKERS_PER_DEVICE];
        for (int i = 0; i < (int)N_WORKERS_PER_DEVICE; i++) {
            JobQueue h_jq{};
            h_jq.capacity = JOBQUEUE_CAPACITY;
            CUDA_CHECK(cudaMalloc(&h_jq_ptrs[i], sizeof(JobQueue)));
            CUDA_CHECK(cudaMemcpy(h_jq_ptrs[i], &h_jq, sizeof(JobQueue), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMalloc(&d_jq_, N_WORKERS_PER_DEVICE * sizeof(JobQueue*)));
        CUDA_CHECK(cudaMemcpy(d_jq_, h_jq_ptrs, N_WORKERS_PER_DEVICE * sizeof(JobQueue*), cudaMemcpyHostToDevice));
    }
    printf("[DeviceMemAlloc] JobQueues set (%d per-worker queues)\n", (int)N_WORKERS_PER_DEVICE);

    // create per-worker promotion queues
    {
        PromotionQueue* h_pq_ptrs[N_WORKERS_PER_DEVICE];
        for (int i = 0; i < (int)N_WORKERS_PER_DEVICE; i++) {
            PromotionQueue h_pq{};
            h_pq.capacity = JOBQUEUE_CAPACITY;
            CUDA_CHECK(cudaMalloc(&h_pq_ptrs[i], sizeof(PromotionQueue)));
            CUDA_CHECK(cudaMemcpy(h_pq_ptrs[i], &h_pq, sizeof(PromotionQueue), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMalloc(&d_pq_, N_WORKERS_PER_DEVICE * sizeof(PromotionQueue*)));
        CUDA_CHECK(cudaMemcpy(d_pq_, h_pq_ptrs, N_WORKERS_PER_DEVICE * sizeof(PromotionQueue*), cudaMemcpyHostToDevice));
    }
    printf("[DeviceMemAlloc] PromotionQueues set (%d per-worker queues)\n", (int)N_WORKERS_PER_DEVICE);

    // create scoreboards
    for (int i = 0; i < N_TOKEN_BUFFER; i++) {
        ScoreBoard h_sb{};
        h_sb.epoch_id = -1;
        CUDA_CHECK(cudaMalloc(&d_sb_container_[i], sizeof(ScoreBoard)));
        CUDA_CHECK(cudaMemcpy(d_sb_container_[i], &h_sb, sizeof(ScoreBoard), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&d_sb_, N_TOKEN_BUFFER * sizeof(ScoreBoard*)));
    CUDA_CHECK(cudaMemcpy(d_sb_, d_sb_container_, N_TOKEN_BUFFER * sizeof(ScoreBoard*), cudaMemcpyHostToDevice));
    printf("[DeviceMemAlloc] Scoreboards set\n");

    // create daemon status
    {
        DaemonStatus h_ds{};
        CUDA_CHECK(cudaMalloc(&d_ds_, sizeof(DaemonStatus)));
        CUDA_CHECK(cudaMemcpy(d_ds_, &h_ds, sizeof(DaemonStatus), cudaMemcpyHostToDevice));
    }
    printf("[DeviceMemAlloc] Daemon status set\n");

    // create worker status
    {
        WorkerStatusBoard h_wsb{};
        CUDA_CHECK(cudaMalloc(&d_wsb_, sizeof(WorkerStatusBoard)));
        CUDA_CHECK(cudaMemcpy(d_wsb_, &h_wsb, sizeof(WorkerStatusBoard), cudaMemcpyHostToDevice));
    }
    printf("[DeviceMemAlloc] WorkerStatusBoard set\n");

    {
        ScoreBoardWatcherStatus h_sbws{};
        CUDA_CHECK(cudaMalloc(&d_sbws_, sizeof(ScoreBoardWatcherStatus)));
        CUDA_CHECK(cudaMemcpy(d_sbws_, &h_sbws, sizeof(ScoreBoardWatcherStatus), cudaMemcpyHostToDevice));
    }
    printf("[DeviceMemAlloc] ScoreBoardWatcherStatus set\n");

    // Coordination: HelpRequestQueue — device-only, cross-device via P2P
    CUDA_CHECK(cudaMalloc(&d_hrq_, sizeof(HelpRequestQueue)));
    CUDA_CHECK(cudaMemset(d_hrq_, 0, sizeof(HelpRequestQueue)));
    printf("[DeviceMemAlloc] HelpRequestQueue set\n");

    // Coordination: HelpGrantList — device-only, cross-device via P2P
    CUDA_CHECK(cudaMalloc(&d_hgl_, sizeof(HelpGrantList)));
    CUDA_CHECK(cudaMemset(d_hgl_, 0, sizeof(HelpGrantList)));
    printf("[DeviceMemAlloc] HelpGrantList set\n");

    // Coordination: SwapExpertMap + backing weight buffer — device-only
    CUDA_CHECK(cudaMalloc(&d_swapBuf_, MATRIX_BYTES * N_MAX_SWAP_EXPERT));
    CUDA_CHECK(cudaMalloc(&d_sem_, sizeof(SwapExpertMap)));
    CUDA_CHECK(cudaMemset(d_sem_, 0, sizeof(SwapExpertMap)));
    CUDA_CHECK(cudaMemcpy(&(d_sem_->matrices), &d_swapBuf_, sizeof(float*), cudaMemcpyHostToDevice));
    printf("[DeviceMemAlloc] SwapExpertMap set\n");

    // Coordination: HostMemcpyQueue — pinned-mapped (device writes instructions, host dispatches)
    CUDA_CHECK(cudaHostAlloc((void**)&h_hmq_, sizeof(HostMemcpyQueue), cudaHostAllocMapped));
    memset(h_hmq_, 0, sizeof(HostMemcpyQueue));
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_hmq_, (void*)h_hmq_, 0));
    printf("[DeviceMemAlloc] HostMemcpyQueue set\n");

    // Drain signal — pinned-mapped (device writes signal, host DrainTokenQueue writes ack)
    CUDA_CHECK(cudaHostAlloc((void**)&h_drain_sig_, sizeof(HostDrainSignal), cudaHostAllocMapped));
    memset(h_drain_sig_, 0, sizeof(HostDrainSignal));
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_drain_sig_, (void*)h_drain_sig_, 0));
    printf("[DeviceMemAlloc] HostDrainSignal set\n");

    // Phase 3 PipelineDescriptor — pinned-mapped so host commands can update it in place.
    CUDA_CHECK(cudaHostAlloc((void**)&h_pipeline_, sizeof(PipelineDescriptor), cudaHostAllocMapped));
    memset(h_pipeline_, 0, sizeof(PipelineDescriptor));
    h_pipeline_->version.store(0u, cuda::memory_order_relaxed);
    h_pipeline_->n_stages = 1;
    h_pipeline_->stages[0].func = FuncType::MatrixSum;
    h_pipeline_->stages[0].directive = DirectiveType::Standard2D;
    h_pipeline_->stages[0].dep = StageDependency::TileLocal;
    h_pipeline_->stages[0].params.gemm = {
        (uint32_t)ROW_DIM_PER_BLOCK,
        (uint32_t)COL_DIM_PER_BLOCK,
        (uint32_t)ROW_DIM_PER_BLOCK,
        1u
    };
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_pipeline_, (void*)h_pipeline_, 0));
    printf("[DeviceMemAlloc] PipelineDescriptor set\n");

    // Phase 3 HostCommandQueue — all slots start consumed/empty (ready == 0).
    CUDA_CHECK(cudaHostAlloc((void**)&h_hcq_, sizeof(HostCommandQueue), cudaHostAllocMapped));
    memset(h_hcq_, 0, sizeof(HostCommandQueue));
    for (size_t i = 0; i < CMD_QUEUE_DEPTH; i++) {
        h_hcq_->slots[i].type = HostCommandType::None;
        h_hcq_->slots[i].result = HostCommandResult::Pending;
        h_hcq_->slots[i].ready.store(0u, cuda::memory_order_relaxed);
    }
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_hcq_, (void*)h_hcq_, 0));
    printf("[DeviceMemAlloc] HostCommandQueue set\n");

    // BatchContext is defined for the Phase 4 live routing path; keep it zeroed in Phase 3A.
    CUDA_CHECK(cudaHostAlloc((void**)&h_batch_ctx_, sizeof(BatchContext), cudaHostAllocMapped));
    memset(h_batch_ctx_, 0, sizeof(BatchContext));
    h_batch_ctx_->version.store(0u, cuda::memory_order_relaxed);
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_batch_ctx_, (void*)h_batch_ctx_, 0));
    printf("[DeviceMemAlloc] BatchContext set\n");

    // Phase 3C intermediate buffers — device-only HBM, one per barrier-free depth slot.
    // Each buffer holds one full inter-stage matrix (same capacity as TokenInBuffer matrix).
    // Shared across all in-flight batches; at most one batch may occupy barrier-free stages
    // simultaneously (enforced by Phase 3C scheduling — single-batch constraint for now).
    for (size_t i = 0; i < MAX_BARRIER_FREE_DEPTH + 1; i++) {
        CUDA_CHECK(cudaMalloc(&d_ibuf_[i], BUFFER_SIZE));
        CUDA_CHECK(cudaMemset(d_ibuf_[i], 0, BUFFER_SIZE));
    }
    printf("[DeviceMemAlloc] %zu intermediate buffers allocated (%zu MB each)\n",
           MAX_BARRIER_FREE_DEPTH + 1, BUFFER_SIZE / (1024 * 1024));

    return true;
}

void DeviceAgent::StartMoveIn() {
    move_in_thread_ = std::thread(&DeviceAgent::DrainTokenQueue, this);
}

void DeviceAgent::StartMoveOut() {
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

void DeviceAgent::Stop() {
    if (h_stopFlag_) {
        h_stopFlag_->store(1u, cuda::memory_order_release);
    }
}

void DeviceAgent::UploadDeviceConfig(const DeviceConfig& cfg)
{
    CUDA_CHECK(cudaSetDevice(gpu_));
    CUDA_CHECK(cudaMemcpyToSymbol(d_config, &cfg, sizeof(DeviceConfig)));
}

HostCommandResult DeviceAgent::SendCommand(
    HostCommandType type,
    const void* payload,
    size_t payload_size,
    std::chrono::milliseconds timeout)
{
    if (payload_size > CMD_PAYLOAD_BYTES || (payload_size > 0 && payload == nullptr)) {
        return HostCommandResult::InvalidPayload;
    }
    if (h_hcq_ == nullptr) {
        return HostCommandResult::InvalidPayload;
    }

    std::lock_guard<std::mutex> lock(command_mutex_);
    const auto deadline = std::chrono::steady_clock::now() + timeout;

    // G1: claim either an empty slot (ready==0) or a previously-completed slot
    // (ready==2). The ready==2 case covers commands that previously timed out
    // here but were later completed by the decoder — without this, such slots
    // would be stranded until full HCQ wraparound. Reset to ready=0 before
    // writing so the decoder cannot observe a half-published command.
    HostCommand* slot = nullptr;
    while (std::chrono::steady_clock::now() < deadline) {
        for (size_t i = 0; i < CMD_QUEUE_DEPTH; i++) {
            uint32_t ready = h_hcq_->slots[i].ready.load(cuda::memory_order_acquire);
            if (ready == 0u || ready == 2u) {
                slot = &h_hcq_->slots[i];
                if (ready == 2u) {
                    slot->ready.store(0u, cuda::memory_order_release);
                }
                break;
            }
        }
        if (slot != nullptr) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(HOST_MONITOR_SLEEP_MS));
    }

    if (slot == nullptr) {
        return HostCommandResult::Timeout;
    }

    slot->type = type;
    slot->sequence = ++command_sequence_;
    slot->result = HostCommandResult::Pending;
    memset(slot->payload, 0, CMD_PAYLOAD_BYTES);
    if (payload_size > 0) {
        memcpy(slot->payload, payload, payload_size);
    }
    slot->ready.store(1u, cuda::memory_order_release);

    while (std::chrono::steady_clock::now() < deadline) {
        if (slot->ready.load(cuda::memory_order_acquire) == 2u) {
            HostCommandResult result = slot->result;
            slot->ready.store(0u, cuda::memory_order_release);
            return result;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(HOST_MONITOR_SLEEP_MS));
    }

    return HostCommandResult::Timeout;
}

void DeviceAgent::StartMemcpyMonitor(cudaStream_t stream)
{
    memcpy_stream_ = stream;
    memcpy_thread_ = std::thread([this]() {
        uint32_t drain_head = 0;
        while (h_stopFlag_->load(cuda::memory_order_relaxed) == 0
               || drain_head != h_hmq_->head.load(cuda::memory_order_acquire)
                              + h_hmq_->count.load(cuda::memory_order_acquire)) {
            uint32_t committed = h_hmq_->head.load(cuda::memory_order_acquire)
                               + h_hmq_->count.load(cuda::memory_order_acquire);
            uint32_t batch_start = drain_head;
            while (drain_head != committed) {
                HostMemcpyInstruction& instr =
                    h_hmq_->slots[drain_head % HOST_MEMCPY_QUEUE_CAPACITY];
                CUDA_CHECK(cudaMemcpyPeerAsync(
                    instr.dst, instr.dst_gpu,
                    instr.src, instr.src_gpu,
                    instr.size, memcpy_stream_));
                drain_head++;
            }
            if (drain_head != batch_start) {
                CUDA_CHECK(cudaStreamSynchronize(memcpy_stream_));
                for (uint32_t i = batch_start; i != drain_head; i++) {
                    h_hmq_->slots[i % HOST_MEMCPY_QUEUE_CAPACITY]
                        .done.store(1u, cuda::memory_order_release);
                }
            }
            std::this_thread::sleep_for(
                std::chrono::milliseconds(HOST_MONITOR_SLEEP_MS));
        }
        printf("[MemcpyMonitor] gpu %d exiting\n", gpu_);
    });
}

void DeviceAgent::StopAllThreads() {

    if (memcpy_thread_.joinable()) {
        memcpy_thread_.join();
        std::cout << "MemcpyMonitor thread joined" << std::endl;
    }

    if (move_in_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lock(token_queue_mutex_);
            feed_stop_ = true;
        }
        token_queue_cv_.notify_all();
        move_in_thread_.join();
        std::cout << "MoveIn thread joined" << std::endl;
    }

    if (move_out_thread_.joinable()) {
        move_out_thread_.join();
        std::cout << "MoveOut thread joined" << std::endl;
    }
}

void DeviceAgent::CreateExperts()
{
    h_matrices_ =  new float[N_LOCAL_EXPERT_PER_DEVICE * EXPERT_DIM_0 * EXPERT_DIM_1]();
    fprintf(stderr, "Generating dummy expert contents on Host...\n");
    for (size_t i = 0; i < N_LOCAL_EXPERT_PER_DEVICE; i++) {
        size_t matrix_offset = i * EXPERT_DIM_0 * EXPERT_DIM_1;
        uint32_t expert_id = logical_id_ * N_LOCAL_EXPERT_PER_DEVICE + i;
        float expert_value = static_cast<float>(expert_id);
        for (size_t j = 0; j < EXPERT_DIM_0 * EXPERT_DIM_1; j++) {
            h_matrices_[matrix_offset + j] = expert_value;
        }
        h_expert_ids_[i] = expert_id;
        h_expert_offsets_[i] = matrix_offset;
    }
}

void DeviceAgent::FeedToken(const float* h_data, size_t n_elements, uint32_t expert_id)
{
    std::unique_lock<std::mutex> lock(token_queue_mutex_);
    token_queue_cv_.wait(lock, [this]{
        return token_queue_.size() < N_TOKEN_BUFFER || feed_stop_;
    });
    if (feed_stop_) return;
    token_queue_.push({h_data, n_elements, expert_id});
    token_queue_cv_.notify_one();
}

void DeviceAgent::DrainTokenQueue()
{
    cudaSetDevice(gpu_);
    while (true) {
        std::unique_lock<std::mutex> lock(token_queue_mutex_);
        token_queue_cv_.wait(lock, [this]{
            return !token_queue_.empty() || feed_stop_;
        });
        if (feed_stop_ && token_queue_.empty()) break;
        TokenBatchRequest req = token_queue_.front();
        token_queue_.pop();
        token_queue_cv_.notify_all();  // unblock any FeedToken waiting for space
        lock.unlock();

        // check_drain: called before and during the fill loop.
        // If the device has set drain_sig == 1 for this expert, flush all remaining
        // tokens for that expert from the queue (they would reference a swap weight buffer
        // that is about to be freed) and write ACK == 2 so the device can proceed.
        auto check_drain = [&]() -> bool {
            if (h_drain_sig_->expert_drain[req.expert_id]
                    .load(cuda::memory_order_acquire) != 1u)
                return false;
            {
                std::unique_lock<std::mutex> lk(token_queue_mutex_);
                std::queue<TokenBatchRequest> kept;
                while (!token_queue_.empty()) {
                    if (token_queue_.front().expert_id != req.expert_id)
                        kept.push(token_queue_.front());
                    token_queue_.pop();
                }
                token_queue_ = std::move(kept);
                token_queue_cv_.notify_all();
            }
            h_drain_sig_->expert_drain[req.expert_id]
                .store(2u, cuda::memory_order_release);
            return true;
        };

        if (check_drain()) continue;   // current token discarded; go wait for next

        // Sequential fill: wait for a B_CLEANED slot, then copy token data in.
        // Re-check drain signal on each iteration in case it fires while we are spinning.
        bool discarded = false;
        while (!feed_stop_ && !discarded) {
            if (check_drain()) { discarded = true; break; }
            bool found = false;
            for (auto& ti : h_tib_) {
                if (ti->status.load(cuda::memory_order_acquire) == B_CLEANED) {
                    ti->status.store(B_FILLING, cuda::memory_order_release);
                    cudaMemcpy(ti->matrix, req.h_data,
                               req.n_elements * sizeof(float), cudaMemcpyHostToDevice);
                    ti->epoch_id    = 0;
                    ti->token_row_n = EXPERT_DIM_0;
                    ti->token_col_n = N_TOKEN_BUFFER;
                    ti->expert      = req.expert_id;
                    ti->status.store(B_READY, cuda::memory_order_release);
                    found = true;
                    break;
                }
            }
            if (found) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(HOST_MONITOR_SLEEP_MS));
        }
    }
}

void DeviceAgent::MonitorAndMoveDataToHost()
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
        std::this_thread::sleep_for(std::chrono::milliseconds(HOST_MONITOR_SLEEP_MS));
    }
}

void DeviceAgent::MoveDataToHostAndCompare(float* src, size_t buf_size)
{
    const size_t n_elements = N_TOKEN_BUFFER * EXPERT_DIM_0;
    const size_t bytes = n_elements * sizeof(float);

    printf("\n\n[GPU %d] --- output batch ---\n", gpu_);

    std::vector<float> h_data(n_elements);
    cudaMemcpy(h_data.data(), src, bytes, cudaMemcpyDeviceToHost);
    cudaMemset(src, 0, buf_size);

    CompareResults(h_data.data(), TEST_OUTPUT_VALUE, n_elements);
}

bool FloatEquals(float a, float b, float epsilon = FLOAT_CMP_EPSILON)
{
    return std::fabs(a - b) < epsilon;
}

void DeviceAgent::CompareResults(const float* data, float target, size_t n)
{
    int errors = 0;
    float max_diff = 0.0f;
    
    for (size_t i = 0; i < n; i++) {
        float diff = std::fabs(data[i] - target);
        if (diff > max_diff) max_diff = diff;
        
        if (!FloatEquals(data[i], target)) {
            if (errors < DEBUG_MAX_ERROR_PRINT) {
                std::cerr << "Error at [" << i << "]: got " << data[i] 
                          << ", expected " << target << " (diff=" << diff << ")\n";
            }
            errors++;
        }
    }
    
    printf("[GPU %d] %s: %zu/%zu correct, max_diff=%.6f\n",
           gpu_,
           errors == 0 ? "✅ PASS" : "❌ FAIL",
           n - errors, n, max_diff);
}

__global__ void __launch_bounds__(N_THREADS_PER_WORKER, 1) worker_kernel(
    JobQueue* jq,
    WorkerStatusBoard* wsb,
    ExpertMapLocal* eml,
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag
)
{
    const uint32_t worker_id = blockIdx.x;
    if (worker_id >= N_WORKERS_PER_DEVICE) return;
    PersistentCore(worker_id);
}

__global__ void __launch_bounds__(N_THREADS_PER_WORKER, 1) daemon_kernel(
    JobQueue* jq,
    ScoreBoard* sb[], size_t sb_size,
    TokenInBuffer* ti[], size_t ti_size,
    TokenOutBuffer* to[], size_t to_size,
    DaemonStatus* ds,
    ScoreBoardWatcherStatus* sbws,
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag
)
{
    const uint32_t role = blockIdx.x;
    if (role == 0) {
        JobIssuer();
    }
    else if (role == 1) {
        ScoreBoardWatcher();
    }
}

__global__ void __launch_bounds__(N_THREADS_PER_WORKER, 1) omni_entry()
{
    const uint32_t role = blockIdx.x;
    if (role == 0) {
        JobIssuer();
    }
    else if (role == 1) {
        ScoreBoardWatcher();
    }
    else if (role == 2) {
        HelpRequester();
    }
    else if (role == 3) {
        HelpRequestTracker();
    }
    else if (role == 4) {
        HelpProvider();
    }
    else if (role == 5) {
        HelpGrantTracker();
    }
    else if (role == 6) {
        HostCommandDecoder();
    }
    else {
        if (role >= N_WORKERS_PER_DEVICE + N_DAEMON_BLOCKS) return;
        PersistentCore(role - N_DAEMON_BLOCKS);
    }
}
