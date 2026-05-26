#include <cstdio>
#include <cuda_runtime.h>

#include "host_scheduler.cuh"

HostScheduler::~HostScheduler()
{
    Shutdown();
}

bool HostScheduler::Initialize(const int* gpu_ids)
{
    for (int i = 0; i < N_DEVICES; i++) {
        gpu_ids_[i] = gpu_ids[i];
        agents_[i] = std::make_unique<DeviceAgent>(gpu_ids_[i], i);
        if (!agents_[i]->Initialize()) {
            fprintf(stderr, "[Scheduler] Failed to initialize DeviceAgent for physical gpu %d (logical %d)\n",
                gpu_ids_[i], i);
            return false;
        }
    }
    EnablePeerAccess();
    AllocateSharedRouterMap();
    WireUpCrossDevicePointers();
    return true;
}

void HostScheduler::AllocateSharedRouterMap()
{
    cudaHostAlloc(&h_router_map_, sizeof(ExpertRouterMap), cudaHostAllocMapped);
    memset(h_router_map_, 0, sizeof(ExpertRouterMap));
    // Initialize home-device entries: expert e lives on device (e / N_LOCAL_EXPERT_PER_DEVICE)
    for (int e = 0; e < (int)MAX_EXPERT_ID; e++) {
        h_router_map_->expert_to_devices[e][e / N_LOCAL_EXPERT_PER_DEVICE] = 1u;
    }
    printf("[Scheduler] shared ExpertRouterMap allocated and initialized\n");
}

void HostScheduler::WireUpCrossDevicePointers()
{
    // Under UVA, pinned-mapped host memory has the same device address on all CUDA devices.
    // Call cudaHostGetDevicePointer once; the resulting pointer is valid everywhere.
    ExpertRouterMap* d_erm = nullptr;
    cudaHostGetDevicePointer(&d_erm, h_router_map_, 0);

    for (int i = 0; i < N_DEVICES; i++) {
        DeviceConfig cfg{};
        cfg.self_device_id        = (uint32_t)i;
        cfg.self_physical_gpu_id  = (uint32_t)gpu_ids_[i];
        cfg.router_map            = d_erm;
        cfg.local_sem             = agents_[i]->GetDeviceSEM();
        cfg.local_hmq             = agents_[i]->GetDeviceHMQ();
        cfg.drain_sig             = agents_[i]->GetDeviceDrainSig();
        cfg.local_hgl             = agents_[i]->GetDeviceHGL();
        cfg.local_eml             = agents_[i]->GetDeviceEML();
        cfg.local_expert_matrices = agents_[i]->GetExpertMatricesBase();
        cfg.sb                    = agents_[i]->GetDeviceSBArray();
        cfg.sb_size               = N_SCORE_BOARD;
        cfg.pipeline              = agents_[i]->GetDevicePipeline();
        cfg.hcq                   = agents_[i]->GetDeviceHCQ();
        cfg.batch_ctx             = agents_[i]->GetDeviceBatchContext();
        for (size_t k = 0; k < MAX_BARRIER_FREE_DEPTH + 1; k++) {
            cfg.ibuf[k] = agents_[i]->GetDeviceIBuf(k);
        }
        cfg.jq                    = agents_[i]->GetDeviceJQ();
        cfg.pq                    = agents_[i]->GetDevicePQ();
        cfg.ds                    = agents_[i]->GetDeviceDS();
        cfg.sbws                  = agents_[i]->GetDeviceSBWS();
        cfg.wsb                   = agents_[i]->GetDeviceWSB();
        cfg.stop_flag             = agents_[i]->GetDeviceStopFlag();
        cfg.ti                    = agents_[i]->GetDeviceTIB();
        cfg.to                    = agents_[i]->GetDeviceTOB();
        cfg.ti_size               = N_TOKEN_BUFFER;
        cfg.to_size               = N_TOKEN_BUFFER;
        for (int j = 0; j < N_DEVICES; j++) {
            cfg.peer_hrq[j]     = agents_[j]->GetDeviceHRQ();
            cfg.peer_hgl[j]     = agents_[j]->GetDeviceHGL();
            cfg.peer_sb[j]      = agents_[j]->GetDeviceSBArray();
            cfg.peer_gpu_ids[j] = (uint32_t)gpu_ids_[j];
        }
        agents_[i]->UploadDeviceConfig(cfg);
        printf("[Scheduler] DeviceConfig uploaded to logical gpu %d (physical %d)\n",
               i, gpu_ids_[i]);
    }
}

void HostScheduler::StartMemcpyMonitors()
{
    for (int i = 0; i < N_DEVICES; i++) {
        cudaSetDevice(gpu_ids_[i]);
        cudaStreamCreateWithFlags(&memcpy_streams_[i], cudaStreamNonBlocking);
        agents_[i]->StartMemcpyMonitor(memcpy_streams_[i]);
        printf("[Scheduler] MemcpyMonitor started for logical gpu %d\n", i);
    }
}

void HostScheduler::EnablePeerAccess()
{
    for (int i = 0; i < N_DEVICES; i++) {
        cudaSetDevice(gpu_ids_[i]);
        for (int j = 0; j < N_DEVICES; j++) {
            if (i == j) continue;
            int can_access = 0;
            cudaDeviceCanAccessPeer(&can_access, gpu_ids_[i], gpu_ids_[j]);
            if (can_access) {
                cudaError_t err = cudaDeviceEnablePeerAccess(gpu_ids_[j], 0);
                if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                    fprintf(stderr, "[Scheduler] peer access gpu%d->gpu%d failed: %s\n",
                        gpu_ids_[i], gpu_ids_[j], cudaGetErrorString(err));
                } else {
                    printf("[Scheduler] peer access gpu%d->gpu%d enabled\n", gpu_ids_[i], gpu_ids_[j]);
                }
            } else {
                printf("[Scheduler] peer access gpu%d->gpu%d not available\n", gpu_ids_[i], gpu_ids_[j]);
            }
        }
    }
}

void HostScheduler::LaunchAll()
{
    StartMemcpyMonitors();
    for (int i = 0; i < N_DEVICES; i++) {
        cudaSetDevice(gpu_ids_[i]);
        cudaStreamCreateWithFlags(&streams_[i], cudaStreamNonBlocking);
        agents_[i]->LaunchKernels(streams_[i], streams_[i]);
        agents_[i]->StartMoveIn();
        agents_[i]->StartMoveOut();
        printf("[Scheduler] physical gpu %d (logical %d) launched\n", gpu_ids_[i], i);
    }
    StartDataFeeder();
}

void HostScheduler::StartDataFeeder()
{
    const size_t n_elements = N_TOKEN_BUFFER * EXPERT_DIM_0;
    cudaHostAlloc(&h_feed_data_, n_elements * sizeof(float), cudaHostAllocDefault);
    std::fill(h_feed_data_, h_feed_data_ + n_elements, TEST_INPUT_VALUE);

    // Pacing constants: tune to simulate realistic server gaps.
    // FEED_BATCH_SIZE tokens are sent per burst; a short sleep follows each burst.
    // Every FEED_LONG_PAUSE_EVERY batches a long sleep drains the pipeline, allowing
    // the hotspot-gone detection in TrackHelpRequest to trigger helper retraction.
    static constexpr int FEED_BATCH_SIZE       = 3;    // tokens per burst
    static constexpr int FEED_BATCH_SLEEP_MS   = 50;   // ms between bursts
    static constexpr int FEED_LONG_PAUSE_EVERY = 30;   // batches between long pauses
    static constexpr int FEED_LONG_PAUSE_MS    = 500;  // ms for long pause

    constexpr uint32_t hot_expert = 1u;
    printf("[Scheduler] DataFeeder started for expert %u\n", hot_expert);
    data_feeder_thread_ = std::thread([this, n_elements, hot_expert]() {
        uint32_t batch_count = 0;
        while (!IsAllStopped()) {
            int eligible[N_DEVICES];
            int n_eligible = 0;
            for (int d = 0; d < (int)N_DEVICES; d++) {
                if (h_router_map_->expert_to_devices[hot_expert][d])
                    eligible[n_eligible++] = d;
            }
            if (n_eligible == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }

            // Send one burst: each token goes to the eligible device with the shortest queue.
            for (int i = 0; i < FEED_BATCH_SIZE && !IsAllStopped(); i++) {
                int target = eligible[0];
                size_t min_q = agents_[eligible[0]]->TokenQueueSize();
                for (int j = 1; j < n_eligible; j++) {
                    size_t q = agents_[eligible[j]]->TokenQueueSize();
                    if (q < min_q) { min_q = q; target = eligible[j]; }
                }
                agents_[target]->FeedToken(h_feed_data_, n_elements, hot_expert);
            }

            batch_count++;
            if (batch_count % FEED_LONG_PAUSE_EVERY == 0)
                std::this_thread::sleep_for(std::chrono::milliseconds(FEED_LONG_PAUSE_MS));
            else
                std::this_thread::sleep_for(std::chrono::milliseconds(FEED_BATCH_SLEEP_MS));
        }
    });
}

void HostScheduler::WaitForStop()
{
    while (true) {
        bool all_stopped = true;
        for (int i = 0; i < N_DEVICES; i++) {
            if (agents_[i]->IsStopped() == 0) {
                all_stopped = false;
            } else {
                // This device stopped — warn if any peer is still running
                for (int j = 0; j < N_DEVICES; j++) {
                    if (j != i && agents_[j]->IsStopped() == 0) {
                        printf("[Scheduler] WARNING: gpu %d stopped while gpu %d still running"
                               " -- recovery not yet implemented\n", i, j);
                        // TODO: trigger recovery for gpu i
                    }
                }
            }
        }
        if (all_stopped) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void HostScheduler::Shutdown()
{
    for (int i = 0; i < N_DEVICES; i++) {
        if (streams_[i]) {
            cudaSetDevice(gpu_ids_[i]);
            cudaStreamDestroy(streams_[i]);
            streams_[i] = nullptr;
        }
        if (memcpy_streams_[i]) {
            cudaSetDevice(gpu_ids_[i]);
            cudaStreamDestroy(memcpy_streams_[i]);
            memcpy_streams_[i] = nullptr;
        }
    }
    if (data_feeder_thread_.joinable()) {
        data_feeder_thread_.join();
    }
    if (h_feed_data_) {
        cudaFreeHost(h_feed_data_);
        h_feed_data_ = nullptr;
    }
    if (h_router_map_) {
        cudaFreeHost(h_router_map_);
        h_router_map_ = nullptr;
    }
    for (int i = 0; i < N_DEVICES; i++) {
        agents_[i].reset();
    }
}

bool HostScheduler::IsAllStopped() const
{
    for (int i = 0; i < N_DEVICES; i++) {
        if (agents_[i]->IsStopped() == 0) return false;
    }
    return true;
}

void HostScheduler::CheckInputBufferStatus()
{
    for (int i = 0; i < N_DEVICES; i++) {
        printf("[Scheduler] gpu %d:\n", i);
        agents_[i]->CheckInputBufferStatus();
    }
}

void HostScheduler::CheckOutputBufferStatus()
{
    for (int i = 0; i < N_DEVICES; i++) {
        printf("[Scheduler] gpu %d:\n", i);
        agents_[i]->CheckOutputBufferStatus();
    }
}

bool HostScheduler::SampleFirstReadyOutput(float* out_value, int* out_device_idx)
{
    if (out_value == nullptr) return false;
    for (int i = 0; i < N_DEVICES; i++) {
        if (agents_[i] && agents_[i]->SampleFirstReadyOutput(out_value)) {
            if (out_device_idx) *out_device_idx = i;
            return true;
        }
    }
    return false;
}

void HostScheduler::CheckTokenQueueStatus()
{
    for (int i = 0; i < N_DEVICES; i++)
        agents_[i]->CheckTokenQueueStatus();
}

void HostScheduler::CheckHelpCoordStatus()
{
    for (int i = 0; i < N_DEVICES; i++)
        agents_[i]->CheckHelpCoordStatus();
}

void HostScheduler::CheckRouterMapStatus()
{
    if (!h_router_map_) return;
    printf("[RouterMap] expert 1:");
    for (int d = 0; d < (int)N_DEVICES; d++)
        printf("  dev%d=%u", d, h_router_map_->expert_to_devices[1][d]);
    printf("\n");
    printf("[RouterMap] expert 33:");
    for (int d = 0; d < (int)N_DEVICES; d++)
        printf("  dev%d=%u", d, h_router_map_->expert_to_devices[33][d]);
    printf("\n");
    printf("[RouterMap] expert 65:");
    for (int d = 0; d < (int)N_DEVICES; d++)
        printf("  dev%d=%u", d, h_router_map_->expert_to_devices[65][d]);
    printf("\n");
}

void HostScheduler::PrintFinalStatus()
{
    for (int i = 0; i < N_DEVICES; i++) {
        agents_[i]->PrintFinalStatus(streams_[i]);
    }
}

HostCommandResult HostScheduler::set_pipeline(
    const std::vector<StageDirective>& stages,
    std::chrono::milliseconds timeout)
{
    if (stages.size() > MAX_PIPELINE_STAGES) {
        return HostCommandResult::InvalidPayload;
    }

    SetPipelinePayload payload{};
    payload.n_stages = (uint32_t)stages.size();
    for (size_t i = 0; i < stages.size(); i++) {
        payload.stages[i] = stages[i];
    }

    HostCommandResult final_result = HostCommandResult::Ok;
    for (int i = 0; i < N_DEVICES; i++) {
        HostCommandResult result = agents_[i]->SendCommand(
            HostCommandType::SetPipeline,
            &payload,
            sizeof(payload),
            timeout);
        if (result != HostCommandResult::Ok && final_result == HostCommandResult::Ok) {
            final_result = result;
        }
    }
    return final_result;
}

HostCommandResult HostScheduler::update_directive(
    uint32_t stage_idx,
    const StageDirective& directive,
    std::chrono::milliseconds timeout)
{
    UpdateDirectivePayload payload{};
    payload.stage_idx = stage_idx;
    payload.directive = directive;

    HostCommandResult final_result = HostCommandResult::Ok;
    for (int i = 0; i < N_DEVICES; i++) {
        HostCommandResult result = agents_[i]->SendCommand(
            HostCommandType::UpdateDirective,
            &payload,
            sizeof(payload),
            timeout);
        if (result != HostCommandResult::Ok && final_result == HostCommandResult::Ok) {
            final_result = result;
        }
    }
    return final_result;
}
