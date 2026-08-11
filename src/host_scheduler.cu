#include <cstdio>
#include <cuda_runtime.h>

#include "host_scheduler.cuh"
#include "tapid/registry.cuh"   // Step 3: per-device registry upload at Initialize
#include "tapid/weights.cuh"

HostScheduler::~HostScheduler()
{
    Shutdown();
}

bool HostScheduler::Initialize(const int* gpu_ids, uint32_t n_devices)
{
    // Issue #63 launch validation — all checks BEFORE any DeviceAgent is created.
    if (gpu_ids == nullptr || n_devices == 0u) {
        fprintf(stderr, "[Scheduler] Initialize: no GPU ids supplied\n");
        return false;
    }
    if (n_devices > (uint32_t)MAX_DEVICES) {
        fprintf(stderr, "[Scheduler] Initialize: %u GPU ids exceed compiled capacity MAX_DEVICES=%zu\n",
                n_devices, MAX_DEVICES);
        return false;
    }
    int cuda_count = 0;
    cudaError_t cerr = cudaGetDeviceCount(&cuda_count);
    if (cerr != cudaSuccess) {
        fprintf(stderr, "[Scheduler] Initialize: cudaGetDeviceCount failed: %s\n",
                cudaGetErrorString(cerr));
        return false;
    }
    for (uint32_t i = 0; i < n_devices; i++) {
        if (gpu_ids[i] < 0 || gpu_ids[i] >= cuda_count) {
            fprintf(stderr, "[Scheduler] Initialize: physical gpu id %d out of range [0,%d)\n",
                    gpu_ids[i], cuda_count);
            return false;
        }
        for (uint32_t j = 0; j < i; j++) {
            if (gpu_ids[j] == gpu_ids[i]) {
                fprintf(stderr, "[Scheduler] Initialize: duplicate physical gpu id %d\n",
                        gpu_ids[i]);
                return false;
            }
        }
    }
    active_device_count_ = n_devices;

    for (uint32_t i = 0; i < active_device_count_; i++) {
        gpu_ids_[i] = gpu_ids[i];
        agents_[i] = std::make_unique<DeviceAgent>(gpu_ids_[i], (int)i, active_device_count_);
        if (!agents_[i]->Initialize()) {
            fprintf(stderr, "[Scheduler] Failed to initialize DeviceAgent for physical gpu %d (logical %u)\n",
                gpu_ids_[i], i);
            // Failure atomicity: tear down only the created prefix; no daemons started yet.
            for (uint32_t k = 0; k <= i; k++) agents_[k].reset();
            active_device_count_ = 0u;
            return false;
        }
        // Step 3 (Step-6 §2.1 registrar slice): upload every REGISTER_SOP /
        // REGISTER_WORKER_OP registration into THIS device's registry tables —
        // after pool/weight allocation, before daemon launch.
        cudaSetDevice(gpu_ids_[i]);
        if (!tapid::InitRegistries()) {
            fprintf(stderr, "[Scheduler] tapid::InitRegistries failed on logical device %u\n", i);
            for (uint32_t k = 0; k <= i; k++) agents_[k].reset();
            active_device_count_ = 0u;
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
    // Initialize home-device entries: expert e lives on device (e / N_LOCAL_EXPERT_PER_DEVICE).
    // Issue #63: experts whose home device is outside the active pool stay unmapped —
    // MAX_EXPERT_ID is capacity, not realized topology.
    for (int e = 0; e < (int)MAX_EXPERT_ID; e++) {
        const int home = e / (int)N_LOCAL_EXPERT_PER_DEVICE;
        if (home < (int)active_device_count_) {
            h_router_map_->expert_to_devices[e][home] = 1u;
        }
    }
    printf("[Scheduler] shared ExpertRouterMap allocated and initialized\n");
}

void HostScheduler::WireUpCrossDevicePointers()
{
    // Under UVA, pinned-mapped host memory has the same device address on all CUDA devices.
    // Call cudaHostGetDevicePointer once; the resulting pointer is valid everywhere.
    ExpertRouterMap* d_erm = nullptr;
    cudaHostGetDevicePointer(&d_erm, h_router_map_, 0);

    // Runtime-derived active sizes (issue #63): reception rings exist only for
    // active senders; the descriptor TABLE capacity stays MAX_WORK_POOL_TOTAL.
    const uint32_t active_recv_slabs = active_device_count_ * (uint32_t)N_RECV_RING_DEPTH;

    for (int i = 0; i < (int)active_device_count_; i++) {
        DeviceConfig cfg{};   // zero-init: inactive peer-table tails stay null/zero
        cfg.self_device_id        = (uint32_t)i;
        cfg.self_physical_gpu_id  = (uint32_t)gpu_ids_[i];
        cfg.active_device_count   = active_device_count_;
        cfg.router_map            = d_erm;
        cfg.local_sem             = agents_[i]->GetDeviceSEM();
        cfg.local_haq             = agents_[i]->GetDeviceHMQ();
        cfg.drain_sig             = agents_[i]->GetDeviceDrainSig();
        cfg.local_cgl             = agents_[i]->GetDeviceHGL();
        cfg.local_ready           = agents_[i]->GetDeviceReady();
        cfg.local_eml             = agents_[i]->GetDeviceEML();
        cfg.local_expert_matrices = agents_[i]->GetExpertMatricesBase();
        cfg.weight_pool           = agents_[i]->GetDeviceWeightPool();
        cfg.dense_weights         = agents_[i]->GetDeviceDenseWeights();
        cfg.sb                    = agents_[i]->GetDeviceSBArray();
        cfg.sb_size               = N_SCORE_BOARD;
        cfg.pipeline              = agents_[i]->GetDevicePipeline();
        cfg.program               = agents_[i]->GetDeviceProgram();   // Step 2 HBM pc-program
        cfg.hcq                   = agents_[i]->GetDeviceHCQ();
        cfg.batch_ctx             = agents_[i]->GetDeviceBatchContext();
        cfg.rt_cfg                = agents_[i]->GetDeviceRtCfg();
        cfg.jq                    = agents_[i]->GetDeviceJQ();
        cfg.pq                    = agents_[i]->GetDevicePQ();
        cfg.ds                    = agents_[i]->GetDeviceDS();
        cfg.sbws                  = agents_[i]->GetDeviceSBWS();
        cfg.wsb                   = agents_[i]->GetDeviceWSB();
        cfg.stop_flag             = agents_[i]->GetDeviceStopFlag();
        // Phase 5a Step 1 data substrate (replaces ti/to/ibuf).
        cfg.term_in               = agents_[i]->GetDeviceTermIn();
        cfg.term_out              = agents_[i]->GetDeviceTermOut();
        cfg.term_in_size          = N_TERMINAL;
        cfg.term_out_size         = N_TERMINAL;
        cfg.work_pool             = agents_[i]->GetDeviceWorkPool();
        // Runtime pool size = local slabs + ACTIVE recv rings (issue #63); the
        // trailing [active, MAX] ring-table cells exist but are never scanned.
        cfg.work_pool_size        = N_WORK_SLABS + active_recv_slabs;
        cfg.term_in_arena         = agents_[i]->GetTermInArena();
        cfg.term_out_arena        = agents_[i]->GetTermOutArena();
        cfg.work_arena            = agents_[i]->GetWorkArena();
        cfg.term_in_dest_route    = agents_[i]->GetTermInDestRoute();
        cfg.term_in_tokenid       = agents_[i]->GetTermInTokenId();
        cfg.term_in_contrib       = agents_[i]->GetTermInContrib();   // R2 (inert)
        cfg.work_dest_route       = agents_[i]->GetWorkDestRoute();
        cfg.work_tokenid          = agents_[i]->GetWorkTokenId();
        cfg.work_contrib          = agents_[i]->GetWorkContrib();     // R2 (inert)
        cfg.work_valid            = agents_[i]->GetWorkValid();       // R3 (inert)
        cfg.work_pool_free        = agents_[i]->GetDeviceWorkPoolFree();
        cfg.recv_released         = agents_[i]->GetDeviceRecvReleased();  // Step 4.5 (#30/#31)
#ifdef TAPID_TEST_PIPELINE_TRACE
        cfg.trace                 = agents_[i]->GetDeviceTraceRing();
#endif
        for (int j = 0; j < (int)active_device_count_; j++) {
            cfg.peer_crq[j]     = agents_[j]->GetDeviceHRQ();
            cfg.peer_hgl[j]     = agents_[j]->GetDeviceHGL();
            cfg.peer_ready[j]   = agents_[j]->GetDeviceReady();
            cfg.peer_sb[j]      = agents_[j]->GetDeviceSBArray();
            cfg.peer_gpu_ids[j] = (uint32_t)gpu_ids_[j];
            // Per-(dev,pool) arena-base table for single-shot P2P decode (deref is Step 7).
            cfg.peer_term_in_arena[j]  = agents_[j]->GetTermInArena();
            cfg.peer_term_out_arena[j] = agents_[j]->GetTermOutArena();
            cfg.peer_work_arena[j]     = agents_[j]->GetWorkArena();
            // Step 4.5 cross-device reception substrate (issues #30/#31).
            cfg.peer_work_dest_route[j] = agents_[j]->GetWorkDestRoute();
            cfg.peer_work_tokenid[j]    = agents_[j]->GetWorkTokenId();
            cfg.peer_work_valid[j]      = agents_[j]->GetWorkValid();
            cfg.peer_work_contrib[j]    = agents_[j]->GetWorkContrib();   // #34
            cfg.peer_recv_released[j]   = agents_[j]->GetDeviceRecvReleased();
            // Only ACTIVE ring slots are allocated on device j (issue #63);
            // table cells [active_recv_slabs, MAX_RECV_SLABS) stay null.
            for (uint32_t k = 0; k < active_recv_slabs; k++) {
                cfg.peer_recv_block[j][k] =
                    agents_[j]->GetWorkBlockDesc((uint32_t)(N_WORK_SLABS + k));
            }
        }
        agents_[i]->UploadDeviceConfig(cfg);
        printf("[Scheduler] DeviceConfig uploaded to logical gpu %d (physical %d)\n",
               i, gpu_ids_[i]);
    }
}

bool HostScheduler::TryBeginModelLoad(std::string* error)
{
    bool expected = false;
    if (!model_load_in_progress_.compare_exchange_strong(
            expected, true, std::memory_order_acq_rel,
            std::memory_order_acquire)) {
        if (error != nullptr) *error = "concurrent model load rejected";
        return false;
    }

    // Re-check the persistent dense state only after winning the scheduler-wide
    // gate. The early checks in TapidRuntime are diagnostics; this is the
    // race-free authority shared by all facades and by empty/non-empty loads.
    const DenseLoadState state = dense_load_state_.load(std::memory_order_acquire);
    if (state == kDenseLoadStateIdle) return true;

    if (error != nullptr) {
        if (state == kDenseLoadStateInstalled) {
            *error = "DenseWeight is cold-load-only on a HostScheduler; restart "
                     "the scheduler before loading another model";
        } else if (state == kDenseLoadStatePoisoned) {
            *error = "DenseWeight load is poisoned; restart the HostScheduler";
        } else {
            *error = "DenseWeight load state is still Loading; restart the HostScheduler";
        }
    }
    model_load_in_progress_.store(false, std::memory_order_release);
    return false;
}

void HostScheduler::EndModelLoad()
{
    model_load_in_progress_.store(false, std::memory_order_release);
}

bool HostScheduler::InstallDenseWeights(
    const tapid::DenseWeightSet& set, std::string* error)
{
    if (!model_load_in_progress_.load(std::memory_order_acquire)) {
        if (error != nullptr) {
            *error = "DenseWeight install requires an active model-load gate";
        }
        return false;
    }
    if (set.n_tensors == 0u) {
        if (error != nullptr) *error = "DenseWeight install received an empty set";
        return false;
    }
    if (dense_load_state_.load(std::memory_order_acquire) != kDenseLoadStateIdle) {
        if (error != nullptr) {
            *error = "DenseWeight state is not Idle; restart the HostScheduler";
        }
        return false;
    }

    // Host-only validation remains retryable: no persistent state transition
    // occurs until every logical-device projection has validated.
    for (uint32_t i = 0u; i < (uint32_t)MAX_DEVICES; i++) {
        tapid::DenseWeightPlan plan;
        std::string local_error;
        if (!tapid::BuildDenseWeightPlan(set, i, plan, &local_error)) {
            if (error != nullptr) {
                *error = "logical device " + std::to_string(i) + ": " + local_error;
            }
            return false;
        }
    }

    DenseLoadState expected_state = kDenseLoadStateIdle;
    if (!dense_load_state_.compare_exchange_strong(
            expected_state, kDenseLoadStateLoading, std::memory_order_acq_rel,
            std::memory_order_acquire)) {
        if (error != nullptr) *error = "DenseWeight state changed before device mutation";
        return false;
    }

    // Once device mutation begins, a CUDA failure may leave some devices
    // half-installed. The runtime must restart; we record Poisoned so further
    // attempts on this scheduler are rejected.
    for (uint32_t i = 0u; i < (uint32_t)MAX_DEVICES; i++) {
        if (!agents_[i]) {
            dense_load_state_.store(kDenseLoadStatePoisoned,
                                    std::memory_order_release);
            if (error != nullptr) *error = "scheduler is not initialized";
            return false;
        }
        std::string local_error;
        if (!agents_[i]->InstallDenseWeights(set, local_error)) {
            dense_load_state_.store(kDenseLoadStatePoisoned,
                                    std::memory_order_release);
            if (error != nullptr) {
                *error = "logical device " + std::to_string(i) + ": " + local_error;
            }
            return false;
        }
    }
    // CODEX-P1-002 / LONG_RUN_2 §12.3.2: explicit upload completion. The
    // DeviceAgent issued async H2D + table publish + cudaEventRecord on its
    // dedicated upload stream. Wait on each device's completion event here
    // (per-stream wait; no cudaDeviceSynchronize against persistent kernels)
    // so set_program can safely publish a program that observes the new
    // arena/table/pool. Every CUDA return is checked; on failure the
    // scheduler is Poisoned before the gate releases.
    for (uint32_t i = 0u; i < (uint32_t)MAX_DEVICES; i++) {
        if (agents_[i]) {
            cudaError_t status = cudaSetDevice(gpu_ids_[i]);
            if (status != cudaSuccess) {
                dense_load_state_.store(kDenseLoadStatePoisoned,
                                        std::memory_order_release);
                if (error != nullptr) {
                    *error = "cudaSetDevice(gpu " + std::to_string(gpu_ids_[i])
                             + ") failed: " + cudaGetErrorString(status);
                }
                return false;
            }
            status = cudaEventSynchronize(agents_[i]->GetDenseWeightUploadDoneEvent());
            if (status != cudaSuccess) {
                dense_load_state_.store(kDenseLoadStatePoisoned,
                                        std::memory_order_release);
                if (error != nullptr) {
                    *error = "DenseWeight upload completion wait failed on "
                             "logical device " + std::to_string(i) + ": "
                             + cudaGetErrorString(status);
                }
                return false;
            }
        }
    }
    // The model-load gate remains held across the following set_program call.
    // A publish failure changes this Installed state to Poisoned before release.
    dense_load_state_.store(kDenseLoadStateInstalled, std::memory_order_release);
    return true;
}

void HostScheduler::MarkDenseLoadPoisoned()
{
    // Caller still owns the model-load gate. Store Poisoned first; EndModelLoad
    // publishes the gate release afterwards.
    dense_load_state_.store(kDenseLoadStatePoisoned, std::memory_order_release);
}

bool HostScheduler::IsDenseLoadPoisoned() const
{
    return dense_load_state_.load(std::memory_order_acquire) == kDenseLoadStatePoisoned;
}

bool HostScheduler::IsDenseLoadInstalled() const
{
    return dense_load_state_.load(std::memory_order_acquire) == kDenseLoadStateInstalled;
}

void HostScheduler::StartActionMonitors()
{
    for (int i = 0; i < (int)active_device_count_; i++) {
        cudaSetDevice(gpu_ids_[i]);
        cudaStreamCreateWithFlags(&memcpy_streams_[i], cudaStreamNonBlocking);
        agents_[i]->StartActionMonitor(memcpy_streams_[i]);
        printf("[Scheduler] ActionMonitor started for logical gpu %d\n", i);
    }
}

void HostScheduler::EnablePeerAccess()
{
    for (int i = 0; i < (int)active_device_count_; i++) {
        cudaSetDevice(gpu_ids_[i]);
        for (int j = 0; j < (int)active_device_count_; j++) {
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
    StartActionMonitors();
    for (int i = 0; i < (int)active_device_count_; i++) {
        cudaSetDevice(gpu_ids_[i]);
        cudaStreamCreateWithFlags(&streams_[i], cudaStreamNonBlocking);
        agents_[i]->SetResultStore(&result_store_);
        agents_[i]->LaunchKernels(streams_[i], streams_[i]);
        agents_[i]->StartMoveIn();
        agents_[i]->StartMoveOut();
        printf("[Scheduler] physical gpu %d (logical %d) launched\n", gpu_ids_[i], i);
    }
    StartFeederThread();
}

void HostScheduler::WaitForStop()
{
    while (true) {
        bool all_stopped = true;
        for (int i = 0; i < (int)active_device_count_; i++) {
            if (agents_[i]->IsStopped() == 0) {
                all_stopped = false;
            } else {
                // This device stopped — warn if any peer is still running
                for (int j = 0; j < (int)active_device_count_; j++) {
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
    // Stop accepting new IPC clients first so no new work arrives mid-teardown.
    StopIpcServer();
    {
        std::lock_guard<std::mutex> lk(feeder_mutex_);
        feeder_stop_ = true;
    }
    feeder_cv_.notify_all();
    if (feeder_thread_.joinable())    feeder_thread_.join();
    if (self_test_thread_.joinable()) self_test_thread_.join();

    for (int i = 0; i < (int)active_device_count_; i++) {
        if (agents_[i]) agents_[i]->Stop();
    }
    for (int i = 0; i < (int)active_device_count_; i++) {
        if (agents_[i]) agents_[i]->StopAllThreads();
    }
    for (int i = 0; i < (int)active_device_count_; i++) {
        agents_[i].reset();
    }

    for (int i = 0; i < (int)active_device_count_; i++) {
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
    if (h_router_map_) {
        cudaFreeHost(h_router_map_);
        h_router_map_ = nullptr;
    }
}

bool HostScheduler::IsAllStopped() const
{
    for (int i = 0; i < (int)active_device_count_; i++) {
        if (agents_[i]->IsStopped() == 0) return false;
    }
    return true;
}

void HostScheduler::CheckInputBufferStatus()
{
    for (int i = 0; i < (int)active_device_count_; i++) {
        printf("[Scheduler] gpu %d:\n", i);
        agents_[i]->CheckInputBufferStatus();
    }
}

void HostScheduler::CheckOutputBufferStatus()
{
    for (int i = 0; i < (int)active_device_count_; i++) {
        printf("[Scheduler] gpu %d:\n", i);
        agents_[i]->CheckOutputBufferStatus();
    }
}

void HostScheduler::CheckTokenQueueStatus()
{
    for (int i = 0; i < (int)active_device_count_; i++)
        agents_[i]->CheckTokenQueueStatus();
}

void HostScheduler::CheckCoordRequestStatus()
{
    for (int i = 0; i < (int)active_device_count_; i++)
        agents_[i]->CheckCoordRequestStatus();
}

void HostScheduler::CheckRouterMapStatus()
{
    if (!h_router_map_) return;
    printf("[RouterMap] expert 1:");
    for (int d = 0; d < (int)active_device_count_; d++)
        printf("  dev%d=%u", d, h_router_map_->expert_to_devices[1][d]);
    printf("\n");
    printf("[RouterMap] expert 33:");
    for (int d = 0; d < (int)active_device_count_; d++)
        printf("  dev%d=%u", d, h_router_map_->expert_to_devices[33][d]);
    printf("\n");
    printf("[RouterMap] expert 65:");
    for (int d = 0; d < (int)active_device_count_; d++)
        printf("  dev%d=%u", d, h_router_map_->expert_to_devices[65][d]);
    printf("\n");
}

void HostScheduler::PrintFinalStatus()
{
    for (int i = 0; i < (int)active_device_count_; i++) {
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

    const auto deadline = std::chrono::steady_clock::now() + timeout;
    BlockInputAdmission();
    if (!WaitAcceptedInputDrained(deadline)) {
        UnblockInputAdmission();
        return HostCommandResult::Timeout;
    }

    HostCommandResult final_result = HostCommandResult::Ok;
    for (int i = 0; i < (int)active_device_count_; i++) {
        std::chrono::milliseconds remaining = RemainingUntil(deadline);
        if (remaining.count() <= 0) {
            final_result = HostCommandResult::Timeout;
            break;
        }
        HostCommandResult result = agents_[i]->SendCommand(
            HostCommandType::SetPipeline,
            &payload,
            sizeof(payload),
            remaining);
        if (result != HostCommandResult::Ok && final_result == HostCommandResult::Ok) {
            final_result = result;
        }
    }
    UnblockInputAdmission();
    return final_result;
}

HostCommandResult HostScheduler::set_program(
    const SetProgramPayload& payload,
    std::chrono::milliseconds timeout)
{
    // (0) Host fail-fast: reject a malformed program before any device round-trip or admission
    //     block — the SAME validator the device install and Gate A use.
    ProgramUnroll unroll;
    HostCommandResult vr = ValidateAndUnrollProgram(payload, unroll);
    if (vr != HostCommandResult::Ok) return vr;

    const auto deadline = std::chrono::steady_clock::now() + timeout;
    // (1) Quiesce: stop admission + drain old-program work (reuse the existing helpers).
    BlockInputAdmission();
    if (!WaitAcceptedInputDrained(deadline)) {
        UnblockInputAdmission();
        return HostCommandResult::Timeout;
    }

    // (2) Install on every device, collect acks.
    HostCommandResult final_result = HostCommandResult::Ok;
    for (int i = 0; i < (int)active_device_count_; i++) {
        std::chrono::milliseconds remaining = RemainingUntil(deadline);
        if (remaining.count() <= 0) {
            final_result = HostCommandResult::Timeout;
            break;
        }
        HostCommandResult result = agents_[i]->SendCommand(
            HostCommandType::SetProgram, &payload, sizeof(payload), remaining);
        if (result != HostCommandResult::Ok && final_result == HostCommandResult::Ok) {
            final_result = result;
        }
    }

    // (3) On FULL ack only: publish the feeder entry_pc on every agent (+ host snapshot mirror).
    //     ORDER IS LOAD-BEARING — entry publish (3) must precede UnblockInputAdmission (4), else
    //     the feeder could resume and stamp blocks with the stale/INVALID_PC entry.
    if (final_result == HostCommandResult::Ok) {
        for (int i = 0; i < (int)active_device_count_; i++) {
            agents_[i]->SetActiveProgramEntryPc(payload.entry_pc);
            if (agents_[i]->GetHostProgram() != nullptr) {
                agents_[i]->GetHostProgram()->entry_pc = payload.entry_pc;
                agents_[i]->GetHostProgram()->n_steps  = unroll.n_steps;
            }
        }
    }
    // On partial failure, leave the previous accepted program + feeder entry untouched.

    // (4) Resume admission.
    UnblockInputAdmission();
    return final_result;
}

HostCommandResult HostScheduler::update_config(
    ConfigField field,
    uint32_t value,
    std::chrono::milliseconds timeout)
{
    static constexpr int MAX_UPDATE_CONFIG_RETRIES = 3;
    UpdateConfigPayload payload{};
    payload.field = field;
    payload.value = value;

    HostCommandResult final_result = HostCommandResult::Ok;
    for (int i = 0; i < (int)active_device_count_; i++) {
        HostCommandResult r = HostCommandResult::Timeout;
        for (int attempt = 0; attempt < MAX_UPDATE_CONFIG_RETRIES; attempt++) {
            r = agents_[i]->SendCommand(
                HostCommandType::UpdateConfig,
                &payload, sizeof(payload), timeout);
            if (r == HostCommandResult::Ok || r == HostCommandResult::InvalidPayload) {
                break;
            }
        }
        if (r != HostCommandResult::Ok && final_result == HostCommandResult::Ok) {
            final_result = r;
        }
    }
    return final_result;
}

HostCommandResult HostScheduler::enable_coord(
    const EnableCoordPayload& payload,
    std::chrono::milliseconds timeout)
{
    HostCommandResult final_result = HostCommandResult::Ok;
    for (int i = 0; i < (int)active_device_count_; i++) {
        HostCommandResult r = agents_[i]->SendCommand(
            HostCommandType::EnableCoord, &payload, sizeof(payload), timeout);
        if (r != HostCommandResult::Ok && final_result == HostCommandResult::Ok) {
            final_result = r;
        }
    }
    if (final_result == HostCommandResult::Ok && payload.slot < MAX_ENABLED_COORDS) {
        std::lock_guard<std::mutex> lk(enabled_coord_mutex_);
        EnabledCoordEntry& e = enabled_coord_mirror_[payload.slot];
        e.condition     = payload.condition;
        e.raises        = payload.raises;
        e.urgency_layer = payload.urgency_layer;
        e.param_slot    = payload.param_slot;
        e.generation++;
        e.enabled       = 1u;
        enabled_coord_configured_[payload.slot] = true;
    }
    return final_result;
}

HostCommandResult HostScheduler::disable_coord(
    uint16_t slot,
    std::chrono::milliseconds timeout)
{
    DisableCoordPayload payload{slot};
    HostCommandResult final_result = HostCommandResult::Ok;
    for (int i = 0; i < (int)active_device_count_; i++) {
        HostCommandResult r = agents_[i]->SendCommand(
            HostCommandType::DisableCoord, &payload, sizeof(payload), timeout);
        if (r != HostCommandResult::Ok && final_result == HostCommandResult::Ok) {
            final_result = r;
        }
    }
    if (final_result == HostCommandResult::Ok && slot < MAX_ENABLED_COORDS) {
        std::lock_guard<std::mutex> lk(enabled_coord_mutex_);
        EnabledCoordEntry& e = enabled_coord_mirror_[slot];
        e.enabled = 0u;
        e.generation++;
        enabled_coord_configured_[slot] = true;
    }
    return final_result;
}

HostCommandResult HostScheduler::update_coord_params(
    const UpdateCoordParamsPayload& payload,
    std::chrono::milliseconds timeout)
{
    HostCommandResult final_result = HostCommandResult::Ok;
    for (int i = 0; i < (int)active_device_count_; i++) {
        HostCommandResult r = agents_[i]->SendCommand(
            HostCommandType::UpdateCoordParams, &payload, sizeof(payload), timeout);
        if (r != HostCommandResult::Ok && final_result == HostCommandResult::Ok) {
            final_result = r;
        }
    }
    if (final_result == HostCommandResult::Ok && payload.slot < MAX_ENABLED_COORDS) {
        std::lock_guard<std::mutex> lk(enabled_coord_mutex_);
        EnabledCoordEntry& e = enabled_coord_mirror_[payload.slot];
        e.param_slot = payload.param_slot;
        e.generation++;
        enabled_coord_configured_[payload.slot] = true;
    }
    return final_result;
}

void HostScheduler::ReadEnabledCoordSnapshot(EnabledCoordEntry* entries, bool* configured,
                                             uint32_t max_n) const
{
    if (entries == nullptr || configured == nullptr) return;
    const uint32_t n = max_n < (uint32_t)MAX_ENABLED_COORDS
                           ? max_n : (uint32_t)MAX_ENABLED_COORDS;
    std::lock_guard<std::mutex> lk(enabled_coord_mutex_);
    for (uint32_t i = 0u; i < n; i++) {
        entries[i] = enabled_coord_mirror_[i];
        configured[i] = enabled_coord_configured_[i];
    }
}

RuntimeConfig HostScheduler::ReadAgentRtCfg(int logical_id) const
{
    cudaSetDevice(gpu_ids_[logical_id]);
    RuntimeConfig h{};
    cudaMemcpy(&h, agents_[logical_id]->GetDeviceRtCfg(),
               sizeof(RuntimeConfig), cudaMemcpyDeviceToHost);
    return h;
}

void HostScheduler::ReadAgentProgramMeta(int logical_id, uint32_t* version,
                                         uint32_t* entry_pc, uint32_t* n_steps) const
{
    cudaSetDevice(gpu_ids_[logical_id]);
    PipelineProgram* d_prog = agents_[logical_id]->GetDeviceProgram();
    unsigned char hdr[sizeof(PipelineProgram)];
    // Header only: version (atomic u32) + entry_pc + n_steps live in the first bytes.
    cudaMemcpy(hdr, d_prog, offsetof(PipelineProgram, steps), cudaMemcpyDeviceToHost);
    if (version)  memcpy(version,  hdr + offsetof(PipelineProgram, version),  sizeof(uint32_t));
    if (entry_pc) memcpy(entry_pc, hdr + offsetof(PipelineProgram, entry_pc), sizeof(uint32_t));
    if (n_steps)  memcpy(n_steps,  hdr + offsetof(PipelineProgram, n_steps),  sizeof(uint32_t));
}

uint32_t HostScheduler::ReadAgentRecvReleased(int logical_id, int sender) const
{
    // Per-slot counters (issue #45): return the ring total for (receiver, sender).
    cudaSetDevice(gpu_ids_[logical_id]);
    uint32_t total = 0u;
    for (int s = 0; s < (int)N_RECV_RING_DEPTH; s++) {
        uint32_t v = 0u;
        cudaMemcpy(&v,
                   reinterpret_cast<const char*>(agents_[logical_id]->GetDeviceRecvReleased()) +
                       ((size_t)sender * N_RECV_RING_DEPTH + s) *
                           sizeof(cuda::atomic<uint32_t, cuda::thread_scope_system>),
                   sizeof(uint32_t), cudaMemcpyDeviceToHost);
        total += v;
    }
    return total;
}

uint32_t HostScheduler::ReadAgentWorkPoolFree(int logical_id) const
{
    cudaSetDevice(gpu_ids_[logical_id]);
    uint32_t v = 0u;
    cudaMemcpy(&v, agents_[logical_id]->GetDeviceWorkPoolFree(),
               sizeof(uint32_t), cudaMemcpyDeviceToHost);
    return v;
}

BufferStatus HostScheduler::ReadAgentWorkStatus(int logical_id, uint32_t slab) const
{
    cudaSetDevice(gpu_ids_[logical_id]);
    DataBlock* d_blk = nullptr;
    cudaMemcpy(&d_blk, agents_[logical_id]->GetDeviceWorkPool() + slab,
               sizeof(DataBlock*), cudaMemcpyDeviceToHost);
    unsigned char raw[sizeof(DataBlock)];
    cudaMemcpy(raw, d_blk, sizeof(DataBlock), cudaMemcpyDeviceToHost);
    BufferStatus st;
    memcpy(&st, raw + offsetof(DataBlock, status), sizeof(BufferStatus));
    return st;
}

HostScheduler::WorkBlockDebug
HostScheduler::ReadAgentWorkDebug(int logical_id, uint32_t slab) const
{
    cudaSetDevice(gpu_ids_[logical_id]);
    DataBlock* d_blk = nullptr;
    cudaMemcpy(&d_blk, agents_[logical_id]->GetDeviceWorkPool() + slab,
               sizeof(DataBlock*), cudaMemcpyDeviceToHost);
    DataBlock h{};
    cudaMemcpy(&h, d_blk, sizeof(DataBlock), cudaMemcpyDeviceToHost);
    WorkBlockDebug out{};
    out.status = h.status.load(cuda::memory_order_relaxed);
    out.pc = h.pc;
    out.request_id = h.request_id;
    out.epoch_id = h.epoch_id;
    out.token_row_n = h.token_row_n;
    out.bound = h.bound_sb != nullptr ? 1u : 0u;
    return out;
}

#ifdef TAPID_TEST_PIPELINE_TRACE
uint32_t HostScheduler::ReadAgentTrace(int logical_id, IssueTraceRecord* out,
                                       uint32_t max_n) const
{
    cudaSetDevice(gpu_ids_[logical_id]);
    IssueTraceRing* d_ring = agents_[logical_id]->GetDeviceTraceRing();
    uint32_t idx = 0u;
    cudaMemcpy(&idx, reinterpret_cast<char*>(d_ring) + offsetof(IssueTraceRing, idx),
               sizeof(uint32_t), cudaMemcpyDeviceToHost);
    uint32_t n = idx < N_TRACE ? idx : N_TRACE;
    if (n > max_n) n = max_n;
    if (n > 0u) {
        cudaMemcpy(out, d_ring, n * sizeof(IssueTraceRecord), cudaMemcpyDeviceToHost);
    }
    return n;
}

void HostScheduler::ResetAgentTrace(int logical_id)
{
    cudaSetDevice(gpu_ids_[logical_id]);
    IssueTraceRing* d_ring = agents_[logical_id]->GetDeviceTraceRing();
    cudaMemset(reinterpret_cast<char*>(d_ring) + offsetof(IssueTraceRing, idx),
               0, sizeof(uint32_t));
}
#endif

#ifdef TAPID_TEST_COORD
void HostScheduler::InjectTestCoord(int logical_id, CoordType type, uint32_t cookie)
{
    agents_[logical_id]->InjectTestCoord(type, cookie);
}

void HostScheduler::ReadAgentCRQ(int logical_id, CoordRequestQueue& out) const
{
    agents_[logical_id]->ReadCRQ(out);
}

void HostScheduler::ReadAgentCGL(int logical_id, CoordGrantList& out) const
{
    agents_[logical_id]->ReadCGL(out);
}

void HostScheduler::TriggerHostSignalProbe(int logical_id, uint32_t signal_id)
{
    agents_[logical_id]->TriggerHostSignalProbe(signal_id);
}

void HostScheduler::TriggerHostSignalOrderProbe(int logical_id)
{
    agents_[logical_id]->TriggerHostSignalOrderProbe();
}

void HostScheduler::SeedLayerTest(int logical_id, const uint32_t pending[COORD_URGENCY_LEVELS])
{
    agents_[logical_id]->SeedLayerTest(pending);
}

void HostScheduler::RunSegmentProbe(int logical_id, uint32_t max_steps, uint32_t target,
                                    uint32_t input_ready, bool reset_progress)
{
    agents_[logical_id]->RunSegmentProbe(max_steps, target, input_ready, reset_progress);
}

void HostScheduler::SetXportDirect(uint32_t val)
{
    for (int i = 0; i < (int)active_device_count_; i++) agents_[i]->SetXportDirect(val);
}

void HostScheduler::TriggerGranterTest(int logical_id)
{
    agents_[logical_id]->TriggerGranterTest();
}
#endif

void HostScheduler::ReadAgentPipeline(int logical_id, uint32_t* version,
                                      uint32_t* n_stages, FuncType* first_func) const
{
    const PipelineDescriptor* p = agents_[logical_id]->GetHostPipeline();
    if (version)    *version    = p->version.load(cuda::memory_order_acquire);
    if (n_stages)   *n_stages   = p->n_stages;
    if (first_func) *first_func = p->stages[0].func;
}

bool HostScheduler::StartIpcServer(const std::string& socket_path)
{
    if (ipc_server_) return true;  // already running
    ipc_server_ = std::make_unique<IpcServer>(this, socket_path);
    if (!ipc_server_->Start()) {
        ipc_server_.reset();
        return false;
    }
    return true;
}

void HostScheduler::StopIpcServer()
{
    if (ipc_server_) {
        ipc_server_->Stop();
        ipc_server_.reset();
    }
}

bool HostScheduler::IpcShutdownRequested() const
{
    return ipc_server_ && ipc_server_->ShutdownRequested();
}

HostCommandResult HostScheduler::update_directive(
    uint32_t stage_idx,
    const StageDirective& directive,
    std::chrono::milliseconds timeout)
{
    UpdateDirectivePayload payload{};
    payload.stage_idx = stage_idx;
    payload.directive = directive;

    const auto deadline = std::chrono::steady_clock::now() + timeout;
    BlockInputAdmission();
    if (!WaitAcceptedInputDrained(deadline)) {
        UnblockInputAdmission();
        return HostCommandResult::Timeout;
    }

    HostCommandResult final_result = HostCommandResult::Ok;
    for (int i = 0; i < (int)active_device_count_; i++) {
        std::chrono::milliseconds remaining = RemainingUntil(deadline);
        if (remaining.count() <= 0) {
            final_result = HostCommandResult::Timeout;
            break;
        }
        HostCommandResult result = agents_[i]->SendCommand(
            HostCommandType::UpdateDirective,
            &payload,
            sizeof(payload),
            remaining);
        if (result != HostCommandResult::Ok && final_result == HostCommandResult::Ok) {
            final_result = result;
        }
    }
    UnblockInputAdmission();
    return final_result;
}

void HostScheduler::BlockInputAdmission()
{
    std::lock_guard<std::mutex> lock(admission_mutex_);
    input_admission_blocked_ = true;
}

void HostScheduler::UnblockInputAdmission()
{
    {
        std::lock_guard<std::mutex> lock(admission_mutex_);
        input_admission_blocked_ = false;
    }
    admission_cv_.notify_all();
}

std::chrono::milliseconds HostScheduler::RemainingUntil(
    std::chrono::steady_clock::time_point deadline) const
{
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
        return std::chrono::milliseconds(0);
    }
    return std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
}

bool HostScheduler::WaitAcceptedInputDrained(
    std::chrono::steady_clock::time_point deadline)
{
    while (std::chrono::steady_clock::now() < deadline) {
        bool feeder_drained = false;
        {
            std::lock_guard<std::mutex> lock(feeder_mutex_);
            feeder_drained = feeder_queue_.empty() && !feeder_inflight_;
        }

        bool devices_drained = true;
        for (int i = 0; i < (int)active_device_count_; i++) {
            if (agents_[i]->HasUnissuedInput()) {
                devices_drained = false;
                break;
            }
        }

        if (feeder_drained && devices_drained) {
            return true;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(HOST_MONITOR_SLEEP_MS));
    }
    return false;
}
