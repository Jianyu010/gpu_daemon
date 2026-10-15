#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <string>
#include <cuda_runtime.h>

#include "core/host_side/host_scheduler.cuh"
#include "core/host_side/graph_builder.cuh"   // load-time graph templates published with SetProgram
#include "tapid/registry.cuh"   // Step 3: per-device registry upload at Initialize
#include "tapid/weights.cuh"

namespace {

// TAPID_SYNTHETIC_EXPERTS overrides the Initialize argument when set, so a GPU
// smoke run can flip synthetic weights on or off without a rebuild. Anything
// other than "0" counts as on.
bool SyntheticExpertsRequested(bool arg_value)
{
    const char* env = std::getenv("TAPID_SYNTHETIC_EXPERTS");
    if (env == nullptr || env[0] == '\0') return arg_value;
    return std::strcmp(env, "0") != 0;
}

// A PipelineDescriptor installed by set_pipeline (with no program loaded) is the
// non-program execution path (pipeline gate B6, phase3 E2E).  S5 workers are
// graph-authoritative, so set_pipeline publishes a one-node graph for it instead
// of depending on the legacy queues.  A later set_program transaction replaces
// this header atomically.
bool BuildPipelineGraph(
    const StageDirective* stages, uint32_t n_stages, uint32_t n_devices,
    tapid::graph::GraphProgramHost* out)
{
    if (out == nullptr || stages == nullptr || n_stages == 0u ||
        n_stages > MAX_PIPELINE_STAGES) {
        return false;
    }
    SOP sop{};
    sop.n_stages = n_stages;
    for (uint32_t i = 0u; i < n_stages; ++i) {
        sop.stage[i] = stages[i];
    }
    Step step{};
    step.flags = STEP_FLAG_TERMINAL;
    // The descriptor has no SOP identity: the node carries the zero node_kind
    // only as an ABI placeholder (the non-program issuer never looks a SOP up),
    // and the issuer tiles it with the SDK default, so the host validates that
    // same policy rather than any registered SOP's.
    const tapid::SopTiling tiling = tapid::DefaultSopTiling((uint16_t)n_stages);
    tapid::graph::GroupNodeStorage group_node{};
    if (tapid::graph::BuildNodeGroupsWithTiling(
            step, sop, tiling, (uint32_t)N_ROWS_BUFFER, (uint32_t)TOKEN_COL_CAP,
            &group_node, n_devices) != tapid::graph::GraphBuildStatus::Ok) {
        return false;
    }

    tapid::graph::GraphProgramHost candidate;
    candidate.entry_pc = 0u;
    // Production acquisition is group-authoritative; the group node is the
    // only device header published.
    candidate.group_nodes.push_back(group_node.node);
    for (uint32_t i = 0u; i < group_node.node.group_count; ++i) {
        candidate.groups.push_back(group_node.groups[i]);
    }
    if (!tapid::graph::GraphFitsDeviceEnvelope(candidate)) return false;
    *out = std::move(candidate);
    return true;
}

}  // namespace

HostScheduler::~HostScheduler()
{
    Shutdown();
}

bool HostScheduler::Initialize(const int* gpu_ids, uint32_t n_devices, bool synthetic_experts,
                               uint32_t work_slabs, uint32_t recv_ring_depth)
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
    // Issue #187 launch-time pool validation (before any allocation): realized
    // counts must be non-zero and within the compile-time caps that size the tables.
    if (work_slabs == 0u || work_slabs > (uint32_t)MAX_WORK_SLABS_CAP) {
        fprintf(stderr, "[Scheduler] Initialize: work_slabs=%u out of range [1,%zu]\n",
                work_slabs, MAX_WORK_SLABS_CAP);
        return false;
    }
    if (recv_ring_depth == 0u || recv_ring_depth > (uint32_t)MAX_RECV_RING_DEPTH_CAP) {
        fprintf(stderr, "[Scheduler] Initialize: recv_ring_depth=%u out of range [1,%zu]\n",
                recv_ring_depth, MAX_RECV_RING_DEPTH_CAP);
        return false;
    }
    work_slabs_ = work_slabs;
    recv_ring_depth_ = recv_ring_depth;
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
        agents_[i] = std::make_unique<DeviceAgent>(gpu_ids_[i], (int)i, active_device_count_,
                                                   work_slabs_, recv_ring_depth_);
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

    // Nothing to run yet: the startup PipelineDescriptor is empty (n_stages == 0) and
    // no program is loaded, so there is no graph to publish. The graph header stays
    // empty until set_pipeline or set_program publishes one, and SubmitTokenTyped
    // refuses work (NoExecutionPlan) until then.
    printf("[Scheduler] no execution plan installed; awaiting set_program or set_pipeline\n");
    EnablePeerAccess();
    // Router map first: BindExpertPoolUnquiesced rewrites a device's column, and
    // AllocateSharedRouterMap seeds the whole table with the legacy home layout.
    // Seeding after a bind would silently discard the bind's routing.
    AllocateSharedRouterMap();

    // Weight ingest. In production nothing happens here: the pool stays UNBOUND
    // until its real owner calls BindExpertPool. Synthetic mode stands up the
    // upstream stand-in and binds it through that same door, so tests exercise
    // the production path rather than a backdoor.
    if (SyntheticExpertsRequested(synthetic_experts)) {
        for (uint32_t i = 0; i < active_device_count_; i++) {
            synthetic_pools_[i] = std::make_unique<SyntheticExpertPool>();
            const bool ok =
                synthetic_pools_[i]->Create(gpu_ids_[i], i) &&
                BindExpertPoolUnquiesced((int)i,
                                         synthetic_pools_[i]->base(),
                                         synthetic_pools_[i]->ids(),
                                         synthetic_pools_[i]->offsets(),
                                         synthetic_pools_[i]->count(),
                                         synthetic_pools_[i]->dtype(),
                                         /*take_ownership=*/false);
            if (!ok) {
                fprintf(stderr, "[Scheduler] synthetic expert pool failed on logical device %u\n", i);
                for (uint32_t k = 0; k < active_device_count_; k++) {
                    agents_[k].reset();
                    synthetic_pools_[k].reset();
                }
                active_device_count_ = 0u;
                return false;
            }
        }
    } else {
        printf("[Scheduler] expert weight pool UNBOUND on all %u device(s) — "
               "waiting for a client to call BindExpertPool. Tokens submitted "
               "before that will fail weight resolution.\n", active_device_count_);
    }

    WireUpCrossDevicePointers();
    return true;
}

bool HostScheduler::BindExpertPoolUnquiesced(int logical_id, void* base, const uint32_t* ids,
                                             const uint32_t* offsets_elems, uint32_t n,
                                             DType dtype, bool take_ownership)
{
    if (logical_id < 0 || logical_id >= (int)active_device_count_ || !agents_[logical_id]) {
        fprintf(stderr, "[Scheduler] BindExpertPool: logical id %d outside active pool [0,%u)\n",
                logical_id, active_device_count_);
        return false;
    }
    if (ids == nullptr || n == 0u) {
        fprintf(stderr, "[Scheduler] BindExpertPool: null or empty id list\n");
        return false;
    }
    // Validate BEFORE touching anything: ids index ExpertRouterMap.expert_to_devices,
    // so an out-of-range id is an out-of-bounds write, and EXPERT_ID_UNBOUND as a
    // real id would be indistinguishable from an unbound slot.
    for (uint32_t k = 0; k < n; k++) {
        if (ids[k] >= (uint32_t)MAX_EXPERT_ID) {
            fprintf(stderr, "[Scheduler] BindExpertPool: expert id %u >= MAX_EXPERT_ID %zu; "
                            "nothing was bound\n", ids[k], MAX_EXPERT_ID);
            return false;
        }
    }

    if (!agents_[logical_id]->BindExpertPool(base, ids, offsets_elems, n, dtype,
                                             take_ownership)) {
        return false;
    }

    // Routing must agree with the pool that was just installed. Without this the
    // map keeps the launch-time home layout (expert / N_LOCAL_EXPERT_PER_DEVICE),
    // so any non-contiguous placement sends tokens to a device that does not hold
    // the expert — or drops them while the owner sits idle.
    if (h_router_map_ != nullptr) {
        for (uint32_t e = 0; e < (uint32_t)MAX_EXPERT_ID; e++) {
            h_router_map_->expert_to_devices[e][logical_id] = 0u;
        }
        for (uint32_t k = 0; k < n; k++) {
            h_router_map_->expert_to_devices[ids[k]][logical_id] = 1u;
        }
    }
    return true;
}

bool HostScheduler::BindExpertPool(int logical_id, void* base, const uint32_t* ids,
                                   const uint32_t* offsets_elems, uint32_t n, DType dtype,
                                   bool take_ownership, std::chrono::milliseconds timeout)
{
    // Quiesce admission so no NEW batch is admitted mid-swap. This does NOT drain
    // already-issued jobs — see the header comment; the caller owns that window.
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    BlockInputAdmission();
    if (!WaitAcceptedInputDrained(deadline)) {
        UnblockInputAdmission();
        fprintf(stderr, "[Scheduler] BindExpertPool: input did not drain within timeout; "
                        "nothing was bound\n");
        return false;
    }
    const bool ok = BindExpertPoolUnquiesced(logical_id, base, ids, offsets_elems, n,
                                             dtype, take_ownership);
    UnblockInputAdmission();
    return ok;
}

bool HostScheduler::IsExpertPoolBound() const
{
    if (active_device_count_ == 0u) return false;
    for (uint32_t i = 0; i < active_device_count_; i++) {
        if (!agents_[i] || !agents_[i]->IsExpertPoolBound()) return false;
    }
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

    // Runtime-derived active sizes (issue #63/#187): reception rings exist only for
    // active senders, at the launch-time depth; the descriptor TABLE capacity stays
    // MAX_WORK_POOL_TOTAL.
    const uint32_t active_recv_slabs = active_device_count_ * recv_ring_depth_;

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
        // kv_cache_mgr + decode-loop ctl (issue #190): stable daemon-lifetime
        // pointers; contents published later by DeviceAgent::KvConfigure.
        cfg.kv_cache              = agents_[i]->GetDeviceKvCache();
        cfg.decode_ctl            = agents_[i]->GetDeviceDecodeCtl();
        cfg.sb                    = agents_[i]->GetDeviceSBArray();
        cfg.sb_size               = N_SCORE_BOARD;
        cfg.pipeline              = agents_[i]->GetDevicePipeline();
        cfg.program               = agents_[i]->GetDeviceProgram();   // Step 2 HBM pc-program
        cfg.graph                 = agents_[i]->GetDeviceGraph();     // graph templates for that program
        cfg.health                = agents_[i]->GetDeviceHealth();
        cfg.health_tracker        = agents_[i]->GetDeviceHealthTracker();
        cfg.node_rt               = agents_[i]->GetDeviceNodeRuntime();
        cfg.hcq                   = agents_[i]->GetDeviceHCQ();
        cfg.batch_ctx             = agents_[i]->GetDeviceBatchContext();
        cfg.rt_cfg                = agents_[i]->GetDeviceRtCfg();
        cfg.ds                    = agents_[i]->GetDeviceDS();
        cfg.wsb                   = agents_[i]->GetDeviceWSB();
        cfg.stop_word             = agents_[i]->GetDeviceStopWord();
        cfg.stop_flag             = agents_[i]->GetDeviceStopFlag();
        // Phase 5a Step 1 data substrate (replaces ti/to/ibuf).
        cfg.term_in               = agents_[i]->GetDeviceTermIn();
        cfg.term_out              = agents_[i]->GetDeviceTermOut();
        cfg.term_in_size          = N_TERMINAL;
        cfg.term_out_size         = N_TERMINAL;
        // Issue #162: HBM terminal-status mirrors (allocated in DeviceMemAlloc).
        cfg.term_in_hint          = agents_[i]->GetDeviceTermInHint();
        cfg.term_out_hint         = agents_[i]->GetDeviceTermOutHint();
        cfg.work_pool             = agents_[i]->GetDeviceWorkPool();
        // Runtime pool size = local slabs + ACTIVE recv rings (issue #63/#187); the
        // trailing [active, MAX] ring-table cells exist but are never scanned.
        cfg.work_pool_size        = work_slabs_ + active_recv_slabs;
        cfg.work_slabs            = work_slabs_;
        cfg.recv_ring_depth       = recv_ring_depth_;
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
#ifdef TAPID_TEST_CORE_PROFILE
        cfg.core_profile          = agents_[i]->GetDeviceCoreProfile();
#endif
        for (int j = 0; j < (int)active_device_count_; j++) {
            cfg.peer_crq[j]     = agents_[j]->GetDeviceHRQ();
            cfg.peer_drain_sig[j] = agents_[j]->GetDeviceDrainSig();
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
            // Only ACTIVE ring slots are allocated on device j (issue #63/#187);
            // table cells [active_recv_slabs, MAX_RECV_SLABS) stay null.
            for (uint32_t k = 0; k < active_recv_slabs; k++) {
                cfg.peer_recv_block[j][k] =
                    agents_[j]->GetWorkBlockDesc((uint32_t)(work_slabs_ + k));
            }
        }
        agents_[i]->UploadDeviceConfig(cfg);
        printf("[Scheduler] DeviceConfig uploaded to logical gpu %d (physical %d)\n",
               i, gpu_ids_[i]);
    }
}

namespace {
bool WaitDenseWeightPublish(DeviceAgent* agent, int physical_gpu,
                            std::string* error)
{
    cudaError_t status = cudaSetDevice(physical_gpu);
    if (status == cudaSuccess) {
        status = cudaEventSynchronize(agent->GetDenseWeightUploadDoneEvent());
    }
    if (status == cudaSuccess) return true;
    if (error != nullptr) {
        *error = std::string("DenseWeight publication wait failed: ") +
                 cudaGetErrorString(status);
    }
    return false;
}
}  // namespace

bool HostScheduler::BindDenseWeights(int logical_id,
                                     const tapid::WeightPoolDesc& desc,
                                     std::chrono::milliseconds timeout,
                                     std::string* error)
{
    std::lock_guard<std::mutex> serial(weight_bind_mutex_);
    if (logical_id < 0 || logical_id >= (int)active_device_count_ ||
        !agents_[logical_id]) {
        if (error != nullptr) *error = "logical device is outside the active pool";
        return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    BlockInputAdmission();
    if (!WaitAcceptedInputDrained(deadline)) {
        UnblockInputAdmission();
        if (error != nullptr) *error = "input did not drain before DenseWeight bind";
        return false;
    }
    std::string local_error;
    bool ok = agents_[logical_id]->BindDenseWeights(desc, local_error);
    if (ok) ok = WaitDenseWeightPublish(agents_[logical_id].get(),
                                        gpu_ids_[logical_id], &local_error);
    UnblockInputAdmission();
    if (!ok && error != nullptr) *error = local_error;
    return ok;
}

bool HostScheduler::BindDenseWeightsFromHost(
    int logical_id, const tapid::HostWeightPoolDesc& desc,
    std::chrono::milliseconds timeout, std::string* error)
{
    std::lock_guard<std::mutex> serial(weight_bind_mutex_);
    if (logical_id < 0 || logical_id >= (int)active_device_count_ ||
        !agents_[logical_id]) {
        if (error != nullptr) *error = "logical device is outside the active pool";
        return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    BlockInputAdmission();
    if (!WaitAcceptedInputDrained(deadline)) {
        UnblockInputAdmission();
        if (error != nullptr) *error = "input did not drain before DenseWeight bind";
        return false;
    }
    std::string local_error;
    bool ok = agents_[logical_id]->BindDenseWeightsFromHost(desc, local_error);
    if (ok) ok = WaitDenseWeightPublish(agents_[logical_id].get(),
                                        gpu_ids_[logical_id], &local_error);
    UnblockInputAdmission();
    if (!ok && error != nullptr) *error = local_error;
    return ok;
}

bool HostScheduler::IsDenseWeightBound(int logical_id) const
{
    return logical_id >= 0 && logical_id < (int)active_device_count_ &&
           agents_[logical_id] && agents_[logical_id]->IsDenseWeightBound();
}

bool HostScheduler::IsWeightBound(int logical_id) const
{
    return logical_id >= 0 && logical_id < (int)active_device_count_ &&
           agents_[logical_id] &&
           (agents_[logical_id]->IsDenseWeightBound() ||
            agents_[logical_id]->IsExpertPoolBound());
}

// ---------------------------------------------------------------------------
// kv_cache_mgr control doors (issue #190 decode design §3.1). Fan-out to every
// active device — each device owns its own descriptor table, decode-ctl table
// and KV pool, and that device's persistent kernel reads only its local copy.
// ---------------------------------------------------------------------------

bool HostScheduler::KvConfigure(uint32_t max_slots, uint32_t max_len,
                                const uint32_t* layer_kinds, uint32_t n_layers,
                                uint32_t paged_stride_elems,
                                uint64_t fixed_state_elems, DType paged_dtype,
                                DType fixed_dtype,
                                const tapid::DecodeLoopCtl& decode_cfg,
                                std::chrono::milliseconds timeout,
                                std::string* error)
{
    std::lock_guard<std::mutex> serial(weight_bind_mutex_);
    if (active_device_count_ == 0u) {
        if (error != nullptr) *error = "no active devices";
        return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    BlockInputAdmission();
    if (!WaitAcceptedInputDrained(deadline)) {
        UnblockInputAdmission();
        if (error != nullptr) *error = "input did not drain before kv configure";
        return false;
    }
    bool ok = true;
    std::string first_error;
    for (uint32_t i = 0; i < active_device_count_; i++) {
        std::string local_error;
        if (!agents_[i]->KvConfigure(max_slots, max_len, layer_kinds, n_layers,
                                     paged_stride_elems, fixed_state_elems,
                                     paged_dtype, fixed_dtype, decode_cfg,
                                     local_error)) {
            if (ok) { ok = false; first_error = "[gpu" + std::to_string(i) + "] " + local_error; }
        }
    }
    UnblockInputAdmission();
    if (!ok && error != nullptr) *error = first_error;
    return ok;
}

bool HostScheduler::KvAllocSequence(uint32_t slot, uint32_t prompt_len,
                                    uint32_t max_new_tokens, std::string* error)
{
    // No admission quiesce: the target slot's regions are idle (in_use=0), so
    // the row publish races nothing. The 64-bit sequence id is issued ONCE
    // here and handed to every device (review 1.4: a TP group must bind the
    // same identity everywhere).
    const uint64_t seq = kv_next_seq_id_++;
    // PR#201 review finding 6: the slot key is about to be reused — retire
    // any results the dead generation left queued under it. A canceled
    // sequence's uncollected decode entries would otherwise be handed to the
    // NEXT sequence that fetches the same key (the store outlives
    // generations; only the identity table moves on). Done once here, not
    // per agent: the store is shared across the TP group.
    result_store_.RetireGeneration(slot, seq);
    bool ok = true;
    std::string first_error;
    for (uint32_t i = 0; i < active_device_count_; i++) {
        std::string local_error;
        if (!agents_[i]->KvAllocSequence(slot, prompt_len, max_new_tokens,
                                         seq, local_error)) {
            if (ok) { ok = false; first_error = "[gpu" + std::to_string(i) + "] " + local_error; }
        }
    }
    if (!ok && error != nullptr) *error = first_error;
    return ok;
}

bool HostScheduler::KvReleaseSequence(uint32_t slot, std::string* error)
{
    // Idempotent: releasing an inactive slot is a no-op on every device.
    bool ok = true;
    std::string first_error;
    for (uint32_t i = 0; i < active_device_count_; i++) {
        std::string local_error;
        if (!agents_[i]->KvReleaseSequence(slot, local_error)) {
            if (ok) { ok = false; first_error = "[gpu" + std::to_string(i) + "] " + local_error; }
        }
    }
    if (!ok && error != nullptr) *error = first_error;
    return ok;
}

bool HostScheduler::KvSetPages(uint32_t slot, const uint32_t* page_ids,
                               uint32_t n_pages, std::string* error)
{
    bool ok = true;
    std::string first_error;
    for (uint32_t i = 0; i < active_device_count_; i++) {
        std::string local_error;
        if (!agents_[i]->KvSetPages(slot, page_ids, n_pages, local_error)) {
            if (ok) { ok = false; first_error = "[gpu" + std::to_string(i) + "] " + local_error; }
        }
    }
    if (!ok && error != nullptr) *error = first_error;
    return ok;
}

void HostScheduler::KvSetFiller(bool filler)
{
    for (uint32_t i = 0; i < active_device_count_; i++)
        agents_[i]->KvSetFiller(filler);
}

bool HostScheduler::KvDumpAudit(std::string& out)
{
    bool ok = true;
    for (uint32_t i = 0; i < active_device_count_; i++) {
        std::string local;
        if (agents_[i]->KvDumpAudit(local)) {
            out += local;
        } else {
            ok = false;
            out += "[gpu" + std::to_string(i) + "] audit failed: " + local + "\n";
        }
    }
    return ok;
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
        agents_[i]->SetExpertReroute([this](int source, uint64_t id, const void* data,
                size_t elements, DType dtype, uint32_t rows, uint32_t cols, uint32_t expert) {
            const uint32_t source_rows = agents_[source]->OutstandingExpertRows();
            int target = -1;
            uint32_t best = source_rows;
            for (uint32_t g = 0; g < active_device_count_; ++g) {
                if ((int)g == source || !h_router_map_->expert_to_devices[expert][g]) continue;
                const uint32_t pending = agents_[g]->OutstandingExpertRows();
                // Moving this whole carrier must reduce the larger remaining-row count.
                if ((uint64_t)pending + rows < source_rows && pending < best) {
                    best = pending; target = (int)g;
                }
            }
            return target >= 0 && agents_[target]->FeedToken(id, data, elements, dtype,
                rows, cols, expert, 0u, &h_router_map_->expert_to_devices[expert][target],
                /*nonblocking=*/true, /*allow_reroute=*/false);
        });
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
    // A feeder can be blocked in a full per-device queue after a failed request.
    // Wake those admissions before joining; buffers remain alive until all joins.
    for (int i = 0; i < (int)active_device_count_; i++) {
        if (agents_[i]) agents_[i]->Stop();
    }
    if (feeder_thread_.joinable())    feeder_thread_.join();
    if (self_test_thread_.joinable()) self_test_thread_.join();

    for (int i = 0; i < (int)active_device_count_; i++) {
        if (agents_[i]) agents_[i]->StopAllThreads();
    }
    for (int i = 0; i < (int)active_device_count_; i++) {
        agents_[i].reset();
    }
    // After the agents: a synthetic pool is bound non-owning, so its memory must
    // outlive the agent that referenced it.
    for (int i = 0; i < (int)MAX_DEVICES; i++) {
        synthetic_pools_[i].reset();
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
    if (stages.empty() || stages.size() > MAX_PIPELINE_STAGES) {
        return HostCommandResult::InvalidPayload;
    }

    bool pipeline_authoritative = true;
    for (uint32_t i = 0u; i < active_device_count_; ++i) {
        const PipelineProgram* program = agents_[i]->GetHostProgram();
        pipeline_authoritative &= program == nullptr || program->n_steps == 0u;
    }
    tapid::graph::GraphProgramHost pipeline_graph;
    if (pipeline_authoritative &&
        !BuildPipelineGraph(
            stages.data(), (uint32_t)stages.size(), active_device_count_,
            &pipeline_graph)) {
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

    if (pipeline_authoritative) {
        for (uint32_t i = 0u; i < active_device_count_; ++i) {
            std::string graph_error;
            if (!agents_[i]->UploadGraphProgram(pipeline_graph, graph_error)) {
                fprintf(stderr,
                        "[Scheduler] set_pipeline graph upload failed on device %u: %s\n",
                        i, graph_error.c_str());
                UnblockInputAdmission();
                return HostCommandResult::InvalidPayload;
            }
        }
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
    std::chrono::milliseconds timeout,
    const tapid::ps::ParallelPlan& plan)
{
    // (0) Host fail-fast: reject a malformed program before any device round-trip or admission
    //     block — the SAME validator the device install and Gate A use.
    const tapid::ps::ParallelPlan normalized = tapid::ps::NormalizePlan(plan);
    ProgramUnroll unroll;
    // Lower with the plan exactly as the device will, so the graph below is
    // built over the PHYSICAL program and reserve_peak includes inserted nodes.
    HostCommandResult vr = ValidateAndUnrollProgram(payload, unroll, work_slabs_, &normalized);
    if (vr != HostCommandResult::Ok) return vr;

    // (0a) Load-time plan validation (issue #187, §5): groups vs the launched
    //     device set, tp/pp arity, and the I1/I2 pool sufficiency against the
    //     program's real entry reserve peak. Fails with a pointer to the launch
    //     knob to raise — never a rebuild.
    {
        tapid::ps::LaunchCaps caps{active_device_count_, work_slabs_, recv_ring_depth_};
        const tapid::ps::ValidateResult vr_plan =
            tapid::ps::ValidatePlan(normalized, caps, unroll.reserve_peak[unroll.entry_pc]);
        if (vr_plan.err != tapid::ps::ValidateErr::Ok) {
            if (vr_plan.err == tapid::ps::ValidateErr::PoolInsufficient) {
                fprintf(stderr,
                        "[Host] set_program: plan rejected — launch pools too small. "
                        "Raise work_slabs to >= %u and/or recv_ring_depth to >= %u at launch\n",
                        vr_plan.pool.need_work_slabs, vr_plan.pool.need_recv_ring_depth);
            } else {
                fprintf(stderr, "[Host] set_program: plan rejected — ValidatePlan err %u\n",
                        (uint32_t)vr_plan.err);
            }
            return HostCommandResult::InvalidPayload;
        }
    }

    // (0b) ...and reject one that cannot be TEMPLATED, for the same reason and
    //      in the same place. The graph is the acquisition authority since S5:
    //      a program with no graph publishes no list, so no worker can ever
    //      acquire a job for it. Accepting such a program used to be right —
    //      the queues ran it and the graph was only a shadow — and would now
    //      install a program that silently never runs. Vocabulary validity is
    //      no longer sufficient for loadability; schedulability is the contract.
    //
    //      Built at the carrier envelope (N_ROWS_BUFFER rows, TOKEN_COL_CAP
    //      entry width), not at a batch shape: row groups beyond the actual
    //      batch get zero jobs at InitDynamicBatch time (design §5), and every
    //      stage's real column width comes from its own dimension rule, so the
    //      entry width only has to be an upper bound.
    //
    //      Before the quiesce, so a rejected program costs nothing: no
    //      admission block, no drain, no device touched, previous program live.
    tapid::graph::GraphProgramHost graph_host;
    const tapid::graph::GraphBuildStatus gs = tapid::graph::BuildDynamicGraphProgram(
        unroll, (uint32_t)N_ROWS_BUFFER, (uint32_t)TOKEN_COL_CAP, &graph_host,
        active_device_count_);
    if (gs != tapid::graph::GraphBuildStatus::Ok) {
        fprintf(stderr,
                "[Host] set_program: program cannot be templated (graph build "
                "status %u) — rejected; the installed program is untouched\n",
                (uint32_t)gs);
        return HostCommandResult::InvalidPayload;
    }
    if (!tapid::graph::GraphFitsDeviceEnvelope(graph_host)) {
        fprintf(stderr,
                "[Host] set_program: graph exceeds the device template envelope "
                "(%zu group nodes, %zu groups) — rejected\n",
                graph_host.group_nodes.size(), graph_host.groups.size());
        return HostCommandResult::InvalidPayload;
    }

    const auto deadline = std::chrono::steady_clock::now() + timeout;
    // (1) Quiesce: stop admission + drain old-program work (reuse the existing helpers).
    BlockInputAdmission();
    if (!WaitAcceptedInputDrained(deadline)) {
        UnblockInputAdmission();
        return HostCommandResult::Timeout;
    }

    // (1b) Publish the templates built in (0b) BEFORE the device publishes the
    //      new program version. Admission is blocked and old work is drained
    //      here, so no reader is live.
    //
    //      Two phases across devices, because the graph is now mandatory: stage
    //      the arenas everywhere first, and only commit the headers once every
    //      device has staged. A one-phase loop that failed on device 3 would
    //      leave devices 0-2 pointing at a graph for a program that never
    //      installs — a mismatch no device could detect. Staging touches only
    //      the arena the device is NOT reading, so abandoning it is free.
    for (int i = 0; i < (int)active_device_count_; i++) {
        std::string graph_error;
        if (!agents_[i]->StageGraphProgram(graph_host, graph_error)) {
            fprintf(stderr,
                    "[Host] set_program: graph staging failed on device %d: %s "
                    "— rejected; every device keeps its previous graph\n",
                    i, graph_error.c_str());
            UnblockInputAdmission();
            return HostCommandResult::InvalidPayload;
        }
    }
    for (int i = 0; i < (int)active_device_count_; i++) {
        std::string graph_error;
        if (!agents_[i]->CommitGraphProgram(graph_error)) {
            // A 40-byte copy onto a device that just accepted its arenas. If
            // this fails the card is in trouble; say so and stop rather than
            // installing a program half the fleet cannot schedule.
            fprintf(stderr,
                    "[Host] set_program: graph publish failed on device %d: %s\n",
                    i, graph_error.c_str());
            UnblockInputAdmission();
            return HostCommandResult::Timeout;
        }
    }

    // (1c) Publish the plan into every device's mailbox. Admission is blocked
    //      and old work drained, so no JobIssuer reads a plan mid-change; the
    //      device copies mailbox -> installed inside the SetProgram seqlock.
    for (int i = 0; i < (int)active_device_count_; i++) {
        cudaSetDevice(gpu_ids_[i]);
        if (!tapid::ps::PublishPlanMailbox(normalized)) {
            fprintf(stderr, "[Host] set_program: plan publish failed on device %d\n", i);
            UnblockInputAdmission();
            return HostCommandResult::Timeout;
        }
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
        {
            // publish the plan only on a full install; the device restarted its
            // feed-sequence counter in ApplySetProgram, so the host does too.
            std::lock_guard<std::mutex> lk(plan_mu_);
            plan_ = normalized;
            next_feed_seq_ = 0u;
        }
        result_store_.SetReplicaPolicy(
            tapid::ps::ResultCopiesForPlan(normalized),
            (uint32_t)normalized.residual_owner,
            (normalized.flags & tapid::ps::PLAN_VERIFY_REPLICAS) != 0u);
        for (int i = 0; i < (int)active_device_count_; i++) {
            // The PHYSICAL entry: lowering can shift it (a PP route before the
            // entry step); equal to payload.entry_pc for every non-lowered plan.
            agents_[i]->SetActiveProgramEntryPc(unroll.entry_pc);
            if (agents_[i]->GetHostProgram() != nullptr) {
                agents_[i]->GetHostProgram()->entry_pc = unroll.entry_pc;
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
    // Demand accounting is opt-in for row-preserving expert requests. It
    // must be configured before the first accepted input in this session. The
    // generic admission drain does not prove that issued GPU jobs have finished.
    std::unique_lock<std::mutex> balance_lock(weight_bind_mutex_, std::defer_lock);
    const bool balance_change = field == ConfigField::ExpertShareActiveBalance;
    if (balance_change) {
        if (value > 1u || tapid::ps::IsTp(active_plan())) return HostCommandResult::InvalidPayload;
        balance_lock.lock();
        BlockInputAdmission();
        if (!WaitAcceptedInputDrained(std::chrono::steady_clock::now() + timeout)) {
            UnblockInputAdmission();
            return HostCommandResult::Timeout;
        }
        for (uint32_t i = 0; i < active_device_count_; ++i) {
            if (agents_[i]->HasAcceptedInput()) {
                UnblockInputAdmission();
                return HostCommandResult::InvalidPayload;
            }
        }
    }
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
    if (balance_change) {
        if (final_result == HostCommandResult::Ok)
            for (uint32_t i = 0; i < active_device_count_; ++i)
                agents_[i]->SetActiveExpertBalance(value != 0u);
        UnblockInputAdmission();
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
    for (int s = 0; s < (int)recv_ring_depth_; s++) {
        uint32_t v = 0u;
        cudaMemcpy(&v,
                   reinterpret_cast<const char*>(agents_[logical_id]->GetDeviceRecvReleased()) +
                       ((size_t)sender * recv_ring_depth_ + s) *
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

bool HostScheduler::AgentScoreboardsIdle(int logical_id) const
{
    cudaSetDevice(gpu_ids_[logical_id]);
    ScoreBoard** d_sb = agents_[logical_id]->GetDeviceSBArray();
    if (d_sb == nullptr) return true;
    for (uint32_t i = 0; i < (uint32_t)N_SCORE_BOARD; i++) {
        ScoreBoard* sb = nullptr;
        cudaMemcpy(&sb, d_sb + i, sizeof(ScoreBoard*), cudaMemcpyDeviceToHost);
        if (sb == nullptr) continue;
        uint32_t in_use = 0u;
        cudaMemcpy(&in_use, reinterpret_cast<char*>(sb) + offsetof(ScoreBoard, in_use),
                   sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (in_use != 0u) return false;
    }
    return true;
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

#ifdef TAPID_TEST_CORE_PROFILE
void HostScheduler::ReadAgentCoreProfile(int logical_id, CoreProfile& out) const
{
    agents_[logical_id]->ReadCoreProfile(out);
}

void HostScheduler::ResetAgentCoreProfile(int logical_id, CoreProfileMode mode)
{
    agents_[logical_id]->ResetCoreProfile(mode);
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
    // The controlled urgency probe is served exclusively by logical provider 1. Clear the log
    // where it is written, not on requester logical_id (normally 0).
    agents_[1]->ResetGranterClaimLog();
    agents_[logical_id]->TriggerGranterTest();
}

void HostScheduler::TriggerCrqReclaimProbe(int logical_id)
{
    agents_[logical_id]->TriggerCrqReclaimProbe();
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

        // Issue #187 F2: quiescing admission is not enough — a batch admitted
        // under the OLD plan may still be computing (work slabs B_INUSE,
        // scoreboard in_use). Installing the new plan mid-batch lets later
        // stages read the live plan and mix old/new semantics (e.g. the
        // single-card residual add is dropped after a single→TP swap). Wait for
        // every scoreboard to go idle and every local work slab to be returned.
        if (devices_drained) {
            for (int i = 0; i < (int)active_device_count_; i++) {
                if (ReadAgentWorkPoolFree(i) != work_slabs_ ||
                    !AgentScoreboardsIdle(i)) {
                    devices_drained = false;
                    break;
                }
            }
        }

        if (feeder_drained && devices_drained) {
            return true;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(HOST_MONITOR_SLEEP_MS));
    }
    return false;
}
