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
#include <memory>
#include <stdexcept>

#include "core/shared/auxiliary.cuh"
#include "core/device_side/daemon/coordinate_daemons.cuh"
#include "core/host_side/device_agent.cuh"
#include "core/host_side/graph_builder.cuh"
#include "tapid/coordination.cuh"
#include "tapid/weights.cuh"
#include "tapid/weights_host.cuh"

// One __constant__ symbol per device; each device's copy is populated independently
// by HostScheduler via cudaMemcpyToSymbol after all agents are initialized.
__constant__ DeviceConfig d_config;

// Block index offset: daemons occupy blocks [0, N_DAEMON_BLOCKS), workers [N_DAEMON_BLOCKS, ...).
// Matches the omni_entry if-chain: roles 0-7 = daemons, role 8+ = workers.
// Local to this file — not a global config parameter.
// Issue #122 RFC §4: added role 7 = JobPromoter (split promotion out of SBW).
static constexpr size_t N_DAEMON_BLOCKS = 6;

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

namespace {
void ExpertShareDmaHandler(const HostSignalCell& cell, cudaStream_t stream)
{
    CUDA_CHECK(cudaMemcpyPeerAsync(
        cell.dst, cell.dst_gpu,
        cell.src, cell.src_gpu,
        cell.size, stream));
}

#ifdef TAPID_TEST_COORD
void TestEchoSignalHandler(const HostSignalCell&, cudaStream_t) {}
#endif
}  // namespace

REGISTER_HOST_SIGNAL(ExpertShareDma, SignalId::ExpertShareDma,
                     ExpertShareDmaHandler, HostSignalCompletion::StreamOrdered);
#ifdef TAPID_TEST_COORD
REGISTER_HOST_SIGNAL(TestEchoSignal, SignalId::TestEcho,
                     TestEchoSignalHandler, HostSignalCompletion::Immediate);
#endif

DeviceAgent::DeviceAgent(int physical_gpu, int logical_id, uint32_t active_device_count,
                         uint32_t work_slabs, uint32_t recv_ring_depth)
    : gpu_(physical_gpu), logical_id_(logical_id),
      active_device_count_(active_device_count),
      work_slabs_(work_slabs),
      recv_ring_depth_(recv_ring_depth),
      active_recv_slabs_(active_device_count * recv_ring_depth),
      active_work_pool_total_(work_slabs + active_device_count * recv_ring_depth)
{
    CUDA_CHECK(cudaSetDevice(gpu_));
}

DeviceAgent::~DeviceAgent()
{
    printf("[Host] entered destructor\n");
    Stop();
    StopAllThreads();
    CUDA_CHECK(cudaSetDevice(gpu_));
    CUDA_CHECK(cudaDeviceSynchronize());

    int current_device;
    cudaError_t err = cudaGetDevice(&current_device);
    printf("[Host] current device: %d (error: %s)\n", current_device, cudaGetErrorString(err));
    
    printf("[Host] expected device: %d\n", gpu_);
    
    if (current_device != gpu_) {
        printf("[Host] switching to device %d\n", gpu_);
        cudaSetDevice(gpu_);
    }

    CUDA_CHECK(cudaFree(d_ds_));
    CUDA_CHECK(cudaFree(d_wsb_));

    // Free the weight pool ONLY if we own it. A pool bound in from vLLM or a
    // user PyTorch script belongs to that client and outlives this agent.
    if (owns_matrices_ && d_matrices_ != nullptr) {
        cudaFree(d_matrices_);
        printf("[Host] owned expert pool freed\n");
    }
    d_matrices_ = nullptr;
    // Pools displaced by an earlier rebind; safe to release now that the kernels
    // are stopped and no job can still reference them.
    for (float* p : retired_pools_) cudaFree(p);
    retired_pools_.clear();
    // Borrowed DenseWeight memory remains client-owned. Arenas created by the
    // explicit host-copy convenience are released with the same stream-ordered
    // allocator that created them, after all kernels have stopped.
    if (owns_dense_weight_arena_ && d_dense_weight_arena_) {
        CUDA_CHECK(cudaFreeAsync(d_dense_weight_arena_, dense_weight_upload_stream_));
    }
    for (void* arena : retired_dense_weight_arenas_) {
        CUDA_CHECK(cudaFreeAsync(arena, dense_weight_upload_stream_));
    }
    if ((owns_dense_weight_arena_ && d_dense_weight_arena_) ||
        !retired_dense_weight_arenas_.empty()) {
        CUDA_CHECK(cudaStreamSynchronize(dense_weight_upload_stream_));
    }
    d_dense_weight_arena_ = nullptr;
    retired_dense_weight_arenas_.clear();
    if (d_dense_weights_)     cudaFree(d_dense_weights_);
    if (d_weight_pool_)       cudaFree(d_weight_pool_);
    for (int i = 0; i < N_TOKEN_BUFFER; i++) {
        CUDA_CHECK(cudaFree(d_sb_container_[i]));
    }
    // d_inBuf_/d_outBuf_ are arena slices (not independent allocations) — free the arenas once.
    cudaFree(d_term_in_arena_);
    cudaFree(d_term_out_arena_);
    cudaFree(d_work_arena_);
    for (int i = 0; i < (int)MAX_WORK_POOL_TOTAL; i++) {
        cudaFree(d_work_container_[i]);
    }
    cudaFree(d_work_);
    if (d_recv_released_) cudaFree(d_recv_released_);
    if (d_term_out_tokenid_) cudaFree(d_term_out_tokenid_);
    cudaFree(d_term_in_dest_route_);
    cudaFree(d_term_in_tokenid_);
    cudaFree(d_term_in_contrib_);
    cudaFree(d_work_dest_route_);
    cudaFree(d_work_tokenid_);
    cudaFree(d_work_contrib_);
    cudaFree(d_work_valid_);
    if (d_work_pool_free_) cudaFree(d_work_pool_free_);
#ifdef TAPID_TEST_PIPELINE_TRACE
    if (d_trace_) cudaFree(d_trace_);              // Gate-B trace ring (test build)
#endif
#ifdef TAPID_TEST_CORE_PROFILE
    if (d_core_profile_) cudaFree(d_core_profile_);
    if (core_profile_stream_) {
        CUDA_CHECK(cudaStreamDestroy(core_profile_stream_));
        core_profile_stream_ = nullptr;
    }
    if (h_core_profile_staging_) {
        CUDA_CHECK(cudaFreeHost(h_core_profile_staging_));
        h_core_profile_staging_ = nullptr;
    }
#endif
    if (d_program_) cudaFree(d_program_);          // Step 2 HBM program
    if (h_program_) cudaFreeHost(h_program_);      // Step 2 host readback mirror
    if (d_graph_) cudaFree(d_graph_);              // graph template header
    if (d_node_rt_) cudaFree(d_node_rt_);
    if (d_dynamic_graphs_) cudaFree(d_dynamic_graphs_);
    if (d_health_) cudaFree(d_health_);
    if (d_health_tracker_) cudaFree(d_health_tracker_);
    for (int slot = 0; slot < 2; slot++) {
        if (d_graph_group_nodes_[slot]) cudaFree(d_graph_group_nodes_[slot]);
        if (d_graph_groups_[slot]) cudaFree(d_graph_groups_[slot]);
    }
    printf("[Host] data substrate arenas/pools freed\n");
    cudaFree(d_tib_);
    cudaFree(d_tob_);
    cudaFree(d_sb_);

    CUDA_CHECK(cudaFree(d_hrq_));
    CUDA_CHECK(cudaFree(d_hgl_));
    CUDA_CHECK(cudaFree(d_ready_));
    CUDA_CHECK(cudaFree(d_swapBuf_));
    CUDA_CHECK(cudaFree(d_sem_));
    CUDA_CHECK(cudaFreeHost(h_hmq_));
    CUDA_CHECK(cudaFreeHost(h_drain_sig_));
    CUDA_CHECK(cudaFreeHost(h_pipeline_));
    CUDA_CHECK(cudaFreeHost(h_hcq_));
    CUDA_CHECK(cudaFreeHost(h_batch_ctx_));
    if (d_rt_cfg_) CUDA_CHECK(cudaFree(d_rt_cfg_));
    if (h_dense_weights_staging_) CUDA_CHECK(cudaFreeHost(h_dense_weights_staging_));
    if (h_weight_pool_staging_) CUDA_CHECK(cudaFreeHost(h_weight_pool_staging_));

    // CODEX-P1-001 / P1-002: release the dedicated upload stream + event after the
    // device sync so any in-flight async copies have completed.
    if (dense_weight_upload_done_) {
        CUDA_CHECK(cudaEventDestroy(dense_weight_upload_done_));
        dense_weight_upload_done_ = nullptr;
    }
    if (dense_weight_upload_stream_) {
        CUDA_CHECK(cudaStreamDestroy(dense_weight_upload_stream_));
        dense_weight_upload_stream_ = nullptr;
    }
    // Issue #161: after both Stop() calls and the device sync above.
    if (d_stop_word_) {
        CUDA_CHECK(cudaFree(d_stop_word_));
        d_stop_word_ = nullptr;
    }
    if (stop_stream_) {
        CUDA_CHECK(cudaStreamDestroy(stop_stream_));
        stop_stream_ = nullptr;
    }
    if (h_stop_one_) {
        CUDA_CHECK(cudaFreeHost(h_stop_one_));
        h_stop_one_ = nullptr;
    }
    // Issue #162: mirror teardown. Sync the DMA stream first so no in-flight
    // BumpTerminalMirror copy is still touching the HBM words freed below.
    if (terminal_mirror_stream_) {
        CUDA_CHECK(cudaStreamSynchronize(terminal_mirror_stream_));
        CUDA_CHECK(cudaStreamDestroy(terminal_mirror_stream_));
        terminal_mirror_stream_ = nullptr;
    }
    if (h_term_hint_stage_) {
        CUDA_CHECK(cudaFreeHost(h_term_hint_stage_));
        h_term_hint_stage_ = nullptr;
    }
    if (d_term_in_hint_) {
        CUDA_CHECK(cudaFree(d_term_in_hint_));
        d_term_in_hint_ = nullptr;
    }
    if (d_term_out_hint_) {
        CUDA_CHECK(cudaFree(d_term_out_hint_));
        d_term_out_hint_ = nullptr;
    }
}

bool DeviceAgent::Initialize()
{
    std::cout << "Initializing communicator..." << std::endl;
    if (!DeviceMemAlloc())
    {
        std::cerr << "Failed to allocate device memory" << std::endl;
        return false;
    }

    // CODEX-P1-001 / P1-002: dedicated non-blocking upload stream + completion event
    // for DenseWeight installs. Created under Initialize (before LaunchAll) so the
    // later post-launch install path never falls back to a device-wide cudaMalloc or
    // cudaDeviceSynchronize against the resident daemon kernels.
    CUDA_CHECK(cudaSetDevice(gpu_));
    CUDA_CHECK(cudaStreamCreateWithFlags(&dense_weight_upload_stream_,
                                         cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&dense_weight_upload_done_,
                                         cudaEventDisableTiming));
    CUDA_CHECK(cudaHostAlloc(&h_dense_weights_staging_, sizeof(DenseWeightTable),
                             cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&h_weight_pool_staging_, sizeof(WeightPool),
                             cudaHostAllocPortable));
    // Issue #161: Stop() writes the HBM stop word after omni_entry is resident, so
    // the copy needs its own non-blocking stream (the default stream would wait
    // behind the persistent kernel) and pinned staging (the copy is async).
    CUDA_CHECK(cudaStreamCreateWithFlags(&stop_stream_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaHostAlloc(&h_stop_one_, sizeof(uint32_t), cudaHostAllocPortable));
    *h_stop_one_ = 1u;
    // Issue #162: the host side of the terminal-status mirrors. A dedicated
    // non-blocking stream again (a mirror DMA must not queue behind the
    // resident omni_entry); staging is [2][N_TERMINAL] so MoveIn (row 0) and
    // MoveOut (row 1) are disjoint writer rows.
    CUDA_CHECK(cudaStreamCreateWithFlags(&terminal_mirror_stream_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaHostAlloc(&h_term_hint_stage_,
                             2u * (uint32_t)N_TERMINAL * sizeof(uint32_t),
                             cudaHostAllocPortable));
#ifdef TAPID_TEST_CORE_PROFILE
    // The legacy default stream cannot be used after omni_entry launches: a
    // synchronous profile memcpy would wait behind the never-ending persistent
    // kernel. Keep profile reset/readback on an explicitly non-blocking stream.
    CUDA_CHECK(cudaStreamCreateWithFlags(&core_profile_stream_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaHostAlloc(&h_core_profile_staging_, sizeof(CoreProfile),
                             cudaHostAllocPortable));
#endif

    std::cout << "Initialization complete" << std::endl;
    return true;
}

void DeviceAgent::PrepareKernels()
{
    CUDA_CHECK(cudaSetDevice(gpu_));
    // Block layout: 0=JobIssuer,
    //               1=CoordRequester, 2=CoordRequestTracker,
    //               3=CoordProvider,  4=CoordGrantTracker,
    //               5=HostCommandDecoder,          (= N_DAEMON_BLOCKS - 1 = 5)
    //               6..6+N_WORKERS_PER_DEVICE-1 = Workers
    // S5c removed the JobPromoter (workers take work off the graph's ready
    // frontier) and S6 the ScoreBoardWatcher (the completing worker CTA owns
    // the ordered cleanup). What is left is one issuer, the four coordination
    // daemons, and the host command decoder.
    // All state is accessed via __constant__ d_config; kernel is zero-arg.
    // kWorkerSmemBytes is the WorkerOP-wide smem maximum: the largest dynamic
    // demand of any registered body, owned (and sized) by the models tree,
    // which locks itself to this constant with static_asserts. Explicitly opt
    // in to that exact dynamic amount; do not reserve the device-wide ceiling
    // (a larger carveout taxes every body's L1).
    // cudaFuncAttributeMaxDynamicSharedMemorySize is a PER-DEVICE attribute, so it
    // must be set with the target device current for EVERY device — a process-wide
    // "once" guard breaks multi-GPU (device 1's omni_entry launch then fails with
    // cudaErrorInvalidValue, leaving block 6/HostCommandDecoder unstarted and every
    // host command un-acked).
    CUDA_CHECK(cudaFuncSetAttribute(
        (const void*)omni_entry,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)tapid::capacity::kWorkerSmemBytes));
    // CUDA lazy module/data loading may synchronize a context. Do this on ALL
    // devices before any peer persistent kernel is resident, so preparation of
    // the next device cannot wait for a kernel that intentionally never ends.
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, omni_entry));
    // Per-device residency guard: the persistent omni kernel consumes one CTA
    // per SM at its current register footprint, and the grid must leave SMs
    // idle or the extra CTAs never start and the kernel deadlocks (see
    // N_OMNI_LAUNCH_SM_HEADROOM in config.cuh). Like the cudaFuncSetAttribute
    // above, the occupancy query is answered against the CURRENT device, so it
    // must run per device, not once per process.
    int omni_blocks_per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &omni_blocks_per_sm, omni_entry, N_THREADS_PER_WORKER,
        (size_t)tapid::capacity::kWorkerSmemBytes));
    int omni_sm_count = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(
        &omni_sm_count, cudaDevAttrMultiProcessorCount, gpu_));
    const size_t resident_capacity =
        (size_t)omni_blocks_per_sm * (size_t)omni_sm_count;
    const size_t requested_grid = N_WORKERS_PER_DEVICE + N_DAEMON_BLOCKS;
    if (resident_capacity < requested_grid + N_OMNI_LAUNCH_SM_HEADROOM) {
        fprintf(stderr,
                "FATAL: omni_entry launch grid does not fit device %d: "
                "requested %zu CTAs, occupancy-derived resident capacity is "
                "%zu CTAs (%d blocks/SM x %d SMs), but %zu SMs of headroom are "
                "required. Lower tapid::capacity::kWorkersPerDevice (or reduce "
                "the omni_entry register/smem footprint) so the grid fits.\n",
                gpu_, requested_grid, resident_capacity, omni_blocks_per_sm,
                omni_sm_count, (size_t)N_OMNI_LAUNCH_SM_HEADROOM);
        exit(1);
    }
}

void DeviceAgent::LaunchKernels(cudaStream_t ws, cudaStream_t ds)
{
    (void)ws;
    CUDA_CHECK(cudaSetDevice(gpu_));
    size_t free_bytes = 0, total_bytes = 0, stack_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    CUDA_CHECK(cudaDeviceGetLimit(&stack_bytes, cudaLimitStackSize));
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, omni_entry));
    dim3 worker_block(N_THREADS_PER_WORKER, 1, 1);
    omni_entry<<<N_WORKERS_PER_DEVICE + N_DAEMON_BLOCKS, worker_block,
                 tapid::capacity::kWorkerSmemBytes, ds>>>();
    const cudaError_t launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess) {
        // Throw through the shim so Session.close stops peers already launched.
        // exit() can hang in CUDA teardown while a peer kernel remains resident.
        fprintf(stderr, "[Scheduler] omni launch failed on physical gpu %d: %s; "
                        "free=%zu total=%zu stack_limit=%zu local_per_thread=%zu\n",
                gpu_, cudaGetErrorString(launch_error), free_bytes, total_bytes,
                stack_bytes, attributes.localSizeBytes);
        throw std::runtime_error(std::string("omni_entry launch on gpu ") +
                                 std::to_string(gpu_) + ": " + cudaGetErrorString(launch_error));
    }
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

void DeviceAgent::CheckTokenQueueStatus()
{
    std::lock_guard<std::mutex> lock(token_queue_mutex_);
    printf("[TokenQueue] gpu %d: size=%zu / %u\n", gpu_,
        token_queue_.size(), (uint32_t)N_TOKEN_BUFFER);
}

// Live-process hang snapshot. Host-only and read-only: terminal descriptors are read
// in place (host-mapped), everything in HBM is pulled with a synchronous D2H copy on
// the default stream, which the persistent kernel does not occupy (it runs on the
// scheduler's non-blocking stream). The copies are not one consistent cut; a value
// that moves between two reads is progress, not a hang, so dump twice and diff.
void DeviceAgent::DebugDump()
{
    cudaSetDevice(gpu_);
    const auto status = [](uint32_t s) {
        return s <= (uint32_t)B_ERROR ? BufferStatusToString((BufferStatus)s) : "?";
    };
    uint32_t stop_word = 0xFFFFFFFFu;
    if (d_stop_word_) cudaMemcpy(&stop_word, d_stop_word_, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    printf("[dump gpu%d] stop host=%u hbm=%u token_queue=%zu\n", gpu_,
           h_stopFlag_ ? h_stopFlag_->load(cuda::memory_order_relaxed) : 0xFFFFFFFFu,
           stop_word, [&] { std::lock_guard<std::mutex> l(token_queue_mutex_); return token_queue_.size(); }());

    for (int i = 0; i < (int)N_TERMINAL; i++) {
        const DataBlock* in = h_tib_[i];
        const DataBlock* out = h_tob_[i];
        const uint32_t si = (uint32_t)in->status.load(cuda::memory_order_relaxed);
        const uint32_t so = (uint32_t)out->status.load(cuda::memory_order_relaxed);
        if (si == (uint32_t)B_CLEANED && so == (uint32_t)B_CLEANED) continue;
        printf("[dump gpu%d] term[%d] in=%s pc=%u req=%llu rows=%u sb=%p | out=%s pc=%u req=%llu rows=%u sb=%p\n",
               gpu_, i, status(si), in->pc, (unsigned long long)in->request_id, in->token_row_n,
               (void*)in->bound_sb, status(so), out->pc, (unsigned long long)out->request_id,
               out->token_row_n, (void*)out->bound_sb);
    }

    DaemonStatus ds{};
    if (d_ds_) cudaMemcpy(&ds, d_ds_, sizeof(ds), cudaMemcpyDeviceToHost);
    uint32_t free_slabs = 0xFFFFFFFFu;
    if (d_work_pool_free_) cudaMemcpy(&free_slabs, d_work_pool_free_, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    tapid::graph::DeviceHealth health{};
    ReadDeviceHealth(health);
    printf("[dump gpu%d] issuer status=%u rc=%u | work_pool_free=%u | health hb=%llu stalled_sb=0x%x list=%u worst=%ums complete_sb=0x%x leaked=0x%x contra=%u\n",
           gpu_, (uint32_t)ds.status.load(cuda::memory_order_relaxed),
           (uint32_t)ds.return_code.load(cuda::memory_order_relaxed), free_slabs,
           (unsigned long long)health.heartbeat, health.stalled_sb_mask, health.stalled_list_id,
           health.worst_stall_ms, health.complete_sb_mask, health.leaked_slab_mask,
           health.contradictions);

    if (d_wsb_) {
        auto wsb = std::make_unique<char[]>(sizeof(WorkerStatusBoard));
        cudaMemcpy(wsb.get(), d_wsb_, sizeof(WorkerStatusBoard), cudaMemcpyDeviceToHost);
        const auto* board = reinterpret_cast<const WorkerStatusBoard*>(wsb.get());
        uint32_t hist[(int)W_ERROR + 2] = {};
        for (uint32_t w = 0; w < (uint32_t)N_WORKERS_PER_DEVICE; w++) {
            const uint32_t st = (uint32_t)(*board).ws[w].status.load(cuda::memory_order_relaxed);
            hist[st <= (uint32_t)W_ERROR ? st : (uint32_t)W_ERROR + 1]++;
        }
        printf("[dump gpu%d] workers not_init=%u init=%u fetching=%u fetched=%u done=%u returned=%u error=%u other=%u\n",
               gpu_, hist[0], hist[1], hist[2], hist[3], hist[4], hist[5], hist[6], hist[7]);
    }

    for (uint32_t i = 0; i < active_work_pool_total_; i++) {
        if (!d_work_container_[i]) continue;
        DataBlock b{};
        cudaMemcpy(&b, d_work_container_[i], sizeof(DataBlock), cudaMemcpyDeviceToHost);
        const uint32_t s = (uint32_t)b.status.load(cuda::memory_order_relaxed);
        if (s == (uint32_t)B_CLEANED) continue;
        printf("[dump gpu%d] work[%u] %s pc=%u req=%llu rows=%u sb=%p recv_src=%d\n", gpu_, i,
               status(s), b.pc, (unsigned long long)b.request_id, b.token_row_n,
               (void*)b.bound_sb, (int)b.recv_src_device);
    }

    auto sb_bytes = std::make_unique<char[]>(sizeof(ScoreBoard));
    for (int i = 0; i < (int)N_TOKEN_BUFFER; i++) {
        if (!d_sb_container_[i]) continue;
        cudaMemcpy(sb_bytes.get(), d_sb_container_[i], sizeof(ScoreBoard), cudaMemcpyDeviceToHost);
        const auto* sb = reinterpret_cast<const ScoreBoard*>(sb_bytes.get());
        const uint32_t in_use = sb->in_use.load(cuda::memory_order_relaxed);
        if (in_use == 0u) continue;
        uint32_t active = 0u;
        for (uint32_t w = 0; w < (uint32_t)N_WORKERS_PER_DEVICE; w++) active += sb->active_workers[w] != 0u;
        printf("[dump gpu%d] sb[%d]=%p in_use=%u epoch=%d jobs exp=%u pub=%u fin=%u | active_workers=%u in=%p out=%p dyn=%p\n",
               gpu_, i, (void*)d_sb_container_[i], in_use, sb->epoch_id,
               sb->n_jobs_expected.load(cuda::memory_order_relaxed),
               sb->n_jobs_published.load(cuda::memory_order_relaxed),
               sb->n_jobs_finished.load(cuda::memory_order_relaxed), active,
               (void*)sb->input, (void*)sb->output, (void*)sb->dynamic_graph);
        if (sb->dynamic_graph != nullptr) {
            tapid::graph::DynamicGraphInstance dyn_host{};
            cudaMemcpy(&dyn_host, sb->dynamic_graph, sizeof(tapid::graph::DynamicGraphInstance),
                       cudaMemcpyDeviceToHost);
            printf("[dump gpu%d]   dynamic pc=%u groups=%u lists=%u rows=%u exp=%u fin=%u\n",
                   gpu_, dyn_host.pc, dyn_host.n_groups, dyn_host.n_lists, dyn_host.rows,
                   dyn_host.jobs_expected_total.load(cuda::memory_order_relaxed),
                   dyn_host.jobs_finished_total.load(cuda::memory_order_relaxed));
            uint32_t printed = 0u;
            for (uint32_t l = 0u; l < dyn_host.n_lists && l < tapid::graph::kDynamicMaxLists; ++l) {
                const tapid::graph::DynamicListState& list = dyn_host.lists[l];
                const uint32_t fin = list.jobs_finished.load(cuda::memory_order_relaxed);
                if (fin >= list.jobs_expected) continue;
                if (printed++ < 24u) {
                    printf("[dump gpu%d]   list[%u] group=%u deps=%u next_job=%u fin=%u/%u\n",
                           gpu_, l, list.group_id, list.deps.load(cuda::memory_order_relaxed),
                           list.next_job.load(cuda::memory_order_relaxed), fin, list.jobs_expected);
                }
            }
            printf("[dump gpu%d]   unfinished lists=%u\n", gpu_, printed);
        }
    }
    fflush(stdout);
}

#ifdef TAPID_TEST_COORD
void DeviceAgent::InjectTestCoord(CoordType type, uint32_t cookie)
{
    cudaSetDevice(gpu_);
    // Publish type + cookie BEFORE the inject flag so the requester never reads a stale
    // type when it observes test_coord_inject == 1.
    uint32_t type_val = (uint32_t)type;
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_coord_inject_type, &type_val,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_coord_cookie, &cookie,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
    uint32_t one = 1u;
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_coord_inject, &one,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
}

void DeviceAgent::ReadCRQ(CoordRequestQueue& out) const
{
    cudaSetDevice(gpu_);
    CUDA_CHECK(cudaMemcpy(&out, d_hrq_, sizeof(CoordRequestQueue), cudaMemcpyDeviceToHost));
}

void DeviceAgent::ReadCGL(CoordGrantList& out) const
{
    cudaSetDevice(gpu_);
    CUDA_CHECK(cudaMemcpy(&out, d_hgl_, sizeof(CoordGrantList), cudaMemcpyDeviceToHost));
}

void DeviceAgent::SeedLayerTest(const uint32_t pending[COORD_URGENCY_LEVELS])
{
    cudaSetDevice(gpu_);
    // Reset the post-order record first, then seed pending last, so the Trigger daemon never
    // observes seeded work before the record is clear.
    uint32_t zero = 0u;
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_layer_post_n, &zero,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
    uint32_t zeros[16] = {};
    CUDA_CHECK(cudaMemcpy(d_rt_cfg_->test_layer_post_order, zeros,
                          sizeof(zeros), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rt_cfg_->test_layer_pending, pending,
                          COORD_URGENCY_LEVELS * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

void DeviceAgent::SetXportDirect(uint32_t val)
{
    cudaSetDevice(gpu_);
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_xport_direct, &val,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
}

void DeviceAgent::ResetGranterClaimLog()
{
    cudaSetDevice(gpu_);
    uint32_t zero = 0u;
    uint32_t zeros[COORD_URGENCY_LEVELS] = {};
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_granter_claim_ready, &zero,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rt_cfg_->test_granter_claim_order, zeros,
                          sizeof(zeros), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_granter_claim_n, &zero,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
}

void DeviceAgent::TriggerGranterTest()
{
    cudaSetDevice(gpu_);
    uint32_t one = 1u;
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_granter_go, &one,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
}

void DeviceAgent::TriggerCrqReclaimProbe()
{
    cudaSetDevice(gpu_);
    uint32_t zero = 0u;
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_crq_reclaim_result_ready, &zero,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
    uint32_t one = 1u;
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_crq_reclaim_go, &one,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
}

void DeviceAgent::RunSegmentProbe(uint32_t max_steps, uint32_t target,
                                 uint32_t input_ready, bool reset_progress)
{
    cudaSetDevice(gpu_);
    uint32_t zero = 0u;
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_seg_result_ready, &zero,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
    if (reset_progress) {
        // Fresh scenario: clear the persisted record state and the self-rearm counter.
        CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_seg_progress, &zero,
                              sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_seg_rearm, &zero,
                              sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_seg_max_steps, &max_steps,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_seg_target, &target,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_seg_input_ready, &input_ready,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
    uint32_t one = 1u;
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_seg_go, &one,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
}

void DeviceAgent::TriggerHostSignalProbe(uint32_t signal_id)
{
    cudaSetDevice(gpu_);
    uint32_t zero = 0u;
    // Clear the result gate BEFORE arming, so the host never reads a stale result_ready.
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_hs_result_ready, &zero,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_hs_signal_id, &signal_id,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
    uint32_t one = 1u;
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_hs_go, &one,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
}

void DeviceAgent::TriggerHostSignalOrderProbe()
{
    cudaSetDevice(gpu_);
    uint32_t zero = 0u;
    // Clear the result gate BEFORE arming, so the host never reads a stale result_ready.
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_hso_result_ready, &zero,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
    uint32_t one = 1u;
    CUDA_CHECK(cudaMemcpy(&d_rt_cfg_->test_hso_go, &one,
                          sizeof(uint32_t), cudaMemcpyHostToDevice));
}
#endif

void DeviceAgent::CheckCoordRequestStatus()
{
    cudaSetDevice(gpu_);

    // Copy own HRQ from device
    CoordRequestQueue h_hrq{};
    CUDA_CHECK(cudaMemcpy(&h_hrq, d_hrq_, sizeof(CoordRequestQueue), cudaMemcpyDeviceToHost));
    uint32_t hrq_head  = h_hrq.head.load(cuda::memory_order_relaxed);
    uint32_t hrq_tail  = h_hrq.tail.load(cuda::memory_order_relaxed);
    uint32_t hrq_count = h_hrq.count.load(cuda::memory_order_relaxed);
    printf("[HRQ gpu%d] head=%u tail=%u count=%u\n", gpu_, hrq_head, hrq_tail, hrq_count);
    for (uint32_t s = hrq_head; s != hrq_tail; s++) {
        uint32_t slot = s % CR_QUEUE_CAPACITY;
        auto& req = h_hrq.slots[slot];
        printf("  slot[%u] expert=%u status=%d prov_dev=%u grant_slot=%u\n",
            slot, req.expert_id,
            (int)req.status.load(cuda::memory_order_relaxed),
            req.provider_device_id, req.grant_slot_idx);
    }

    // Copy own HGL from device
    CoordGrantList h_hgl{};
    CUDA_CHECK(cudaMemcpy(&h_hgl, d_hgl_, sizeof(CoordGrantList), cudaMemcpyDeviceToHost));
    uint32_t hgl_count = h_hgl.count.load(cuda::memory_order_relaxed);
    printf("[HGL gpu%d] count=%u\n", gpu_, hgl_count);
    for (int i = 0; i < (int)GRANT_LIST_CAPACITY; i++) {
        auto& g = h_hgl.slots[i];
        auto gs = g.status.load(cuda::memory_order_relaxed);
        if (gs == CG_EMPTY) continue;
        printf("  grant[%d] expert=%u status=%d req_dev=%u hr_slot=%u swap_slot=%u\n",
            i, g.expert_id, (int)gs,
            g.requester_device_id, g.cr_slot_idx, g.swap_slot_idx);
    }

    // S6: the ScoreBoardWatcher and its status word are gone. The equivalent
    // question — is this device making progress — is answered by the 64-byte
    // DeviceHealth record (ReadDeviceHealth), which is the whole point of the
    // device-local watchdog.
}

void DeviceAgent::PrintFinalStatus(cudaStream_t stream)
{
    // Drain the kernel stream so all device writes are visible before copying
    cudaStreamSynchronize(stream);

    printf("\n[DeviceAgent gpu=%d] === Final Status ===\n", gpu_);

    // --- Buffer statuses (pinned, read directly) ---
    CheckInputBufferStatus();
    CheckOutputBufferStatus();


    // --- JobIssuer (DaemonStatus) ---
    DaemonStatus h_ds;
    CUDA_CHECK(cudaMemcpy(&h_ds, d_ds_, sizeof(DaemonStatus), cudaMemcpyDeviceToHost));
    printf("[JobIssuer] status=%s return_code=%s heartbeat=%lu\n",
        DaemonStatusFlagsToString(h_ds.status.load(cuda::memory_order_relaxed)),
        DaemonReturnCodeToString(h_ds.return_code.load(cuda::memory_order_relaxed)),
        h_ds.heartbeat.load(cuda::memory_order_relaxed));

    // S6: no ScoreBoardWatcher to report. DeviceHealth carries the completion
    // and stall picture now; see ReadDeviceHealth.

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

    // Issue #161: HBM stop word, zeroed before any kernel can load it.
    CUDA_CHECK(cudaMalloc(&d_stop_word_,
                          sizeof(cuda::atomic<uint32_t, cuda::thread_scope_device>)));
    {
        const uint32_t running = 0u;
        CUDA_CHECK(cudaMemcpy(d_stop_word_, &running, sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
    }
    printf("[DeviceMemAlloc] HBM stop word set\n");

    // ===== Phase 5a Step 1: data substrate (terminal regime, DRAM meta) =====
    // One contiguous HBM matrix arena per pool (D1.13); each DataBlock is a logical slice.
    CUDA_CHECK(cudaMalloc(&d_term_in_arena_,  N_TERMINAL * BUFFER_SIZE));
    CUDA_CHECK(cudaMalloc(&d_term_out_arena_, N_TERMINAL * BUFFER_SIZE));

    // term_in pool — DataBlock meta in pinned-mapped DRAM (host participates in handshake).
    for (int i = 0; i < (int)N_TERMINAL; i++) {
        CUDA_CHECK(cudaHostAlloc((void**)&h_tib_[i], sizeof(DataBlock), cudaHostAllocMapped));
        memset(h_tib_[i], 0, sizeof(DataBlock));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_tib_container_[i], (void*)h_tib_[i], 0));

        uint64_t off = (uint64_t)i * BUFFER_SIZE;
        d_inBuf_[i] = (float*)((char*)d_term_in_arena_ + off);   // cached slice ptr (debug)
        h_tib_[i]->pool_id            = POOL_TERMINAL;
        h_tib_[i]->dblock_id          = (uint32_t)i;
        h_tib_[i]->matrix_offset_bytes = off;
        h_tib_[i]->matrix             = d_inBuf_[i];
        h_tib_[i]->token_col_cap      = (uint32_t)TOKEN_COL_CAP;
        h_tib_[i]->slot_epoch         = 0;
        h_tib_[i]->epoch_id           = -1;
        h_tib_[i]->expert_id          = (uint32_t)N_LOCAL_EXPERT_PER_DEVICE + 1;
        h_tib_[i]->token_col_n        = 0;
        h_tib_[i]->token_row_n        = 0;
        h_tib_[i]->recv_src_device    = 0xFFFFFFFFu;   // memset(0) above; not a recv-ring slot
        h_tib_[i]->status.store(B_CLEANED, cuda::memory_order_release);
    }
    CUDA_CHECK(cudaMalloc(&d_tib_, N_TERMINAL * sizeof(DataBlock*)));
    CUDA_CHECK(cudaMemcpy(d_tib_, d_tib_container_, N_TERMINAL * sizeof(DataBlock*), cudaMemcpyHostToDevice));
    printf("[DeviceMemAlloc] term_in pool set (%d blocks)\n", (int)N_TERMINAL);

    // term_out pool — DataBlock meta in pinned-mapped DRAM.
    for (int i = 0; i < (int)N_TERMINAL; i++) {
        CUDA_CHECK(cudaHostAlloc((void**)&h_tob_[i], sizeof(DataBlock), cudaHostAllocMapped));
        memset(h_tob_[i], 0, sizeof(DataBlock));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_tob_container_[i], (void*)h_tob_[i], 0));

        uint64_t off = (uint64_t)i * BUFFER_SIZE;
        d_outBuf_[i] = (float*)((char*)d_term_out_arena_ + off);  // cached slice ptr (debug)
        h_tob_[i]->pool_id            = POOL_TERMINAL;
        h_tob_[i]->dblock_id          = (uint32_t)i;
        h_tob_[i]->matrix_offset_bytes = off;
        h_tob_[i]->matrix             = d_outBuf_[i];
        h_tob_[i]->token_col_cap      = (uint32_t)TOKEN_COL_CAP;
        h_tob_[i]->slot_epoch         = 0;
        h_tob_[i]->epoch_id           = -1;
        h_tob_[i]->expert_id          = (uint32_t)N_LOCAL_EXPERT_PER_DEVICE + 1;
        h_tob_[i]->token_col_n        = 0;
        h_tob_[i]->token_row_n        = 0;
        h_tob_[i]->recv_src_device    = 0xFFFFFFFFu;   // memset(0) above; not a recv-ring slot
        h_tob_[i]->status.store(B_CLEANED, cuda::memory_order_release);
    }
    CUDA_CHECK(cudaMalloc(&d_tob_, N_TERMINAL * sizeof(DataBlock*)));
    CUDA_CHECK(cudaMemcpy(d_tob_, d_tob_container_, N_TERMINAL * sizeof(DataBlock*), cudaMemcpyHostToDevice));
    printf("[DeviceMemAlloc] term_out pool set (%d blocks)\n", (int)N_TERMINAL);

    // Terminal sidecar arenas (dest-route + token-id + R2 contrib-count), row-parallel to matrix.
    // term_out stays minimal in Step 1: no sidecar arenas until Step 2 stamps a consuming output edge
    // that needs one — its descriptor sidecar ptrs remain null (deliberate, not an allocation miss).
    CUDA_CHECK(cudaMalloc(&d_term_in_dest_route_, N_TERMINAL * N_BATCH_ROW * sizeof(DestRoute)));
    CUDA_CHECK(cudaMemset(d_term_in_dest_route_, 0, N_TERMINAL * N_BATCH_ROW * sizeof(DestRoute)));
    CUDA_CHECK(cudaMalloc(&d_term_in_tokenid_,  N_TERMINAL * N_BATCH_ROW * sizeof(TokenId)));
    CUDA_CHECK(cudaMemset(d_term_in_tokenid_, 0, N_TERMINAL * N_BATCH_ROW * sizeof(TokenId)));
    CUDA_CHECK(cudaMalloc(&d_term_in_contrib_, N_TERMINAL * N_BATCH_ROW * sizeof(ContribCount)));   // R2 arena
    CUDA_CHECK(cudaMemset(d_term_in_contrib_, 0, N_TERMINAL * N_BATCH_ROW * sizeof(ContribCount)));
    // R5: point each term_in descriptor at its slice of the terminal sidecar arenas (was unwired in v1).
    for (int i = 0; i < (int)N_TERMINAL; i++) {
        h_tib_[i]->dest_route    = d_term_in_dest_route_ + (uint64_t)i * N_BATCH_ROW;
        h_tib_[i]->token_id      = d_term_in_tokenid_    + (uint64_t)i * N_BATCH_ROW;
        h_tib_[i]->contrib_count = d_term_in_contrib_    + (uint64_t)i * N_BATCH_ROW;   // R2 (inert until 5b)
        h_tib_[i]->n_rows_meta   = (uint32_t)N_BATCH_ROW;
    }
    // Step 4.5 (issue #29): term_out TokenId arena — the terminal readback witness. Other
    // term_out sidecars stay null (no consuming edge yet); TokenId must survive to the exit.
    CUDA_CHECK(cudaMalloc(&d_term_out_tokenid_, N_TERMINAL * N_BATCH_ROW * sizeof(TokenId)));
    CUDA_CHECK(cudaMemset(d_term_out_tokenid_, 0, N_TERMINAL * N_BATCH_ROW * sizeof(TokenId)));
    for (int i = 0; i < (int)N_TERMINAL; i++) {
        h_tob_[i]->token_id    = d_term_out_tokenid_ + (uint64_t)i * N_BATCH_ROW;
        h_tob_[i]->n_rows_meta = (uint32_t)N_BATCH_ROW;
    }
    printf("[DeviceMemAlloc] terminal sidecar arenas set\n");

    // Issue #162: HBM per-slot terminal-status mirrors. One device-scope word
    // per terminal slot, initialized to B_CLEANED to match both pools' start
    // state. Allocated with the pools but wired into the uploaded DeviceConfig
    // (term_in_hint / term_out_hint) by HostScheduler after this returns.
    CUDA_CHECK(cudaMalloc(&d_term_in_hint_,
                          N_TERMINAL * sizeof(cuda::atomic<uint32_t, cuda::thread_scope_device>)));
    CUDA_CHECK(cudaMalloc(&d_term_out_hint_,
                          N_TERMINAL * sizeof(cuda::atomic<uint32_t, cuda::thread_scope_device>)));
    {
        uint32_t init[N_TERMINAL];
        for (int i = 0; i < (int)N_TERMINAL; i++) init[i] = (uint32_t)B_CLEANED;
        CUDA_CHECK(cudaMemcpy(d_term_in_hint_,  init, sizeof(init), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_term_out_hint_, init, sizeof(init), cudaMemcpyHostToDevice));
    }
    printf("[DeviceMemAlloc] terminal status mirrors set (%d slots each)\n", (int)N_TERMINAL);

    // DenseWeight control structures are stable daemon-lifetime pointers.
    // The exact-size arena is installed later by TapidRuntime::load_model.
    {
        WeightPool empty_pool{};
        CUDA_CHECK(cudaMalloc(&d_weight_pool_, sizeof(WeightPool)));
        CUDA_CHECK(cudaMemcpy(d_weight_pool_, &empty_pool, sizeof(WeightPool),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_dense_weights_, sizeof(DenseWeightTable)));
        CUDA_CHECK(cudaMemset(d_dense_weights_, 0, sizeof(DenseWeightTable)));
    }
    printf("[DeviceMemAlloc] DenseWeight descriptors allocated (arena deferred)\n");

    // Create the expert map and publish it UNBOUND. The daemon does not own or
    // synthesize weight contents: the pool arrives from whoever really owns it
    // (vLLM, a user PyTorch script, an HF loader, SyntheticExpertPool in tests)
    // via BindExpertPool, which may be called before or after LaunchAll.
    //
    // ids[] must be poisoned rather than left zero — a zeroed map matches
    // expert_id 0 and ResolveExpertWeightById would return a head into a null
    // base.
    cudaMalloc(&d_expMapLocal_, sizeof(ExpertMapLocal));
    {
        ExpertMapLocal h_unbound{};
        h_unbound.matrices = nullptr;
        h_unbound.dtype    = DType::F32;
        for (int i = 0; i < (int)N_LOCAL_EXPERT_PER_DEVICE; i++) {
            h_unbound.ids[i]     = EXPERT_ID_UNBOUND;
            h_unbound.offsets[i] = 0u;
        }
        CUDA_CHECK(cudaMemcpy(d_expMapLocal_, &h_unbound, sizeof(ExpertMapLocal),
                              cudaMemcpyHostToDevice));
    }
    printf("[DeviceMemAlloc] expert map set (UNBOUND — awaiting BindExpertPool)\n");

    // C-EP1: MoE expert weight table. Allocated daemon-lifetime and left
    // poisoned (EXPERT_SLOT_UNBOUND) so an unbound table never aliases slot 0.
    cudaMalloc(&d_expert_weights_, sizeof(ExpertWeightTable));
    {
        ExpertWeightTable h_unbound{};
        for (uint32_t l = 0; l < (uint32_t)MAX_LAYERS; l++) {
            for (uint32_t e = 0; e <= (uint32_t)MAX_EXPERTS_PER_LAYER; e++) {
                h_unbound.local_slot[l][e] = EXPERT_SLOT_UNBOUND;
            }
        }
        CUDA_CHECK(cudaMemcpy(d_expert_weights_, &h_unbound, sizeof(ExpertWeightTable),
                              cudaMemcpyHostToDevice));
    }
    printf("[DeviceMemAlloc] expert weight table allocated (UNBOUND — awaiting BindExpertWeightTable)\n");

    // Dynamic graph instances live out-of-line so buffer_types.cuh can keep
    // ScoreBoard independent of the StageDirective/tiling headers.
    CUDA_CHECK(cudaMalloc(&d_dynamic_graphs_,
                          (size_t)N_TOKEN_BUFFER *
                              sizeof(tapid::graph::DynamicGraphInstance)));
    CUDA_CHECK(cudaMemset(d_dynamic_graphs_, 0,
                          (size_t)N_TOKEN_BUFFER *
                              sizeof(tapid::graph::DynamicGraphInstance)));

    // create scoreboards
    for (int i = 0; i < N_TOKEN_BUFFER; i++) {
        ScoreBoard h_sb{};
        h_sb.epoch_id = -1;
        h_sb.dynamic_graph = d_dynamic_graphs_ + i;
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


    // Coordination: CoordRequestQueue — device-only, cross-device via P2P
    CUDA_CHECK(cudaMalloc(&d_hrq_, sizeof(CoordRequestQueue)));
    CUDA_CHECK(cudaMemset(d_hrq_, 0, sizeof(CoordRequestQueue)));
    printf("[DeviceMemAlloc] CoordRequestQueue set\n");

    // Coordination: CoordGrantList — device-only, cross-device via P2P
    CUDA_CHECK(cudaMalloc(&d_hgl_, sizeof(CoordGrantList)));
    CUDA_CHECK(cudaMemset(d_hgl_, 0, sizeof(CoordGrantList)));
    printf("[DeviceMemAlloc] CoordGrantList set\n");

    // Coordination: CoordReadyQueues (D5.11 baton) — device-only, cross-device via P2P (a requester
    // arms this provider's grant readiness). Zero-init: atomics + armed flags + heads/tails all 0.
    CUDA_CHECK(cudaMalloc(&d_ready_, sizeof(CoordReadyQueues)));
    CUDA_CHECK(cudaMemset(d_ready_, 0, sizeof(CoordReadyQueues)));
    printf("[DeviceMemAlloc] CoordReadyQueues set\n");

    // Coordination: SwapExpertMap + backing weight buffer — device-only
    CUDA_CHECK(cudaMalloc(&d_swapBuf_, MATRIX_BYTES * N_MAX_SWAP_EXPERT));
    CUDA_CHECK(cudaMalloc(&d_sem_, sizeof(SwapExpertMap)));
    CUDA_CHECK(cudaMemset(d_sem_, 0, sizeof(SwapExpertMap)));
    CUDA_CHECK(cudaMemcpy(&(d_sem_->matrices), &d_swapBuf_, sizeof(float*), cudaMemcpyHostToDevice));
    printf("[DeviceMemAlloc] SwapExpertMap set\n");

    // Coordination: HostActionQueue — pinned-mapped (device writes instructions, host dispatches)
    CUDA_CHECK(cudaHostAlloc((void**)&h_hmq_, sizeof(HostActionQueue), cudaHostAllocMapped));
    memset(h_hmq_, 0, sizeof(HostActionQueue));
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_hmq_, (void*)h_hmq_, 0));
    printf("[DeviceMemAlloc] HostActionQueue set\n");

    // Drain signal — pinned-mapped (device writes signal, host DrainTokenQueue writes ack)
    CUDA_CHECK(cudaHostAlloc((void**)&h_drain_sig_, sizeof(HostDrainSignal), cudaHostAllocMapped));
    memset(h_drain_sig_, 0, sizeof(HostDrainSignal));
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_drain_sig_, (void*)h_drain_sig_, 0));
    printf("[DeviceMemAlloc] HostDrainSignal set\n");

    // Phase 3 PipelineDescriptor — pinned-mapped so host commands can update it in place.
    // Starts EMPTY (n_stages == 0): core ships no default recipe and names no op. Until
    // set_pipeline installs a descriptor (or set_program a program) the device claims no
    // work and HostScheduler::SubmitTokenTyped refuses submits (NoExecutionPlan).
    CUDA_CHECK(cudaHostAlloc((void**)&h_pipeline_, sizeof(PipelineDescriptor), cudaHostAllocMapped));
    memset(h_pipeline_, 0, sizeof(PipelineDescriptor));
    h_pipeline_->version.store(0u, cuda::memory_order_relaxed);
    h_pipeline_->n_stages = 0u;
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

    // ===== Phase 5a Step 1: work pool (HBM meta) — replaces the ibuf scratch ring =====
    // One contiguous HBM matrix arena; each work DataBlock is a logical slice. Step-1 keeps
    // slabs batch-sized (BUFFER_SIZE) so existing multi-stage pipelines keep full intermediates;
    // real small-slab (SLAB_ROWS) MoE sizing lands with the per-SOP block-set claim (Step 2/3).
    // Step 4.5: pool = work_slabs locally claimable slabs + carved reception-ring
    // slots (issues #30/#31). Recv slots are appended AFTER the local slabs so every
    // existing local-budget invariant (free == work_slabs) holds.
    // Issue #63/#187: HBM is allocated for the ACTIVE pool only (rings exist per active
    // sender, at the launch-time recv_ring_depth); descriptor-table capacity stays
    // MAX_WORK_POOL_TOTAL with a null tail.
    const size_t work_total = (size_t)active_work_pool_total_;
    CUDA_CHECK(cudaMalloc(&d_work_arena_, work_total * BUFFER_SIZE));
    CUDA_CHECK(cudaMemset(d_work_arena_, 0, work_total * BUFFER_SIZE));

    // Work sidecar arenas — sized to the ALLOCATED per-slab row capacity (issue #43:
    // SLAB_ROWS sidecars under BUFFER_SIZE slabs capped routed rows at 256/block).
    CUDA_CHECK(cudaMalloc(&d_work_dest_route_, work_total * N_BATCH_ROW * sizeof(DestRoute)));
    CUDA_CHECK(cudaMemset(d_work_dest_route_, 0, work_total * N_BATCH_ROW * sizeof(DestRoute)));
    CUDA_CHECK(cudaMalloc(&d_work_tokenid_,  work_total * N_BATCH_ROW * sizeof(TokenId)));
    CUDA_CHECK(cudaMemset(d_work_tokenid_, 0, work_total * N_BATCH_ROW * sizeof(TokenId)));
    CUDA_CHECK(cudaMalloc(&d_work_contrib_, work_total * N_BATCH_ROW * sizeof(ContribCount)));   // R2 arena
    CUDA_CHECK(cudaMemset(d_work_contrib_, 0, work_total * N_BATCH_ROW * sizeof(ContribCount)));
    CUDA_CHECK(cudaMalloc(&d_work_valid_, work_total * N_BATCH_ROW * sizeof(uint8_t)));           // R3
    CUDA_CHECK(cudaMemset(d_work_valid_, 0, work_total * N_BATCH_ROW * sizeof(uint8_t)));

    // Work DataBlock descriptors live in HBM (cudaMalloc); hand-initialize via host staging.
    for (int i = 0; i < (int)work_total; i++) {
        DataBlock h_wb{};
        uint64_t off = (uint64_t)i * BUFFER_SIZE;
        h_wb.pool_id            = POOL_WORK;
        h_wb.dblock_id          = (uint32_t)i;
        h_wb.matrix_offset_bytes = off;
        h_wb.matrix             = (char*)d_work_arena_ + off;
        h_wb.token_col_cap      = (uint32_t)TOKEN_COL_CAP;
        h_wb.slot_epoch         = 0;
        h_wb.epoch_id           = -1;
        h_wb.dest_route         = d_work_dest_route_ + (uint64_t)i * N_BATCH_ROW;
        h_wb.token_id           = d_work_tokenid_  + (uint64_t)i * N_BATCH_ROW;
        h_wb.contrib_count      = d_work_contrib_  + (uint64_t)i * N_BATCH_ROW;   // R2 (inert until 5b)
        h_wb.valid              = d_work_valid_    + (uint64_t)i * N_BATCH_ROW;
        h_wb.n_rows_meta        = (uint32_t)N_BATCH_ROW;
        // Ring layout: slot j of the ring fed by sender s has id work_slabs + s*DEPTH + j.
        h_wb.recv_src_device    = (i >= (int)work_slabs_)
                                      ? (uint32_t)((i - (int)work_slabs_) / recv_ring_depth_)
                                      : 0xFFFFFFFFu;
        h_wb.status.store(B_CLEANED, cuda::memory_order_relaxed);
        CUDA_CHECK(cudaMalloc(&d_work_container_[i], sizeof(DataBlock)));
        CUDA_CHECK(cudaMemcpy(d_work_container_[i], &h_wb, sizeof(DataBlock), cudaMemcpyHostToDevice));
    }
    // Pointer table at full capacity — the [work_total, MAX_WORK_POOL_TOTAL) tail is
    // null (d_work_container_ is zero-initialized) and never scanned (runtime
    // work_pool_size stops at work_total).
    CUDA_CHECK(cudaMalloc(&d_work_, MAX_WORK_POOL_TOTAL * sizeof(DataBlock*)));
    CUDA_CHECK(cudaMemcpy(d_work_, d_work_container_, MAX_WORK_POOL_TOTAL * sizeof(DataBlock*), cudaMemcpyHostToDevice));
    printf("[DeviceMemAlloc] work pool set (%d local slabs + %u active recv-ring slots"
           " of %d capacity, %zu MB each)\n",
           (int)work_slabs_, active_recv_slabs_, (int)MAX_RECV_SLABS,
           BUFFER_SIZE / (1024 * 1024));

    // Step 4.5: receiver-owned PER-SLOT release counters (P2P-readable by senders).
    // One cell per ring slot (sender*depth + slot) — issue #45: consumption is
    // drain-priority, not FIFO, so credit must be per slot identity.
    // Kept at MAX_RECV_SLABS capacity (tiny) so sender-indexed cells stay stable.
    CUDA_CHECK(cudaMalloc(&d_recv_released_,
                          MAX_RECV_SLABS * sizeof(cuda::atomic<uint32_t, cuda::thread_scope_system>)));
    CUDA_CHECK(cudaMemset(d_recv_released_, 0,
                          MAX_RECV_SLABS * sizeof(cuda::atomic<uint32_t, cuda::thread_scope_system>)));

    // Step 2 exact work-pool budget. Counts currently unreserved work slabs;
    // ApplySetProgram resets it after a validated install.
    {
        CUDA_CHECK(cudaMalloc(&d_work_pool_free_, sizeof(cuda::atomic<uint32_t, cuda::thread_scope_device>)));
        uint32_t free_init = (uint32_t)work_slabs_;
        CUDA_CHECK(cudaMemcpy(d_work_pool_free_, &free_init, sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    printf("[DeviceMemAlloc] work-pool free counter initialized\n");

#ifdef TAPID_TEST_PIPELINE_TRACE
    // Gate-B trace ring — HBM, zero-init (idx=0). Test-only; compiled out without the flag.
    CUDA_CHECK(cudaMalloc(&d_trace_, sizeof(IssueTraceRing)));
    CUDA_CHECK(cudaMemset(d_trace_, 0, sizeof(IssueTraceRing)));
    printf("[DeviceMemAlloc] pipeline trace ring allocated (test build)\n");
#endif

#ifdef TAPID_TEST_CORE_PROFILE
    CUDA_CHECK(cudaMalloc(&d_core_profile_, sizeof(CoreProfile)));
    ResetCoreProfile(CoreProfileMode::Off);
    printf("[DeviceMemAlloc] core profile sidecar allocated (test build, %zu bytes)\n",
           sizeof(CoreProfile));
#endif

    // Phase 5a Step 2 — flat pc-program (HBM execution authority + host readback mirror).
    // Zero-init: version=0, n_steps=0 (→ JobIssuer takes the non-program PipelineDescriptor path
    // until SetProgram),
    // entry_pc=INVALID_PC. ApplySetProgram installs the real steps[] under the seqlock.
    {
        CUDA_CHECK(cudaMalloc(&d_program_, sizeof(PipelineProgram)));
        CUDA_CHECK(cudaMemset(d_program_, 0, sizeof(PipelineProgram)));
        uint32_t inval = INVALID_PC;
        CUDA_CHECK(cudaMemcpy(&d_program_->entry_pc, &inval, sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMallocHost(&h_program_, sizeof(PipelineProgram)));
        memset(h_program_, 0, sizeof(PipelineProgram));
        h_program_->entry_pc = INVALID_PC;
    }

    // Graph-orchestration templates (design §5). Sized to the program envelope
    // so republishing never reallocates under a running persistent kernel:
    // one compact group per SOP stage, two arenas per device.
    {
        constexpr size_t kNodeCap = tapid::graph::kDeviceGraphNodeCap;
        constexpr size_t kGroupCap = tapid::graph::kDeviceGraphGroupCap;
        for (int slot = 0; slot < 2; slot++) {
            CUDA_CHECK(cudaMalloc(&d_graph_group_nodes_[slot],
                                  kNodeCap * sizeof(tapid::graph::GroupNodeTemplate)));
            CUDA_CHECK(cudaMemset(d_graph_group_nodes_[slot], 0,
                                  kNodeCap * sizeof(tapid::graph::GroupNodeTemplate)));
            CUDA_CHECK(cudaMalloc(&d_graph_groups_[slot],
                                  kGroupCap * sizeof(tapid::graph::ListGroupTemplate)));
            CUDA_CHECK(cudaMemset(d_graph_groups_[slot], 0,
                                  kGroupCap * sizeof(tapid::graph::ListGroupTemplate)));
        }
        // Zero header = "no graph published"; every device consumer must
        // tolerate it, because a program can be installed before a graph is.
        CUDA_CHECK(cudaMalloc(&d_graph_, sizeof(tapid::graph::GraphProgram)));
        CUDA_CHECK(cudaMemset(d_graph_, 0, sizeof(tapid::graph::GraphProgram)));
        CUDA_CHECK(cudaMalloc(&d_node_rt_,
                              (size_t)N_SCORE_BOARD * sizeof(tapid::graph::NodeRuntime)));
        CUDA_CHECK(cudaMemset(d_node_rt_, 0,
                              (size_t)N_SCORE_BOARD * sizeof(tapid::graph::NodeRuntime)));
        CUDA_CHECK(cudaMalloc(&d_health_, sizeof(tapid::graph::DeviceHealth)));
        CUDA_CHECK(cudaMemset(d_health_, 0, sizeof(tapid::graph::DeviceHealth)));
        CUDA_CHECK(cudaMalloc(&d_health_tracker_, sizeof(tapid::graph::HealthTracker)));
        CUDA_CHECK(cudaMemset(d_health_tracker_, 0, sizeof(tapid::graph::HealthTracker)));
        printf("[DeviceMemAlloc] Graph template arenas set (%zu group nodes, %zu groups x2)\n",
               kNodeCap, kGroupCap);
    }
    printf("[DeviceMemAlloc] pc-program allocated (HBM + host mirror)\n");

    // Phase 4 RuntimeConfig — HBM, seeded once from config.cuh compile-time defaults.
    {
        CUDA_CHECK(cudaMalloc(&d_rt_cfg_, sizeof(RuntimeConfig)));
        RuntimeConfig h_rt{};
        h_rt.hotspot_sb_threshold        = HOTSPOT_SB_THRESHOLD;
        h_rt.nanosleep_poll_delay_ns     = NANOSLEEP_POLL_DELAY_NS;
        h_rt.nanosleep_slot_wait_ns      = NANOSLEEP_SLOT_WAIT_NS;
        h_rt.nanosleep_poll_max_ns       = NANOSLEEP_POLL_MAX_NS;
        h_rt.provider_idle_retract_iters = PROVIDER_IDLE_RETRACT_ITERS;
        h_rt.omni_retry_limit            = (uint32_t)OMNI_RETRY_LIMIT;
        h_rt.sched_mode                  = SchedMode::T;   // Step 2 default: throughput
        h_rt.coord_daemon_pass_max_steps = 0u;
        h_rt.coord_grant_audit_budget    = 0u;   // 0 = full pool (D5.11 audit default)
        h_rt.coord_request_audit_budget  = 0u;   // 0 = full pool (D5.11 audit default)
#ifdef TAPID_TEST_COORD
        h_rt.test_coord_inject           = 0u;
        h_rt.test_coord_inject_type      = (uint32_t)CoordType::TestEcho;
        h_rt.test_coord_cookie           = 0u;
        for (uint32_t i = 0; i < 4u; i++) h_rt.test_coord_marker[i] = 0u;
        h_rt.test_hs_go                  = 0u;
        h_rt.test_hs_signal_id           = 0u;
        h_rt.test_hs_emit_ok             = 0u;
        h_rt.test_hs_done                = 0u;
        h_rt.test_hs_stale_done          = 0u;
        h_rt.test_hs_rearm               = 0u;
        h_rt.test_hs_result_ready        = 0u;
        for (uint32_t i = 0; i < COORD_URGENCY_LEVELS; i++) h_rt.test_layer_pending[i] = 0u;
        for (uint32_t i = 0; i < 16u; i++) h_rt.test_layer_post_order[i] = 0u;
        h_rt.test_layer_post_n           = 0u;
        h_rt.test_seg_go                 = 0u;
        h_rt.test_seg_max_steps          = 0u;
        h_rt.test_seg_target             = 0u;
        h_rt.test_seg_input_ready        = 0u;
        h_rt.test_seg_progress           = 0u;
        h_rt.test_seg_stop_reason        = 0u;
        h_rt.test_seg_rearm              = 0u;
        h_rt.test_seg_result_ready       = 0u;
        h_rt.test_xport_direct           = 0u;
        h_rt.test_xport_direct_count     = 0u;
        h_rt.test_granter_go             = 0u;
        h_rt.test_granter_claim_n        = 0u;
        h_rt.test_granter_claim_ready    = 0u;
        h_rt.test_crq_reclaim_go         = 0u;
        h_rt.test_crq_reclaim_result_ready = 0u;
        h_rt.test_hso_go                 = 0u;
        h_rt.test_hso_emit_ok            = 0u;
        h_rt.test_hso_both_done          = 0u;
        h_rt.test_hso_count0             = 0u;
        h_rt.test_hso_head_adv_young     = 0u;
        h_rt.test_hso_count_after_young  = 0u;
        h_rt.test_hso_head_adv_old       = 0u;
        h_rt.test_hso_count_after_old    = 0u;
        h_rt.test_hso_reuse_ok           = 0u;
        h_rt.test_hso_result_ready       = 0u;
        h_rt.test_baton_ready_consumed   = 0u;
        h_rt.test_baton_revoke_consumed  = 0u;
        h_rt.test_request_baton_consumed = 0u;
        h_rt.test_xport_large_bytes      = 0u;
        h_rt.test_xport_large_mismatches = 0u;
#endif
        CUDA_CHECK(cudaMemcpy(d_rt_cfg_, &h_rt, sizeof(RuntimeConfig), cudaMemcpyHostToDevice));
    }
    printf("[DeviceMemAlloc] RuntimeConfig allocated and seeded\n");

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

        // Fix 3 (#164): this thread issues the terminal_mirror_stream_ DMA (via
        // MonitorAndMoveDataToHost -> BumpTerminalMirror) on gpu_'s HBM mirror,
        // plus all the payload device<->host copies. CUDA's device binding is
        // per-thread; without cudaSetDevice(gpu_) a gpu_>=1 MoveOut thread would
        // target the wrong device and the mirror DMA silently failed — leaving
        // the term_out mirror stale at B_CLEANED forever. (Stop() at #161 does the
        // same for its stop-word DMA.)
        if (cudaSetDevice(gpu_) != cudaSuccess) {
            std::cerr << "[gpu" << gpu_ << "] MoveOut: cudaSetDevice failed" << std::endl;
        }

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
    // Issue #161. HBM word first: every device loop polls it, so the device starts
    // draining. Then the host flag, which stops MoveOut/ActionMonitor.
    //
    // Runs from Shutdown and again from the destructor, possibly after a sticky
    // device error, so a failed copy is logged, never CUDA_CHECK-exited, and the
    // host flag is always stored. Writing 1 twice is harmless.
    if (d_stop_word_ != nullptr && stop_stream_ != nullptr && h_stop_one_ != nullptr) {
        cudaError_t st = cudaSetDevice(gpu_);
        if (st == cudaSuccess) {
            st = cudaMemcpyAsync(d_stop_word_, h_stop_one_, sizeof(uint32_t),
                                 cudaMemcpyHostToDevice, stop_stream_);
        }
        if (st == cudaSuccess) st = cudaStreamSynchronize(stop_stream_);
        if (st != cudaSuccess) {
            fprintf(stderr, "[gpu%d] Stop: HBM stop word write failed: %s\n",
                    gpu_, cudaGetErrorString(st));
        }
    }
    if (h_stopFlag_) {
        h_stopFlag_->store(1u, cuda::memory_order_release);
    }
    {
        std::lock_guard<std::mutex> lock(token_queue_mutex_);
        feed_stop_ = true;
    }
    token_queue_cv_.notify_all();
}

void DeviceAgent::UploadDeviceConfig(const DeviceConfig& cfg)
{
    CUDA_CHECK(cudaSetDevice(gpu_));
    CUDA_CHECK(cudaMemcpyToSymbol(d_config, &cfg, sizeof(DeviceConfig)));
}

#ifdef TAPID_TEST_CORE_PROFILE
namespace {
__global__ void MarkCoreProfileWindow(CoreProfile* profile, bool finish)
{
    if (threadIdx.x != 0 || blockIdx.x != 0 ||
        profile->mode.load(cuda::memory_order_relaxed) !=
            (uint32_t)CoreProfileMode::Window) return;
    const uint64_t now = TapidGlobalClockNs();
    if (finish) {
        if (profile->capture_start_ns != 0u && profile->capture_end_ns == 0u)
            profile->capture_end_ns = now;
    } else {
        profile->capture_start_ns = now;
    }
    __threadfence();
}
}  // namespace

void DeviceAgent::ResetCoreProfile(CoreProfileMode mode)
{
    CUDA_CHECK(cudaSetDevice(gpu_));
    auto fallback = h_core_profile_staging_ == nullptr
                        ? std::make_unique<CoreProfile>() : nullptr;
    CoreProfile* host = h_core_profile_staging_ != nullptr
                            ? h_core_profile_staging_ : fallback.get();
    std::memset(host, 0, sizeof(CoreProfile));
    host->schema_version = CORE_PROFILE_SCHEMA_VERSION;
    host->mode.store((uint32_t)CoreProfileMode::Off, cuda::memory_order_relaxed);

    for (uint32_t slot = 0; slot < CORE_PROFILE_SCOREBOARD_MAP_CAPACITY; slot++) {
        host->scoreboard_map[slot].key = 0u;
        host->scoreboard_map[slot].scoreboard_index = UINT16_MAX;
    }
    for (uint32_t i = 0; i < (uint32_t)N_TOKEN_BUFFER; i++) {
        const uintptr_t key = reinterpret_cast<uintptr_t>(d_sb_container_[i]);
        uint32_t slot = (uint32_t)(((key >> 7u) ^ (key >> 19u)) &
                                   (CORE_PROFILE_SCOREBOARD_MAP_CAPACITY - 1u));
        while (host->scoreboard_map[slot].key != 0u) {
            slot = (slot + 1u) & (CORE_PROFILE_SCOREBOARD_MAP_CAPACITY - 1u);
        }
        host->scoreboard_map[slot].key = key;
        host->scoreboard_map[slot].scoreboard_index = (uint16_t)i;
    }

    const uint32_t mode_value = (uint32_t)mode;
    if (core_profile_stream_ == nullptr) {
        CUDA_CHECK(cudaMemcpy(d_core_profile_, host, sizeof(CoreProfile),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(
            reinterpret_cast<char*>(d_core_profile_) + offsetof(CoreProfile, mode),
            &mode_value, sizeof(mode_value), cudaMemcpyHostToDevice));
        if (mode == CoreProfileMode::Window) {
            MarkCoreProfileWindow<<<1, 1>>>(d_core_profile_, false);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        }
        return;
    }

    const uint32_t off = (uint32_t)CoreProfileMode::Off;
    CUDA_CHECK(cudaMemcpyAsync(
        reinterpret_cast<char*>(d_core_profile_) + offsetof(CoreProfile, mode),
        &off, sizeof(off), cudaMemcpyHostToDevice, core_profile_stream_));
    CUDA_CHECK(cudaStreamSynchronize(core_profile_stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_core_profile_, host, sizeof(CoreProfile),
                               cudaMemcpyHostToDevice, core_profile_stream_));
    CUDA_CHECK(cudaMemcpyAsync(
        reinterpret_cast<char*>(d_core_profile_) + offsetof(CoreProfile, mode),
        &mode_value, sizeof(mode_value), cudaMemcpyHostToDevice,
        core_profile_stream_));
    CUDA_CHECK(cudaStreamSynchronize(core_profile_stream_));
    if (mode == CoreProfileMode::Window) {
        MarkCoreProfileWindow<<<1, 1, 0, core_profile_stream_>>>(d_core_profile_, false);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(core_profile_stream_));
    }
}

void DeviceAgent::FinishCoreProfileWindow()
{
    // Call only after all submitted requests have been fetched/drained. This
    // nonblocking stream remains runnable beside the persistent workers.
    CUDA_CHECK(cudaSetDevice(gpu_));
    MarkCoreProfileWindow<<<1, 1, 0, core_profile_stream_>>>(d_core_profile_, true);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(core_profile_stream_));
}

void DeviceAgent::ReadCoreProfile(CoreProfile& out) const
{
    CUDA_CHECK(cudaSetDevice(gpu_));
    if (core_profile_stream_ == nullptr || h_core_profile_staging_ == nullptr) {
        CUDA_CHECK(cudaMemcpy(&out, d_core_profile_, sizeof(CoreProfile),
                              cudaMemcpyDeviceToHost));
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(h_core_profile_staging_, d_core_profile_,
                               sizeof(CoreProfile), cudaMemcpyDeviceToHost,
                               core_profile_stream_));
    CUDA_CHECK(cudaStreamSynchronize(core_profile_stream_));
    std::memcpy(&out, h_core_profile_staging_, sizeof(CoreProfile));
}
#endif

bool DeviceAgent::BindExpertWeightTable(const ExpertWeightTable& table)
{
    if (d_expert_weights_ == nullptr) {
        printf("[gpu%u] ExpertWeightTable not allocated; cannot bind\n", gpu_);
        return false;
    }
    CUDA_CHECK(cudaSetDevice(gpu_));
    // The shared router map is published immediately after this returns.
    // Finish the HBM descriptor upload first, so a newly routed job cannot
    // dereference the previous expert table (or a just-cleared entry).
    cudaError_t status = cudaMemcpyAsync(d_expert_weights_, &table,
        sizeof(ExpertWeightTable), cudaMemcpyHostToDevice, dense_weight_upload_stream_);
    if (status == cudaSuccess) status = cudaStreamSynchronize(dense_weight_upload_stream_);
    if (status != cudaSuccess) {
        printf("[gpu%u] ExpertWeightTable bind failed: %s\n", gpu_,
               cudaGetErrorString(status));
        return false;
    }
    // An expert-only AFD rank has no dense weights or legacy pool. Admission
    // must recognize its per-layer table, and clearing it must revoke that state.
    expert_weight_table_bound_ = false;
    for (uint32_t l = 0; l < (uint32_t)MAX_LAYERS; ++l) {
        for (uint32_t e = 0; e <= (uint32_t)MAX_EXPERTS_PER_LAYER; ++e) {
            const uint32_t slot = table.local_slot[l][e];
            if (slot < (uint32_t)MAX_LOCAL_EXPERT_SLOTS &&
                table.entry[slot].gate_up != 0u && table.entry[slot].down != 0u) {
                expert_weight_table_bound_ = true;
                return true;
            }
        }
    }
    return true;
}

bool DeviceAgent::PublishDenseWeights(const tapid::WeightPoolPlan& plan,
                                      void* arena, uint64_t capacity_bytes,
                                      bool take_ownership, std::string& error)
{
    if (h_dense_weights_staging_ == nullptr || h_weight_pool_staging_ == nullptr) {
        error = "DenseWeight metadata staging is not initialized";
        return false;
    }
    memset(h_dense_weights_staging_, 0, sizeof(DenseWeightTable));
    memset(h_weight_pool_staging_, 0, sizeof(WeightPool));
    uint32_t next_epoch = dense_weight_epoch_ + 1u;
    if (next_epoch == 0u) next_epoch = 1u;
    for (const tapid::PlannedWeightTensor& planned : plan.tensors) {
        DenseWeightSlot& slot = h_dense_weights_staging_->slots[planned.slot];
        slot.valid = 1u;
        slot.desc = planned.binding.desc;
        slot.desc.owner_device = (uint32_t)logical_id_;
        slot.desc.desc_epoch = next_epoch;
    }
    h_weight_pool_staging_->base = arena;
    h_weight_pool_staging_->capacity_bytes = capacity_bytes;
    h_weight_pool_staging_->used_bytes = plan.used_bytes;
    h_weight_pool_staging_->desc_epoch = next_epoch;

    cudaError_t status = cudaMemcpyAsync(
        d_dense_weights_, h_dense_weights_staging_, sizeof(DenseWeightTable),
        cudaMemcpyHostToDevice, dense_weight_upload_stream_);
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(d_weight_pool_, h_weight_pool_staging_,
                                 sizeof(WeightPool), cudaMemcpyHostToDevice,
                                 dense_weight_upload_stream_);
    }
    if (status == cudaSuccess) {
        status = cudaEventRecord(dense_weight_upload_done_, dense_weight_upload_stream_);
    }
    if (status != cudaSuccess) {
        error = std::string("DenseWeight metadata publish failed: ") +
                cudaGetErrorString(status);
        return false;
    }
    if (owns_dense_weight_arena_ && d_dense_weight_arena_ != nullptr) {
        retired_dense_weight_arenas_.push_back(d_dense_weight_arena_);
    }
    d_dense_weight_arena_ = arena;
    owns_dense_weight_arena_ = take_ownership;
    dense_weight_epoch_ = next_epoch;
    dense_weight_bound_ = true;
    return true;
}

// Transactional graph publish (S1). The header is the ONLY publishing store:
// templates land in the arena the device is not reading, then one 32-byte
// header copy swings every pointer at once. A rejection or a copy failure
// leaves the previously published graph fully intact.
bool DeviceAgent::StageGraphProgram(
    const tapid::graph::GraphProgramHost& host, std::string& error)
{
    graph_staged_ = false;
    if (d_graph_ == nullptr) {
        error = "graph arenas not allocated";
        return false;
    }
    if (!tapid::graph::GraphFitsDeviceEnvelope(host)) {
        error = "graph exceeds the device template envelope";
        return false;
    }

    CUDA_CHECK(cudaSetDevice(gpu_));
    const uint32_t slot = graph_live_slot_ ^ 1u;

    cudaError_t rc = cudaSuccess;
    if (!host.group_nodes.empty()) {
        rc = cudaMemcpyAsync(d_graph_group_nodes_[slot], host.group_nodes.data(),
                        host.group_nodes.size() *
                            sizeof(tapid::graph::GroupNodeTemplate),
                        cudaMemcpyHostToDevice, dense_weight_upload_stream_);
    }
    if (rc == cudaSuccess && !host.groups.empty()) {
        rc = cudaMemcpyAsync(d_graph_groups_[slot], host.groups.data(),
                        host.groups.size() *
                            sizeof(tapid::graph::ListGroupTemplate),
                        cudaMemcpyHostToDevice, dense_weight_upload_stream_);
    }
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(dense_weight_upload_stream_);
    if (rc != cudaSuccess) {
        error = std::string("graph template upload failed: ") +
                cudaGetErrorString(rc);
        return false;
    }

    graph_pending_slot_ = slot;
    graph_pending_n_group_nodes_ = (uint32_t)host.group_nodes.size();
    graph_pending_n_groups_ = (uint32_t)host.groups.size();
    graph_pending_entry_pc_ = host.entry_pc;
    graph_staged_ = true;
    return true;
}

// The single publishing store. Every arena byte it names is already on the
// device, so this is a 40-byte copy: the last place a multi-device install can
// fail, and the cheapest one.
bool DeviceAgent::CommitGraphProgram(std::string& error)
{
    if (!graph_staged_) {
        error = "no staged graph to commit";
        return false;
    }
    CUDA_CHECK(cudaSetDevice(gpu_));
    tapid::graph::GraphProgram header{};
    header.entry_pc = graph_pending_entry_pc_;
    header.group_nodes = d_graph_group_nodes_[graph_pending_slot_];
    header.groups = d_graph_groups_[graph_pending_slot_];
    header.n_group_nodes = graph_pending_n_group_nodes_;
    header.n_groups = graph_pending_n_groups_;
    cudaError_t rc = cudaMemcpyAsync(d_graph_, &header, sizeof(header),
        cudaMemcpyHostToDevice, dense_weight_upload_stream_);
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(dense_weight_upload_stream_);
    if (rc != cudaSuccess) {
        error = std::string("graph header publish failed: ") +
                cudaGetErrorString(rc);
        return false;
    }
    graph_live_slot_ = graph_pending_slot_;
    graph_staged_ = false;
    return true;
}

bool DeviceAgent::ReadDeviceHealth(tapid::graph::DeviceHealth& out)
{
    if (d_health_ == nullptr) return false;
    CUDA_CHECK(cudaSetDevice(gpu_));
    return cudaMemcpy(&out, d_health_, sizeof(out), cudaMemcpyDeviceToHost) ==
           cudaSuccess;
}

bool DeviceAgent::BindDenseWeights(const tapid::WeightPoolDesc& desc,
                                   std::string& error)
{
    tapid::WeightPoolPlan plan;
    if (!tapid::BuildWeightPoolPlan(desc, (uint32_t)logical_id_, plan, &error)) return false;
    cudaError_t status = cudaSetDevice(gpu_);
    if (status != cudaSuccess) {
        error = std::string("cudaSetDevice failed: ") + cudaGetErrorString(status);
        return false;
    }
    cudaPointerAttributes attr{};
    status = cudaPointerGetAttributes(&attr, desc.base);
    if (status != cudaSuccess ||
        (attr.type != cudaMemoryTypeDevice && attr.type != cudaMemoryTypeManaged) ||
        (attr.type == cudaMemoryTypeDevice && attr.device != gpu_)) {
        error = "WeightPoolDesc base is not device-accessible on the selected GPU";
        return false;
    }
    return PublishDenseWeights(plan, desc.base, desc.capacity_bytes, false, error);
}

bool DeviceAgent::BindDenseWeightsFromHost(const tapid::HostWeightPoolDesc& desc,
                                           std::string& error)
{
    tapid::WeightPoolPlan plan;
    if (!tapid::BuildHostWeightPlan(desc, (uint32_t)logical_id_, plan, &error)) return false;
    cudaError_t status = cudaSetDevice(gpu_);
    if (status != cudaSuccess) {
        error = std::string("cudaSetDevice failed: ") + cudaGetErrorString(status);
        return false;
    }
    size_t free_bytes = 0u;
    size_t total_bytes = 0u;
    status = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (status != cudaSuccess || plan.used_bytes > (uint64_t)free_bytes) {
        error = status == cudaSuccess
                    ? "DenseWeight arena exceeds currently free device memory"
                    : std::string("cudaMemGetInfo failed: ") + cudaGetErrorString(status);
        return false;
    }
    void* arena = nullptr;
    status = cudaMallocAsync(&arena, (size_t)plan.used_bytes,
                             dense_weight_upload_stream_);
    if (status != cudaSuccess) {
        error = std::string("DenseWeight cudaMallocAsync failed: ") +
                cudaGetErrorString(status);
        return false;
    }
    for (const tapid::PlannedWeightTensor& planned : plan.tensors) {
        status = cudaMemcpyAsync(static_cast<char*>(arena) +
                                     planned.binding.desc.offset_bytes,
                                 planned.host_data,
                                 (size_t)planned.binding.desc.nbytes,
                                 cudaMemcpyHostToDevice, dense_weight_upload_stream_);
        if (status != cudaSuccess) break;
    }
    if (status == cudaSuccess &&
        PublishDenseWeights(plan, arena, plan.used_bytes, true, error)) {
        return true;
    }
    if (status != cudaSuccess) {
        error = std::string("DenseWeight cudaMemcpyAsync failed: ") +
                cudaGetErrorString(status);
    }
    const cudaError_t cleanup = cudaFreeAsync(arena, dense_weight_upload_stream_);
    if (cleanup != cudaSuccess) {
        error += std::string("; cleanup failed: ") + cudaGetErrorString(cleanup);
    }
    return false;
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

void DeviceAgent::StartActionMonitor(cudaStream_t stream)
{
    action_stream_ = stream;
    action_thread_ = std::thread([this]() {
        uint32_t drain_head = 0;
        while (h_stopFlag_->load(cuda::memory_order_relaxed) == 0) {
            uint32_t committed = h_hmq_->head.load(cuda::memory_order_acquire)
                               + h_hmq_->count.load(cuda::memory_order_acquire);
            uint32_t batch_start = drain_head;
            while (drain_head != committed) {
                HostSignalCell& instr =
                    h_hmq_->slots[drain_head % HOST_SIGNAL_QUEUE_CAPACITY];
                // P1 race guard: EmitHostSignal commits the cell (count++) BEFORE the emitting
                // daemon fills src/dst/size and release-stores state=1. Dispatching on count alone
                // could hand the handler a half-filled cell (a real cudaMemcpyPeerAsync would read
                // stale src/size). Wait in FIFO order for the publish flag; the cell is imminent.
                if (instr.state.load(cuda::memory_order_acquire) != 1u) {
                    break;
                }
                uint32_t sid = instr.signal_id;
                if (sid < MAX_HOST_SIGNAL &&
                    tapid::g_host_signal_handlers[sid].fn != nullptr) {
                    tapid::HostSignalEntry entry = tapid::g_host_signal_handlers[sid];
                    entry.fn(instr, action_stream_);
                    if (entry.completion == HostSignalCompletion::Immediate) {
                        instr.state.store(2u, cuda::memory_order_release);
                    }
                }
                drain_head++;
            }
            if (drain_head != batch_start) {
                while (h_stopFlag_->load(cuda::memory_order_relaxed) == 0) {
                    cudaError_t q = cudaStreamQuery(action_stream_);
                    if (q == cudaSuccess) {
                        for (uint32_t i = batch_start; i != drain_head; i++) {
                            HostSignalCell& cell =
                                h_hmq_->slots[i % HOST_SIGNAL_QUEUE_CAPACITY];
                            uint32_t sid = cell.signal_id;
                            if (sid < MAX_HOST_SIGNAL &&
                                tapid::g_host_signal_handlers[sid].completion ==
                                    HostSignalCompletion::StreamOrdered) {
                                cell.state.store(2u, cuda::memory_order_release);
                            }
                        }
                        break;
                    }
                    if (q != cudaErrorNotReady) {
                        CUDA_CHECK(q);
                    }
                    std::this_thread::sleep_for(
                        std::chrono::milliseconds(HOST_MONITOR_SLEEP_MS));
                }
            }
            std::this_thread::sleep_for(
                std::chrono::milliseconds(HOST_MONITOR_SLEEP_MS));
        }
        printf("[ActionMonitor] gpu %d exiting\n", gpu_);
    });
}

void DeviceAgent::StopAllThreads() {

    {
        std::lock_guard<std::mutex> lock(token_queue_mutex_);
        feed_stop_ = true;
    }
    token_queue_cv_.notify_all();

    if (action_thread_.joinable()) {
        action_thread_.join();
        std::cout << "ActionMonitor thread joined" << std::endl;
    }

    if (move_in_thread_.joinable()) {
        move_in_thread_.join();
        std::cout << "MoveIn thread joined" << std::endl;
    }

    if (move_out_thread_.joinable()) {
        move_out_thread_.join();
        std::cout << "MoveOut thread joined" << std::endl;
    }
}

bool DeviceAgent::BindExpertPool(void* base, const uint32_t* ids,
                                 const uint32_t* offsets_elems, uint32_t n,
                                 DType dtype, bool take_ownership)
{
    if (base == nullptr || ids == nullptr || offsets_elems == nullptr) {
        fprintf(stderr, "[gpu%d] BindExpertPool: null base/ids/offsets\n", gpu_);
        return false;
    }
    if (n == 0u || n > (uint32_t)N_LOCAL_EXPERT_PER_DEVICE) {
        fprintf(stderr, "[gpu%d] BindExpertPool: %u experts out of range (1..%zu)\n",
                gpu_, n, N_LOCAL_EXPERT_PER_DEVICE);
        return false;
    }
    if (d_expMapLocal_ == nullptr) {
        fprintf(stderr, "[gpu%d] BindExpertPool: called before device memory allocation\n", gpu_);
        return false;
    }

    ExpertMapLocal h_eml{};
    h_eml.matrices = static_cast<float*>(base);
    h_eml.dtype    = dtype;
    for (uint32_t i = 0; i < n; i++) {
        h_eml.ids[i]     = ids[i];
        h_eml.offsets[i] = offsets_elems[i];
    }
    // Tail slots stay poisoned so a short bind cannot alias expert 0.
    for (uint32_t i = n; i < (uint32_t)N_LOCAL_EXPERT_PER_DEVICE; i++) {
        h_eml.ids[i]     = EXPERT_ID_UNBOUND;
        h_eml.offsets[i] = 0u;
    }

    // One memcpy into device GLOBAL memory. ResolveExpertWeightById dereferences
    // d_config.local_eml on every job, so a live daemon picks this up on the next
    // job with no relaunch. Callers rebinding a running daemon must quiesce first
    // (HostScheduler::BindExpertPool does).
    CUDA_CHECK(cudaSetDevice(gpu_));
    CUDA_CHECK(cudaMemcpy(d_expMapLocal_, &h_eml, sizeof(ExpertMapLocal),
                          cudaMemcpyHostToDevice));

    // Do NOT free a displaced owned pool here. JobDecoder stamps Job.wt[] at issue
    // time, so a job already sitting in a JobQueue can still hold pointers into it;
    // freeing now is a use-after-free the moment a worker picks that job up. Retire
    // it instead and release at teardown, when the kernels are stopped.
    if (owns_matrices_ && d_matrices_ != nullptr && d_matrices_ != h_eml.matrices) {
        retired_pools_.push_back(d_matrices_);
    }
    d_matrices_        = h_eml.matrices;
    owns_matrices_     = take_ownership;
    expert_pool_bound_ = true;

    printf("[gpu%d] expert pool bound: base=%p n=%u dtype=%u owned=%d\n",
           gpu_, base, n, (unsigned)dtype, (int)take_ownership);
    return true;
}


__global__ void __launch_bounds__(N_THREADS_PER_WORKER, 1) omni_entry()
{
    const uint32_t role = blockIdx.x;
    if (role == 0) {
        JobIssuer();
    }
    else if (role == 1) {
        CoordRequester();
    }
    else if (role == 2) {
        CoordRequestTracker();
    }
    else if (role == 3) {
        CoordProvider();
    }
    else if (role == 4) {
        CoordGrantTracker();
    }
    else if (role == 5) {
        HostCommandDecoder();
    }
    else {
        if (role >= N_WORKERS_PER_DEVICE + N_DAEMON_BLOCKS) return;
        PersistentCore(role - N_DAEMON_BLOCKS);
    }
}
