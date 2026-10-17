#ifndef DEVICE_AGENT_CUH
#define DEVICE_AGENT_CUH

#include <atomic>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <functional>
#include <unordered_map>
#include <string>
#include <thread>
#include <vector>

#include "core/shared/buffer_types.cuh"
#include "core/shared/device_config.cuh"
#include "core/kv_cache/kv_cache_types.cuh"
#include "result_store.cuh"
#include "core/device_side/daemon/scheduler_daemons.cuh"
#include "core/device_side/worker/workers.cuh"

namespace tapid {
struct HostWeightPoolDesc;
struct WeightPoolDesc;
struct WeightPoolPlan;
// Pointer-only use in this header; graph_builder.cuh / graph_orchestration.cuh
// carry the definitions and are included by device_agent.cu.
namespace graph {
struct GraphProgram;
struct GraphProgramHost;
struct GroupNodeTemplate;
struct ListGroupTemplate;
struct DynamicGraphInstance;
struct DeviceHealth;
struct HealthTracker;
struct NodeRuntime;
}
}

#ifdef ScoreBoard
    #error "ScoreBoard is defined as a macro!"
#endif

// S5c: the pre-omni_entry daemon_kernel / worker_kernel pair is gone. Both had
// been dead since the single persistent omni_entry launch replaced them (their
// only remaining callers were commented-out launches), and both took a
// JobQueue* that no longer exists.

// omni_entry block layout:
//   block 0               – JobIssuer
//   block 1               – CoordRequesterDaemon
//   block 2               – CoordRequestTracker
//   block 3               – CoordProviderDaemon
//   block 4               – CoordGrantTracker
//   block 5               – HostCommandDecoder
//   blocks 6 .. 6+N_WORKERS_PER_DEVICE-1 – Workers  (N_DAEMON_BLOCKS=6, local to device_agent.cu; review 1.5 retired the issue #190 DecodeLoopDaemon block)
// All state is accessed via __constant__ d_config; kernel is zero-arg.
__global__ void __launch_bounds__(N_THREADS_PER_WORKER, 1) omni_entry();

class DeviceAgent {
public:
    // active_device_count (issue #63): launch-time realized topology; sizes the
    // reception-ring allocation (active senders only). Capacity tables stay MAX_DEVICES.
    DeviceAgent(int physical_gpu, int logical_id, uint32_t active_device_count,
                uint32_t work_slabs = (uint32_t)N_WORK_SLABS,
                uint32_t recv_ring_depth = (uint32_t)N_RECV_RING_DEPTH);
    ~DeviceAgent();

    bool Initialize();
    void LaunchKernels(cudaStream_t ws, cudaStream_t ds);
    void StartMoveIn();   // starts DrainTokenQueue thread
    void StartMoveOut();

    // Called by DataFeeder thread to enqueue a token batch for this device.
    // Copies data into an owned buffer. Blocks when queue is at capacity.
    // False means stopped, or the legacy replica started draining before admission;
    // the scheduler must re-read residency and retry without losing this request.
    // feed_seq (issue #187 I3): host-global admission order; 0 outside TP.
    bool FeedToken(uint64_t request_id, const void* h_data,
                   size_t n_elements, DType dtype, uint32_t rows,
                   uint32_t cols, uint32_t expert_hint, uint64_t feed_seq = 0u,
                   const volatile uint32_t* expert_residency = nullptr,
                   bool nonblocking = false, bool allow_reroute = true);
    using ExpertReroute = std::function<bool(int, uint64_t, const void*, size_t,
                                           DType, uint32_t, uint32_t, uint32_t)>;
    void SetExpertReroute(ExpertReroute callback) { expert_reroute_ = std::move(callback); }
    void SetActiveExpertBalance(bool enabled) {
        h_drain_sig_->active_balance.store(enabled ? 1u : 0u, cuda::memory_order_release);
    }
    bool HasAcceptedInput() const { return has_accepted_input_.load(); }
    uint32_t OutstandingExpertRows() const {
        return h_drain_sig_->outstanding_rows.load(cuda::memory_order_acquire);
    }

    // Wire the shared ResultStore (owned by HostScheduler). Must be called before StartMoveOut.
    void SetResultStore(ResultStore* rs) { result_store_ = rs; }

    // Test utility: compare data against target with FLOAT_CMP_EPSILON tolerance.
    // Not called from the production path — use in self-test callbacks only.
    void CompareResults(const float* data, float target, size_t n);

    // Returns the current number of pending token batches in the queue.
    // Used by HostScheduler for shortest-queue routing.
    size_t TokenQueueSize() const {
        std::lock_guard<std::mutex> lock(token_queue_mutex_);
        return token_queue_.size();
    }
    bool HasUnissuedInput() const;
    // Host view of "this device can run a submitted batch": set_program published a
    // program entry (active_entry_pc_, release-stored after the all-device ack), or
    // ApplySetPipeline wrote a non-empty descriptor into the pinned h_pipeline_ (the
    // device stores n_stages, __threadfence_system()s, then acks — so a caller that saw
    // set_pipeline return Ok reads n_stages >= 1 here). Both only ever go from "none"
    // to "installed", so a true answer is stable.
    bool HasExecutionPlan() const;

    bool IsMoveInRunning()      const { return move_in_running_.load(); }
    bool IsMoveOutRunning()     const { return move_out_running_.load(); }

    HostCommandResult SendCommand(
        HostCommandType type,
        const void* payload,
        size_t payload_size,
        std::chrono::milliseconds timeout);

    void CheckInputBufferStatus();
    void CheckOutputBufferStatus();
    void CheckTokenQueueStatus();
    // Hang snapshot of a live device (terminal/work blocks, ScoreBoards and their
    // unfinished graph lists, workers, issuer, health) to stdout. Host-side reads only.
    void DebugDump();
    void CheckCoordRequestStatus();

    void PrintInputBuffers();
    void PrintOutputBuffers();
    void PrintFinalStatus(cudaStream_t stream);

    uint32_t IsStopped() const { return (*h_stopFlag_).load(cuda::memory_order_relaxed); };
    // Propagate stop to this device and any cascaded next device.
    void Stop();
    void StopAllThreads();

    int GetGPUId() const { return gpu_; }

    // Getters returning device pointer VALUES (addresses from cudaMalloc / cudaHostGetDevicePointer).
    // These do NOT access device memory on the host — they just return stored pointer values
    // so HostScheduler can build DeviceConfig and upload it via cudaMemcpyToSymbol.
    CoordRequestQueue* GetDeviceHRQ()          const { return d_hrq_; }
    CoordGrantList*    GetDeviceHGL()          const { return d_hgl_; }
    CoordReadyQueues*  GetDeviceReady()        const { return d_ready_; }
    HostActionQueue*  GetDeviceHMQ()          const { return d_hmq_; }
    HostDrainSignal*  GetDeviceDrainSig()     const { return d_drain_sig_; }
    PipelineDescriptor* GetDevicePipeline()    const { return d_pipeline_; }
    PipelineDescriptor* GetHostPipeline()      const { return h_pipeline_; }  // pinned-mapped, host-readable
    PipelineProgram*    GetDeviceProgram()     const { return d_program_; }   // Step 2: HBM execution authority
    // Graph orchestration: the published template header for d_program_.
    const tapid::graph::GraphProgram* GetDeviceGraph() const { return d_graph_; }
    // Transactional publish, split so a MULTI-device install is all-or-nothing.
    // Stage copies the templates into the arena the device is NOT reading and
    // remembers the header it would publish; Commit performs that single
    // publishing store. The scheduler stages every device before committing
    // any, so a failure on device 3 cannot leave devices 0-2 running a graph
    // that no device's program matches. Stage failure leaves the previous graph
    // active on that device, and an uncommitted stage is simply discarded.
    bool StageGraphProgram(const tapid::graph::GraphProgramHost& host,
                           std::string& error);
    bool CommitGraphProgram(std::string& error);
    // Single-device convenience: stage then commit on one card (set_pipeline's
    // per-device publish).
    bool UploadGraphProgram(const tapid::graph::GraphProgramHost& host,
                            std::string& error)
    {
        return StageGraphProgram(host, error) && CommitGraphProgram(error);
    }
    tapid::graph::NodeRuntime*   GetDeviceNodeRuntime() const { return d_node_rt_; }
    tapid::graph::DeviceHealth*  GetDeviceHealth()  const { return d_health_; }
    tapid::graph::HealthTracker* GetDeviceHealthTracker() const { return d_health_tracker_; }
    // Host readback of the watchdog record. 64 bytes per card, versus the
    // 312 KB of ScoreBoard the host used to pull to answer the same question.
    bool ReadDeviceHealth(tapid::graph::DeviceHealth& out);
    PipelineProgram*    GetHostProgram()       const { return h_program_; }   // Step 2: host readback mirror
    // Step 2 feeder active-entry cache (host-side). Set after all-device ack; read in DrainTokenQueue.
    void     SetActiveProgramEntryPc(uint32_t pc) { active_entry_pc_.store(pc, std::memory_order_release); }
    uint32_t ActiveProgramEntryPc() const { return active_entry_pc_.load(std::memory_order_acquire); }
    RuntimeConfig*      GetDeviceRtCfg()       const { return d_rt_cfg_; }
    HostCommandQueue*   GetDeviceHCQ()        const { return d_hcq_; }
    BatchContext*       GetDeviceBatchContext() const { return d_batch_ctx_; }
    SwapExpertMap*    GetDeviceSEM()          const { return d_sem_; }
    WeightPool*       GetDeviceWeightPool()   const { return d_weight_pool_; }
    DenseWeightTable* GetDeviceDenseWeights() const { return d_dense_weights_; }
    // DenseWeight binding is independent of program publication. The primary
    // door borrows an existing device allocation; the explicitly named host
    // convenience allocates an arena owned by this agent.
    bool BindDenseWeights(const tapid::WeightPoolDesc& desc, std::string& error);
    bool BindDenseWeightsFromHost(const tapid::HostWeightPoolDesc& desc,
                                  std::string& error);
    bool IsDenseWeightBound() const { return dense_weight_bound_; }

    // ---- kv_cache_mgr + decode-loop control (issue #190 decode design §3.1/§3.2) ----
    // Configure carves the state pools, builds the [slot][layer] descriptor
    // table, publishes it, and installs the decode daemon's generation config.
    // Alloc/Release manage slot sequences; Audit dumps the live device table.
    // The pyshim reaches these through HostScheduler fan-out. State pools are
    // TAPID-owned HBM (KV storage is new, unlike the borrowed weight arena).
    bool KvConfigure(uint32_t max_slots, uint32_t max_len,
                     const uint32_t* layer_kinds, uint32_t n_layers,
                     uint32_t paged_stride_elems, uint64_t fixed_state_elems,
                     DType paged_dtype, DType fixed_dtype,
                     const tapid::DecodeLoopCtl& decode_cfg, std::string& error);
    bool KvAllocSequence(uint32_t slot, uint32_t prompt_len,
                         uint32_t max_new_tokens, uint64_t seq,
                         std::string& error);
    bool KvReleaseSequence(uint32_t slot, std::string& error);
    // Shared tail of the release quiesce handshake: poll slot_quiesced_gen
    // against `baseline`; on ack clear the pending gate and return the slot's
    // held pages, on timeout mark the gate (flag + baseline) and fail. Used by
    // KvReleaseSequence's first attempt AND by the retry/alloc recheck paths,
    // so a timed-out release can always be finished but never reported done
    // without the device's ack.
    bool KvQuiesceFinish(uint32_t slot, uint32_t baseline, std::string& error);
    // External page-table filler (vLLM mode): replace the slot's page row
    // with caller-supplied page ids. Zeroes only pages new to the slot; hands
    // back any pages the internal allocator gave this slot (the filler takes
    // over ownership). Publishes page row before region row.
    bool KvSetPages(uint32_t slot, const uint32_t* page_ids, uint32_t n_pages,
                    std::string& error);
    bool KvDumpAudit(std::string& out);
    // Filler mode (external page table, e.g. the vLLM runner): the built-in
    // allocator stands down. kv_alloc skips the free-list pop, the internal
    // page tracking and the page memset — kv_set_pages owns the page row
    // end to end (with zero-on-first-sight, which also covers a fresh
    // generation since the region cap starts at 0). The free list exists for
    // standalone callers (decode_smoke) only; a filler-mode run should never
    // mutate it, so alloc keeps a non-fatal invariant tripwire on it.
    void KvSetFiller(bool filler);
    void KvFillerTripwire();
    // Review 1.4: the seq_id a request_id stamps into TokenId. A request_id
    // that names an armed slot maps to that slot's 64-bit sequence identity;
    // anything else passes through unchanged (non-decode submissions keep
    // their client key as identity).
    uint64_t ResolveSeqId(uint64_t request_id) const;
    // Review 1.6-b: the reverse mapping — which ARMED slot owns this 64-bit
    // sequence identity? Linear scan (MAX_DECODE_SLOTS is small); -1 when the
    // identity has no live binding (released mid-flight, or not a decode
    // sequence at all).
    int SlotForSeqId(uint64_t seq_id) const;
    // PR#201 review finding 6: whether a direct-path result (stored under the
    // caller's request_id — a REUSABLE decode slot key) still binds to that
    // key: its sidecar names the slot's current arming, or it is the
    // pass-through stamping of an unarmed slot. A dead generation's late
    // output binds to nothing and must not enter the queue.
    bool ResultBindsToKey(uint64_t key, uint64_t row_seq) const;
    tapid::KvCacheState*  GetDeviceKvCache()   const { return d_kv_cache_; }
    tapid::DecodeLoopCtl* GetDeviceDecodeCtl() const { return d_decode_ctl_; }
    // Dedicated non-blocking stream used by DenseWeight upload (CODEX-P1-001/P1-002).
    // Persistent-kernel safe: allocation/copy/event on this stream do not perform a
    // device-wide implicit synchronization against the daemon's resident kernels.
    cudaStream_t GetDenseWeightUploadStream() const { return dense_weight_upload_stream_; }
    cudaEvent_t  GetDenseWeightUploadDoneEvent() const { return dense_weight_upload_done_; }

#ifdef TAPID_TEST_COORD
    // Test-only (coord-registry E2E): trigger one coordination request of the given CoordType
    // (default TestEcho) with a payload cookie, and read back this device's CoordRequestQueue /
    // CoordGrantList snapshots for status-transition observation.
    void InjectTestCoord(CoordType type = CoordType::TestEcho, uint32_t cookie = 0u);
    void ReadCRQ(CoordRequestQueue& out) const;   // out-param: queue is non-copyable (atomics)
    void ReadCGL(CoordGrantList& out) const;       // out-param: list is non-copyable (atomics)
    void TriggerHostSignalProbe(uint32_t signal_id);  // host-signal substrate probe (Case 7)
    void TriggerHostSignalOrderProbe();  // out-of-ring-order HMQ reclaim probe (FIFO head safety)
    void SeedLayerTest(const uint32_t pending[COORD_URGENCY_LEVELS]);  // layer-arbitration probe (Case 4)
    void RunSegmentProbe(uint32_t max_steps, uint32_t target,
                         uint32_t input_ready, bool reset_progress);  // segment-burst probe (Case 8)
    void SetXportDirect(uint32_t val);   // arm test DirectWriteIntent proposal (propose_transport)
    void ResetGranterClaimLog();         // clear the provider-side serving-order record
    void TriggerGranterTest();           // post reverse-order layer requests (per-layer serving)
    void TriggerCrqReclaimProbe();       // out-of-FIFO-order CRQ reclaim probe
#endif
    // Bind an externally-produced expert weight pool (vLLM, a user PyTorch
    // script, an HF loader, or SyntheticExpertPool in tests). This is the ONLY
    // way weights enter the daemon — TAPID never synthesizes contents.
    //
    // Callable before OR after LaunchAll(): ResolveExpertWeightById re-reads
    // ExpertMapLocal from global memory on every job, so a rebind is one
    // cudaMemcpy and needs no kernel relaunch.
    //
    // SAFE WINDOW: no work in flight — before LaunchAll, or on a running daemon
    // that has not been given tokens yet. REBINDING UNDER LIVE TRAFFIC IS NOT
    // YET SAFE: JobDecoder stamps Job.wt[] at issue time, so a batch already in
    // a JobQueue holds pointers into the previous pool and a concurrent swap
    // mixes old and new weights within one batch. HostScheduler::BindExpertPool
    // quiesces ADMISSION, which does not drain already-issued jobs. See the
    // follow-up issue on draining in-flight work before a weight swap.
    //
    // A pool previously bound with take_ownership is NEVER freed here — jobs may
    // still hold stamped pointers into it. It is retired and freed at teardown.
    //
    //   base           device pointer to the weight pool
    //   ids            n expert ids owned by this device
    //   offsets_elems  per-expert offset from base, in ELEMENTS (not bytes)
    //   dtype          storage dtype of the pool
    //   take_ownership true only if TAPID should cudaFree(base) at teardown.
    //                  Leave false for client-owned memory.
    bool BindExpertPool(void* base, const uint32_t* ids, const uint32_t* offsets_elems,
                        uint32_t n, DType dtype, bool take_ownership = false);
    bool IsExpertPoolBound() const { return expert_pool_bound_; }

    ExpertMapLocal*   GetDeviceEML()          const { return d_expMapLocal_; }
    float*            GetExpertMatricesBase() const { return d_matrices_; }
    ScoreBoard**      GetDeviceSBArray()      const { return d_sb_; }
    // Scheduling state getters
    DaemonStatus*      GetDeviceDS()        const { return d_ds_; }
    WorkerStatusBoard* GetDeviceWSB()       const { return d_wsb_; }
    cuda::atomic<uint32_t, cuda::thread_scope_system>* GetDeviceStopFlag() const { return d_stopFlag_; }
    cuda::atomic<uint32_t, cuda::thread_scope_device>* GetDeviceStopWord() const { return d_stop_word_; }
    // Issue #162: HBM terminal-status mirrors, host-visible for wiring.
    cuda::atomic<uint32_t, cuda::thread_scope_device>* GetDeviceTermInHint()  const { return d_term_in_hint_; }
    cuda::atomic<uint32_t, cuda::thread_scope_device>* GetDeviceTermOutHint() const { return d_term_out_hint_; }
    // Phase 5a Step 1 substrate accessors (replace TIB/TOB/IBuf).
    DataBlock**        GetDeviceTermIn()    const { return d_tib_; }
    DataBlock**        GetDeviceTermOut()   const { return d_tob_; }
    DataBlock**        GetDeviceWorkPool()  const { return d_work_; }
    float*             GetTermInArena()     const { return d_term_in_arena_; }
    float*             GetTermOutArena()    const { return d_term_out_arena_; }
    float*             GetWorkArena()       const { return d_work_arena_; }
    DestRoute*         GetTermInDestRoute() const { return d_term_in_dest_route_; }
    TokenId*           GetTermInTokenId()   const { return d_term_in_tokenid_; }
    ContribCount*      GetTermInContrib()   const { return d_term_in_contrib_; }
    DestRoute*         GetWorkDestRoute()   const { return d_work_dest_route_; }
    TokenId*           GetWorkTokenId()     const { return d_work_tokenid_; }
    ContribCount*      GetWorkContrib()     const { return d_work_contrib_; }
    uint8_t*           GetWorkValid()       const { return d_work_valid_; }
    cuda::atomic<uint32_t, cuda::thread_scope_device>* GetDeviceWorkPoolFree() const { return d_work_pool_free_; }
    // Step 4.5 cross-device reception substrate (issues #30/#31) + TokenId readback (#29).
    cuda::atomic<uint32_t, cuda::thread_scope_system>* GetDeviceRecvReleased() const { return d_recv_released_; }
    DataBlock*         GetWorkBlockDesc(uint32_t i) const { return d_work_container_[i]; }
    TokenId*           GetTermOutTokenId() const { return d_term_out_tokenid_; }
#ifdef TAPID_TEST_PIPELINE_TRACE
    // Gate-B trace ring (test-only; IMPLEMENT_step2 §25). HBM alloc; host reads back via cudaMemcpy.
    IssueTraceRing*    GetDeviceTraceRing() const { return d_trace_; }
#endif
#ifdef TAPID_TEST_CORE_PROFILE
    CoreProfile* GetDeviceCoreProfile() const { return d_core_profile_; }
    void ResetCoreProfile(CoreProfileMode mode);
    void ReadCoreProfile(CoreProfile& out) const;
#endif

    void UploadDeviceConfig(const DeviceConfig& cfg);
    void StartActionMonitor(cudaStream_t stream);

private:

    bool DeviceMemAlloc();

    void DrainTokenQueue();
    void CompleteExpertDemand(uint64_t request_id);
    void MonitorAndMoveDataToHost();
    bool MoveDataToHost(void* src, DType dtype, uint64_t request_id,
                        uint32_t rows, uint32_t cols, uint32_t row_stride,
                        std::vector<TokenId> token_ids = {});

    // Issue #162 host→device mirror DMA. `term_in` selects term_in (MoveIn)
    // vs term_out (MoveOut); `slot` is the terminal slot index. Writes the
    // staged value then async-copies it to the HBM mirror on
    // terminal_mirror_stream_. Host-only; the device keeps its own seams in
    // data_substrate.cuh. Call AFTER the authoritative status.store.
    void BumpTerminalMirror(bool term_in, uint32_t slot, BufferStatus status);

    // Token batch request for the internal producer-consumer queue.
    // Owns a copy of the data so the caller's buffer is free after FeedToken returns.
    struct TokenBatchRequest {
        uint64_t          request_id;
        std::vector<uint8_t> data;
        DType             dtype;
        uint32_t          rows;
        uint32_t          cols;
        uint32_t          expert_hint;
        uint64_t          feed_seq;   // issue #187: stamped onto the terminal-input block
        bool              reroutable{false}; // at most one queued handoff, never a running task
    };

    int gpu_;
    int logical_id_;
    // Issue #63 launch-time realized topology + derived active allocation sizes.
    uint32_t active_device_count_{0};
    // Issue #187 launch-time pools (pattern #63): realized work-slab count and
    // per-sender recv-ring depth, fed by HostScheduler::Initialize.
    uint32_t work_slabs_{(uint32_t)N_WORK_SLABS};
    uint32_t recv_ring_depth_{(uint32_t)N_RECV_RING_DEPTH};
    uint32_t active_recv_slabs_{0};      // = active_device_count_ * recv_ring_depth_
    uint32_t active_work_pool_total_{0}; // = work_slabs_ + active_recv_slabs_

    // ---- Phase 5a Step 1 data substrate (replaces ti/to/ibuf) ----
    // Terminal regime: DataBlock meta in pinned-mapped DRAM (host participates in handshake).
    // Names/count preserved (N_TERMINAL == N_TOKEN_BUFFER) to keep debug/print paths stable.
    DataBlock* h_tib_[N_TERMINAL];                 // term_in host (pinned-mapped) meta
    DataBlock* d_tib_container_[N_TERMINAL];       // device-side pointers (UVA alias)
    DataBlock** d_tib_ = nullptr;                  // device array → term_in
    DataBlock* h_tob_[N_TERMINAL];                 // term_out host (pinned-mapped) meta
    DataBlock* d_tob_container_[N_TERMINAL];
    DataBlock** d_tob_ = nullptr;                  // device array → term_out

    // Work regime: DataBlock meta in HBM (cudaMalloc). Replaces the ibuf scratch ring.
    // Step 4.5: ids [N_WORK_SLABS, work_pool_size) are the carved reception rings
    // (issues #30/#31) — scanned by the READY-frontier walk, excluded from local budget.
    // Issue #63: only [0, active_work_pool_total_) are allocated; the tail stays null.
    DataBlock* d_work_container_[MAX_WORK_POOL_TOTAL]{};  // device descriptor pointers
    DataBlock** d_work_ = nullptr;                    // device array → work_pool

    // Contiguous HBM matrix arenas (one per pool, D1.13).
    float* d_term_in_arena_{nullptr};
    float* d_term_out_arena_{nullptr};
    float* d_work_arena_{nullptr};

    // Sidecar arenas (per pool) — reserved Step 1, populated Step 8.
    DestRoute*    d_term_in_dest_route_{nullptr};
    TokenId*      d_term_in_tokenid_{nullptr};
    ContribCount* d_term_in_contrib_{nullptr};   // R2: terminal Recombine-counter arena; 5a primitive live
    DestRoute*    d_work_dest_route_{nullptr};
    TokenId*      d_work_tokenid_{nullptr};
    ContribCount* d_work_contrib_{nullptr};       // R2: work Recombine-counter arena; 5a primitive live
    uint8_t*      d_work_valid_{nullptr};          // R3: work occupancy arena (inert until 5b)

    // Exact Step-2 work-pool free counter (replaces scalar credits).
    cuda::atomic<uint32_t, cuda::thread_scope_device>* d_work_pool_free_{nullptr};

    // Step 4.5 (issues #30/#31): receiver-owned per-sender recv-ring release counters
    // (HBM array[MAX_DEVICES]; senders read their cell over P2P to restore ring credit).
    cuda::atomic<uint32_t, cuda::thread_scope_system>* d_recv_released_{nullptr};

    // Step 4.5 (issue #29): term_out per-row TokenId arena for the terminal readback witness.
    TokenId* d_term_out_tokenid_{nullptr};

#ifdef TAPID_TEST_PIPELINE_TRACE
    // Gate-B per-issue-round trace ring (test-only; compiled only under the flag).
    IssueTraceRing* d_trace_{nullptr};
#endif
#ifdef TAPID_TEST_CORE_PROFILE
    CoreProfile* d_core_profile_{nullptr};
    CoreProfile* h_core_profile_staging_{nullptr};
    cudaStream_t core_profile_stream_{nullptr};
#endif

    ExpertMapLocal* d_expMapLocal_;

    // Currently bound weight-pool base. Freed at teardown ONLY when
    // owns_matrices_ — a client-supplied pool belongs to the client.
    float* d_matrices_{nullptr};
    bool   owns_matrices_{false};
    bool   expert_pool_bound_{false};
    // Owned pools displaced by a later bind. Never freed at rebind time (issued
    // jobs may still hold stamped Job.wt[] pointers into them); drained at teardown.
    std::vector<float*> retired_pools_;
    // DenseWeight metadata pointers stay stable for the daemon lifetime. The
    // active arena is normally client-owned; only the explicit host-copy path
    // transfers ownership to TAPID. Displaced owned arenas are retired until
    // teardown because already-issued jobs can retain stamped pointers.
    WeightPool*       d_weight_pool_{nullptr};
    DenseWeightTable* d_dense_weights_{nullptr};
    void*             d_dense_weight_arena_{nullptr};
    bool              owns_dense_weight_arena_{false};
    bool              dense_weight_bound_{false};
    std::vector<void*> retired_dense_weight_arenas_;
    uint32_t          dense_weight_epoch_{0u};
    float* d_inBuf_[N_TERMINAL];                   // cached slice ptrs into d_term_in_arena_  (debug)
    float* d_outBuf_[N_TERMINAL];                  // cached slice ptrs into d_term_out_arena_ (debug)

    ScoreBoard* d_sb_container_[N_TOKEN_BUFFER];
    ScoreBoard** d_sb_ = nullptr;
    DaemonStatus* d_ds_;
    WorkerStatusBoard* d_wsb_;

    cuda::atomic<uint32_t, cuda::thread_scope_system>* h_stopFlag_{0};
    cuda::atomic<uint32_t, cuda::thread_scope_system>* d_stopFlag_{0};
    // Issue #161: the HBM copy of the stop signal, the only one ShouldRun() reads.
    // A host-mapped thread_scope_system acquire from every thread of every CTA per
    // round stalls the whole device, HBM-only CTAs included (hbm_poll_bench S7).
    // Stop() writes it by DMA on stop_stream_ (non-blocking, so it does not queue
    // behind the resident omni_entry) from pinned staging h_stop_one_; Termination()
    // stores it from the device. h_stopFlag_ stays the host-visible channel.
    cuda::atomic<uint32_t, cuda::thread_scope_device>* d_stop_word_{nullptr};
    cudaStream_t stop_stream_{nullptr};
    uint32_t*    h_stop_one_{nullptr};

    // Issue #162: HBM per-slot terminal-status mirrors + the host DMA channel
    // that keeps them in sync with MoveIn/MoveOut transitions. Same shape as the
    // #161 stop-word channel: HBM words, dedicated non-blocking stream (so a
    // mirror DMA never queues behind the resident omni_entry), pinned staging.
    // h_term_hint_stage_[pool][slot]: pool 0 feeds term_in (MoveIn), pool 1
    // feeds term_out (MoveOut) — one writer per row, no inter-thread hazard.
    cuda::atomic<uint32_t, cuda::thread_scope_device>* d_term_in_hint_{nullptr};
    cuda::atomic<uint32_t, cuda::thread_scope_device>* d_term_out_hint_{nullptr};

    // kv_cache_mgr + decode-loop control (issue #190). Stable daemon-lifetime
    // pointers wired into the uploaded DeviceConfig; contents are published by
    // DMA from the pinned staging mirrors (same pattern as d_dense_weights_).
    // The state pool is TAPID-owned HBM carved at KvConfigure.
    tapid::KvCacheState*  d_kv_cache_{nullptr};
    tapid::KvCacheState*  h_kv_cache_staging_{nullptr};   // pinned, host mirror
    void*                 d_kv_pool_{nullptr};
    uint64_t              d_kv_pool_bytes_{0};
    // Page free list (paged KV). Built once at KvConfigure — identity
    // order, or a fixed-seed Fisher-Yates permutation when
    // TAPID_KV_SCRAMBLE=1 (deterministic scatter so the device's paged gather
    // is exercised end-to-end). Alloc pops, Release pushes back.
    std::vector<uint32_t> kv_free_pages_;
    uint64_t              kv_page_bytes_{0};   // one wide page, bytes
    uint32_t              kv_total_pages_{0};  // free-list size at Configure
    // Pages the INTERNAL allocator handed each slot. Review 1.4 lifecycle:
    // release does NOT return them to the free list — they stay HELD by the
    // slot until its next alloc reuses/extends them, so an async ghost step
    // from the released generation can never write into a page another
    // sequence owns. (The daemon-confirmed quiesce handshake will own the
    // eventual return; until then the free list never grows back and the
    // audit shows held pages per slot.) Empty once an external filler
    // (KvSetPages) takes the slot over — the filler's ids are the caller's
    // accounting, never re-mixed into the list.
    std::vector<uint32_t> kv_slot_internal_pages_[tapid::MAX_DECODE_SLOTS];
    // See KvSetFiller. Set once by the external filler's session right after
    // KvConfigure, read on every alloc.
    bool kv_filler_mode_{false};
    // Sequence identity (review 1.4): the 64-bit id of each slot's live
    // generation. Assigned by HostScheduler (ONE counter for all devices —
    // a TP group must bind the same id everywhere) and mirrored into the
    // device SlotIdentity table at alloc/release. Also the TokenId.seq_id
    // stamp source for host-fed terminal rows (io_interface).
    uint64_t kv_slot_seq_[tapid::MAX_DECODE_SLOTS] = {};
    // Quiesce-pending gate for a timed-out release: kv_slot_quiesce_awaiting_
    // [slot] is the pending marker; kv_slot_quiesce_baseline_[slot] holds the
    // slot_quiesced_gen value the device ack is measured against. The flag is
    // kept SEPARATE from the baseline because 0 is a valid baseline (the
    // mailbox starts at zero) — encoding pending as a nonzero baseline made a
    // first-release timeout indistinguishable from "no pending". A release
    // whose handshake never completed must not hand its slot (or, in filler
    // mode, its externally-owned pages) back into circulation — the dead
    // generation's kernels may still hold their region/page pointers.
    // KvAllocSequence re-checks the mailbox and refuses while it is stalled;
    // a repeated kv_release finishes the handshake instead of reporting a
    // false idempotent success.
    bool     kv_slot_quiesce_awaiting_[tapid::MAX_DECODE_SLOTS] = {};
    uint32_t kv_slot_quiesce_baseline_[tapid::MAX_DECODE_SLOTS] = {};
    tapid::DecodeLoopCtl* d_decode_ctl_{nullptr};
    tapid::DecodeLoopCtl* h_decode_ctl_staging_{nullptr}; // pinned, host mirror
    uint32_t*    h_term_hint_stage_{nullptr};   // [2][N_TERMINAL], pinned
    cudaStream_t terminal_mirror_stream_{nullptr};

    // Coordination structures — device-only (cudaMalloc), cross-device via P2P
    CoordRequestQueue* d_hrq_{nullptr};
    CoordGrantList*    d_hgl_{nullptr};
    CoordReadyQueues*  d_ready_{nullptr};
    SwapExpertMap*    d_sem_{nullptr};
    float*            d_swapBuf_{nullptr};  // backing weight memory for d_sem_->matrices

    // Host-signaling queue — pinned-mapped (device writes, host reads)
    HostActionQueue*  h_hmq_{nullptr};  // host pointer
    HostActionQueue*  d_hmq_{nullptr};  // device pointer

    // Drain handshake — pinned-mapped (device writes signal, host DrainTokenQueue writes ack)
    HostDrainSignal*  h_drain_sig_{nullptr};  // host pointer
    HostDrainSignal*  d_drain_sig_{nullptr};  // device pointer (UVA alias)

    // Phase 4 runtime config — HBM-resident (cudaMalloc, NOT pinned-mapped)
    RuntimeConfig*      d_rt_cfg_{nullptr};

    // Phase 3 control plane — pinned-mapped host/device shared memory
    PipelineDescriptor* h_pipeline_{nullptr};
    PipelineDescriptor* d_pipeline_{nullptr};
    // Phase 5a Step 2 — flat pc-program (HBM cudaMalloc, NOT pinned). h_program_ is a host-side
    // readback/validation mirror; d_program_ is the device execution authority.
    PipelineProgram*    h_program_{nullptr};
    PipelineProgram*    d_program_{nullptr};
    // Graph orchestration templates. Daemon lifetime, sized to the program
    // envelope (MAX_PROGRAM_STEPS nodes) so a republish never reallocates under
    // a running kernel. Two arenas: the device reads one while set_program
    // stages into the other; d_graph_ is the header that names the live one.
    tapid::graph::GraphProgram*       d_graph_{nullptr};
    tapid::graph::GroupNodeTemplate*  d_graph_group_nodes_[2]{nullptr, nullptr};
    tapid::graph::ListGroupTemplate*  d_graph_groups_[2]{nullptr, nullptr};
    uint32_t                          graph_live_slot_{1};   // next stage = ^1 = 0
    // Set by StageGraphProgram, consumed by CommitGraphProgram. graph_staged_
    // false means "nothing to publish"; the header is not touched. Kept as the
    // header's fields rather than the header itself: GraphProgram is only
    // forward-declared here, and this file is included where it stays that way.
    uint32_t                          graph_pending_slot_{0};
    uint32_t                          graph_pending_n_group_nodes_{0};
    uint32_t                          graph_pending_n_groups_{0};
    uint32_t                          graph_pending_entry_pc_{0};
    bool                              graph_staged_{false};
    tapid::graph::NodeRuntime*        d_node_rt_{nullptr};
    tapid::graph::DynamicGraphInstance* d_dynamic_graphs_{nullptr};
    tapid::graph::DeviceHealth*       d_health_{nullptr};
    tapid::graph::HealthTracker*      d_health_tracker_{nullptr};
    // Host-side feeder active-entry cache: stamped onto admitted terminal-input blocks. Set by
    // HostScheduler::set_program ONLY after all devices ack (IMPLEMENT_step2 §18). INVALID_PC → the
    // non-program (installed PipelineDescriptor) path.
    std::atomic<uint32_t> active_entry_pc_{INVALID_PC};
    HostCommandQueue*   h_hcq_{nullptr};
    HostCommandQueue*   d_hcq_{nullptr};
    BatchContext*       h_batch_ctx_{nullptr};
    BatchContext*       d_batch_ctx_{nullptr};

    // Host memcpy monitor thread
    std::thread   action_thread_;
    cudaStream_t  action_stream_{nullptr};

    // DenseWeight publication path: pinned metadata staging avoids enqueueing
    // async copies from a ~180 KiB stack object. The dedicated non-blocking
    // stream/event work before or after LaunchAll without a device-wide sync.
    cudaStream_t dense_weight_upload_stream_{nullptr};
    cudaEvent_t  dense_weight_upload_done_{nullptr};
    DenseWeightTable* h_dense_weights_staging_{nullptr};
    WeightPool*       h_weight_pool_staging_{nullptr};

    bool PublishDenseWeights(const tapid::WeightPoolPlan& plan, void* arena,
                             uint64_t capacity_bytes, bool take_ownership,
                             std::string& error);

    // Producer-consumer queue for incoming token batches (host → device)
    std::queue<TokenBatchRequest> token_queue_;
    std::array<uint32_t, MAX_EXPERT_ID> queued_per_expert_{};  // under token_queue_mutex_
    struct ExpertDemand { uint32_t expert; uint32_t rows; };
    std::unordered_map<uint64_t, ExpertDemand> expert_demands_; // same mutex
    ExpertReroute expert_reroute_; // installed before MoveIn starts
    std::atomic<bool> has_accepted_input_{false};
    mutable std::mutex            token_queue_mutex_;
    std::condition_variable       token_queue_cv_;
    bool                          feed_stop_{false};
    bool                          move_in_inflight_{false};

    std::thread move_in_thread_;
    std::thread move_out_thread_;

    std::atomic<bool> move_in_running_{false};
    std::atomic<bool> move_out_running_{false};

    std::mutex command_mutex_;
    uint32_t command_sequence_{0};

    ResultStore* result_store_{nullptr};   // non-owning; set by HostScheduler before StartMoveOut
};

#endif
