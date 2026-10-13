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
#include <string>
#include <thread>
#include <vector>

#include "device_agent.cuh"
#include "core/device_side/daemon/coordinate_daemons.cuh"
#include "core/shared/parallel_strategies.cuh"
#include "result_store.cuh"
#include "ipc_server.cuh"
#include "synthetic_expert_pool.cuh"

namespace tapid {
struct HostWeightPoolDesc;
struct WeightPoolDesc;
}

class HostScheduler {
public:
    HostScheduler() = default;
    ~HostScheduler();

    // gpu_ids: n_devices physical GPU indices (1 <= n_devices <= MAX_DEVICES),
    // mapping logical ids 0..n_devices-1 in order (issue #63). The count defines
    // the service's active device pool, immutable for its lifetime. Validation:
    // count in range, ids unique and valid CUDA devices. Returns false (and
    // tears down any partially created prefix) on any failure.
    //
    // synthetic_experts: when true, stand up a SyntheticExpertPool per device
    // and bind it through the same BindExpertPool door a real client uses.
    // DEFAULT FALSE — a production daemon boots with an UNBOUND weight pool and
    // waits for its owner (vLLM, a user PyTorch script, an HF loader) to bind
    // one. Test harnesses and the tapid_test self-test binary pass true.
    // TAPID_SYNTHETIC_EXPERTS=0|1 in the environment overrides this argument.
    bool Initialize(const int* gpu_ids, uint32_t n_devices, bool synthetic_experts = false,
                    uint32_t work_slabs = (uint32_t)N_WORK_SLABS,
                    uint32_t recv_ring_depth = (uint32_t)N_RECV_RING_DEPTH);
    bool Initialize(const std::vector<int>& gpu_ids, bool synthetic_experts = false)
    {
        return Initialize(gpu_ids.data(), (uint32_t)gpu_ids.size(), synthetic_experts);
    }

    // Launch-time realized topology (issue #63): 0 before Initialize succeeds.
    uint32_t active_device_count() const { return active_device_count_; }
    // Issue #187 launch-time pools (realized work-slab / recv-ring-depth counts).
    uint32_t work_slabs() const { return work_slabs_; }
    uint32_t recv_ring_depth() const { return recv_ring_depth_; }
    // Issue #187 load-time parallel plan (default = single card).
    const tapid::ps::ParallelPlan& plan() const { return plan_; }
    // Thread-safe copy for the feeder / fetch paths (set_program writes plan_).
    tapid::ps::ParallelPlan active_plan() const
    {
        std::lock_guard<std::mutex> lk(plan_mu_);
        return plan_;
    }
    // Logical -> physical GPU id for the active prefix; -1 out of range.
    int physical_gpu_id(uint32_t logical_id) const
    {
        return logical_id < active_device_count_ ? gpu_ids_[logical_id] : -1;
    }
    void LaunchAll();
    void WaitForStop();
    void Shutdown();

    // Independent DenseWeight binding; program publication remains load_model's
    // concern. Calls serialize and quiesce admission around metadata publish.
    bool BindDenseWeights(int logical_id, const tapid::WeightPoolDesc& desc,
                          std::chrono::milliseconds timeout,
                          std::string* error = nullptr);
    bool BindDenseWeightsFromHost(int logical_id,
                                  const tapid::HostWeightPoolDesc& desc,
                                  std::chrono::milliseconds timeout,
                                  std::string* error = nullptr);
    bool IsDenseWeightBound(int logical_id) const;
    bool IsWeightBound(int logical_id) const;

    bool IsAllStopped() const;

    // True when EVERY active device can run a submitted batch: a pc-program is
    // installed (set_program) or a non-empty PipelineDescriptor is (set_pipeline).
    // Every device, because RouteToDevice may pick any of them and a batch parked
    // on a device without a plan would never be issued — and would then block the
    // next set_* quiesce (WaitAcceptedInputDrained). Monotone: once true it stays
    // true (neither install can be undone), so callers need no lock around it.
    bool HasExecutionPlan() const;

    // Submit an explicit runtime-active tensor rectangle. The compile-time
    // DataBlock dimensions are allocation caps, never inferred active extents.
    // Invalid shapes are rejected before admission or copying. A submit is also
    // refused (TensorShapeStatus::NoExecutionPlan, nothing queued) while
    // HasExecutionPlan() is false — the batch could never be issued. The check
    // runs AFTER the admission wait, so a submit that races an in-flight
    // set_program / set_pipeline sees its result, and set_* then submit from one
    // thread always succeeds.
    TensorShapeStatus SubmitToken(uint64_t request_id, const float* data,
                                  size_t n_elements, uint32_t rows,
                                  uint32_t cols, uint32_t expert_hint);
    TensorShapeStatus SubmitTokenTyped(uint64_t request_id, const void* data,
                                       size_t n_elements, DType dtype,
                                       uint32_t rows, uint32_t cols,
                                       uint32_t expert_hint);

    // Block until request_id result is ready or timeout fires. The returned
    // payload is tightly packed and always carries its runtime-active shape.
    // One-shot: entry removed on success.
    TensorResult FetchResult(uint64_t request_id,
                             std::chrono::milliseconds timeout =
                                 std::chrono::milliseconds(5000));

    // Step 4.5 (issue #29): two-witness fetch — payload + terminal TokenId sidecar.
    // Returns false on timeout. One-shot like FetchResult.
    bool FetchResultWithTokenIds(uint64_t request_id,
                                 std::vector<float>& payload,
                                 std::vector<TokenId>& token_ids,
                                 uint32_t& rows,
                                 uint32_t& cols,
                                 std::chrono::milliseconds timeout =
                                     std::chrono::milliseconds(5000));

    // Bind an externally-produced expert weight pool on ONE logical device.
    // This is the production ingest door: the client (vLLM, a user PyTorch
    // script, an HF loader) owns the HBM and hands over only {base, ids,
    // offsets, dtype}. offsets are in ELEMENTS, not bytes; every id must be
    // < MAX_EXPERT_ID. A successful bind also rewrites this logical device's
    // column of the shared ExpertRouterMap, so RouteToDevice agrees with the
    // pool that was just installed — including non-contiguous id placements.
    // That reset drops any ExpertShare replica routing this device was hosting,
    // which is the correct reading of "its weight pool was replaced".
    //
    // SAFE WINDOW: call when no work is in flight — before LaunchAll, or on a
    // running daemon that has not been given tokens yet. This quiesces
    // ADMISSION (BlockInputAdmission + WaitAcceptedInputDrained), which does
    // NOT drain already-issued jobs: WaitAcceptedInputDrained ignores B_INUSE
    // blocks and never inspects job queues or scoreboards, while JobDecoder
    // stamps Job.wt[] at issue time. Rebinding under live traffic can therefore
    // mix old and new weight pointers inside one batch. See the follow-up issue
    // on draining in-flight work before a weight swap.
    //
    // Returns false on a bad argument, an out-of-range id, an unknown device,
    // or a drain timeout — in which case nothing was bound.
    bool BindExpertPool(int logical_id, void* base, const uint32_t* ids,
                        const uint32_t* offsets_elems, uint32_t n, DType dtype,
                        bool take_ownership = false,
                        std::chrono::milliseconds timeout =
                            std::chrono::milliseconds(5000));

    // True once every active device has a bound pool.
    bool IsExpertPoolBound() const;

    // C-EP1: bind the MoE expert weight table on one logical device. `table` is
    // a host-side ExpertWeightTable (pointers are borrowed device addresses);
    // the device copy is the authority. Same quiesced safe-window as
    // BindExpertPool. Returns false on bad args / unknown device / drain timeout.
    bool BindExpertWeights(int logical_id, const ExpertWeightTable& table,
                           std::chrono::milliseconds timeout =
                               std::chrono::milliseconds(5000));

    // Issue #188: clear one device's expert table AND its ExpertRouterMap column
    // by binding an all-UNBOUND table. The safe, empty-table clearing door for a
    // redeploy where a device transitions to owning no experts (e.g. an F-only
    // rank after a {dev0} -> EP2 -> AFD reload). Reuses the BindExpertWeights
    // admission-quiesced window; callers must drain issued work first. Returns false on bad args /
    // unknown device / drain timeout.
    bool ClearExpertWeights(int logical_id,
                            std::chrono::milliseconds timeout =
                                std::chrono::milliseconds(5000));

    // Activate self-test mode: generates synthetic SubmitToken calls with
    // TEST_INPUT_VALUE data and auto-incrementing request_ids. Op-agnostic: the
    // caller installs the program or pipeline to run first. Returns false (and
    // starts nothing) when HasExecutionPlan() is false.
    bool StartSelfTest();

    void CheckInputBufferStatus();
    void CheckOutputBufferStatus();
    void CheckTokenQueueStatus();
    void CheckCoordRequestStatus();
    void CheckRouterMapStatus();
    void PrintFinalStatus();

    HostCommandResult set_pipeline(
        const std::vector<StageDirective>& stages,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));

    // Step 2 — install a flat pc-program (built with tapid::PipelineBuilder, or hand-rolled).
    // Host-validates first (fail-fast, no device round-trip), quiesces admission, installs on
    // every device, then publishes the feeder entry_pc ONLY after all devices ack — before
    // resuming admission. Partial failure leaves the previous active program + feeder entry intact.
    HostCommandResult set_program(
        const SetProgramPayload& payload,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(1000),
        const tapid::ps::ParallelPlan& plan = tapid::ps::MakeDefaultPlan());
    HostCommandResult update_directive(
        uint32_t stage_idx,
        const StageDirective& directive,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));

    // Best-effort fan-out to all devices with bounded retry.
    // Returns Ok only if every device acknowledges Ok; returns first non-Ok otherwise.
    // Partial success is possible — some devices may apply the change even if
    // the aggregate return value is non-Ok.
    HostCommandResult update_config(
        ConfigField field,
        uint32_t value,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));
    HostCommandResult enable_coord(
        const EnableCoordPayload& payload,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));
    HostCommandResult disable_coord(
        uint16_t slot,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));
    HostCommandResult update_coord_params(
        const UpdateCoordParamsPayload& payload,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));

    // Step 6 dump_config readback (#56): host-side mirror of the accepted
    // enabled-coordination table. Updated only after all devices ack a coord
    // control command; read under the same host mutex, so a caller that reads
    // after a successful enable/disable/update return observes that write.
    void ReadEnabledCoordSnapshot(EnabledCoordEntry* entries, bool* configured,
                                  uint32_t max_n) const;

    // Read back RuntimeConfig from HBM for a single logical device (test/debug use).
    RuntimeConfig ReadAgentRtCfg(int logical_id) const;

    // Step 4.5 test/debug readback (#30/#31): receiver-owned recv-ring release counter
    // for (receiver=logical_id, sender). Untouched rings stay 0 (T3.3 null-ref assert).
    uint32_t ReadAgentRecvReleased(int logical_id, int sender) const;

    // Step 2 test/debug readbacks (HBM → host; no daemon interaction).
    void ReadAgentProgramMeta(int logical_id, uint32_t* version,
                              uint32_t* entry_pc, uint32_t* n_steps) const;
    uint32_t ReadAgentWorkPoolFree(int logical_id) const;
    // Issue #187 F2: true when every scoreboard on a logical device is idle
    // (in_use == 0), i.e. no issued batch is still being computed there.
    bool AgentScoreboardsIdle(int logical_id) const;
    BufferStatus ReadAgentWorkStatus(int logical_id, uint32_t slab) const;
    struct WorkBlockDebug {
        BufferStatus status;
        uint32_t pc;
        uint64_t request_id;
        int32_t epoch_id;
        uint32_t token_row_n;
        uint32_t bound;
    };
    WorkBlockDebug ReadAgentWorkDebug(int logical_id, uint32_t slab) const;

#ifdef TAPID_TEST_PIPELINE_TRACE
    // Gate-B trace ring readback (test builds only). Returns the record count copied
    // into out (<= max_n); records are ordered by the shared cross-daemon round index.
    uint32_t ReadAgentTrace(int logical_id, IssueTraceRecord* out, uint32_t max_n) const;
    void DebugDumpAgent(int logical_id) { agents_[logical_id]->DebugDump(); }
    void ResetAgentTrace(int logical_id);
#endif
#ifdef TAPID_TEST_CORE_PROFILE
    void ReadAgentCoreProfile(int logical_id, CoreProfile& out) const;
    void ResetAgentCoreProfile(int logical_id, CoreProfileMode mode);
    void FinishAgentCoreProfileWindow(int logical_id);
#endif

#ifdef TAPID_TEST_COORD
    // Test-only (coord-registry E2E): inject one coordination request of the given CoordType
    // (default TestEcho) with a payload cookie on a device, and snapshot a device's
    // CoordRequestQueue / CoordGrantList for status-transition observation.
    void InjectTestCoord(int logical_id, CoordType type = CoordType::TestEcho, uint32_t cookie = 0u);
    void ReadAgentCRQ(int logical_id, CoordRequestQueue& out) const;
    void ReadAgentCGL(int logical_id, CoordGrantList& out) const;
    void TriggerHostSignalProbe(int logical_id, uint32_t signal_id);
    void TriggerHostSignalOrderProbe(int logical_id);
    void SeedLayerTest(int logical_id, const uint32_t pending[COORD_URGENCY_LEVELS]);
    void RunSegmentProbe(int logical_id, uint32_t max_steps, uint32_t target,
                         uint32_t input_ready, bool reset_progress);
    void SetXportDirect(uint32_t val);   // broadcast: arm/disarm test DirectWriteIntent proposal
    void TriggerGranterTest(int logical_id);   // per-layer serving probe
    void TriggerCrqReclaimProbe(int logical_id); // out-of-FIFO-order CRQ reclaim probe
#endif

    // Read back PipelineDescriptor fields (pinned-mapped, host-readable) for a
    // single logical device (test/debug use). PipelineDescriptor is non-copyable
    // (atomic version), so fields are returned via out-params.
    void ReadAgentPipeline(int logical_id, uint32_t* version, uint32_t* n_stages,
                           FuncType* first_func) const;

    // Phase 4.5 — IPC socket service. StartIpcServer binds a Unix Domain Socket
    // and serves SubmitToken/FetchResult/set_pipeline/update_* over it. Call after
    // LaunchAll(); StopIpcServer before Shutdown(). Returns false on bind failure.
    bool StartIpcServer(const std::string& socket_path = "/tmp/tapid.sock");
    void StopIpcServer();
    // True once a client has sent a SHUTDOWN request over the socket.
    bool IpcShutdownRequested() const;

private:
    void EnablePeerAccess();
    void AllocateSharedRouterMap();
    void WireUpCrossDevicePointers();
    void StartActionMonitors();
    void StartFeederThread();    // always started by LaunchAll; drains feeder_queue_
    void BlockInputAdmission();
    void UnblockInputAdmission();
    bool WaitAcceptedInputDrained(std::chrono::steady_clock::time_point deadline);
    std::chrono::milliseconds RemainingUntil(std::chrono::steady_clock::time_point deadline) const;

    // Validate ids, bind the pool on one device, and rewrite that device's
    // ExpertRouterMap column. Shared by Initialize's synthetic path (pre-launch,
    // no quiesce needed) and the public BindExpertPool (which quiesces first).
    bool BindExpertPoolUnquiesced(int logical_id, void* base, const uint32_t* ids,
                                  const uint32_t* offsets_elems, uint32_t n,
                                  DType dtype, bool take_ownership);

    // C-EP1/issue #188: publish the just-bound ExpertWeightTable's local expert
    // set into this device's ExpertRouterMap column. The map is layer-agnostic,
    // so an expert is published only if it is resident across EVERY active layer
    // of the table (a heterogeneous placement would need a layer-aware map). The
    // shared expert (id == MAX_EXPERTS_PER_LAYER) is deliberately NOT published:
    // it has no map slot (MAX_EXPERT_ID == MAX_EXPERTS_PER_LAYER) and resolves
    // via the SHARED_EXPERT_ID self-lane path in ResolveExpertOwner. Other
    // devices' columns are preserved. Call only after a successful table bind.
    void PublishExpertPlacement(int logical_id, const ExpertWeightTable& table);

    // Route data to ONE eligible device (TP broadcasts to the whole group).
    // Consumes the FeedTargets policy: an active mixer group (EP/DP/AFD) is the
    // candidate set — never an F-only expert rank — and SelectMixerOrigin narrows
    // it to a single origin by shortest queue with a round-robin tie-break.
    // Called by the DataFeeder thread.
    void RouteToDevice(uint64_t request_id, const void* data,
                       size_t n_elements, DType dtype, uint32_t rows,
                       uint32_t cols, uint32_t expert_hint);

    // Fixed-capacity slots; only [0, active_device_count_) are populated.
    // Inactive tail entries stay default/null (issue #63).
    int                          gpu_ids_[MAX_DEVICES]{};
    std::unique_ptr<DeviceAgent> agents_[MAX_DEVICES];
    cudaStream_t                 streams_[MAX_DEVICES]{};
    uint32_t                     active_device_count_{0};
    // Issue #187 launch-time pools (realized counts; defaults = N_WORK_SLABS /
    // N_RECV_RING_DEPTH). Threaded into every DeviceAgent + d_config at launch.
    uint32_t                     work_slabs_{(uint32_t)N_WORK_SLABS};
    uint32_t                     recv_ring_depth_{(uint32_t)N_RECV_RING_DEPTH};
    // Issue #187 load-time parallel plan (last successful set_program). Default
    // = single card; swapped by the overloaded set_program / load_model path.
    tapid::ps::ParallelPlan      plan_{tapid::ps::MakeDefaultPlan()};
    mutable std::mutex           plan_mu_;
    uint64_t                     next_feed_seq_{0};   // feeder-thread owned (#187 I3)
    // Round-robin cursor for the single-origin EP/DP/AFD pick (issue #188).
    // Feeder-thread owned; only advanced after SelectMixerOrigin names an origin.
    uint32_t                     feed_origin_cursor_{0};

    ExpertRouterMap*             h_router_map_{nullptr};
    cudaStream_t                 memcpy_streams_[MAX_DEVICES]{};

    // Shared result store — all DeviceAgents write here; callers FetchResult from here
    ResultStore                  result_store_;

    // Feeder queue: SubmitToken pushes here; DataFeeder thread drains
    struct FeedRequest {
        uint64_t          request_id;
        std::vector<uint8_t> data;
        DType                dtype;
        uint32_t          rows;
        uint32_t          cols;
        uint32_t          expert_hint;
    };
    std::queue<FeedRequest>  feeder_queue_;
    std::mutex               feeder_mutex_;
    std::condition_variable  feeder_cv_;
    bool                     feeder_stop_{false};
    bool                     feeder_inflight_{false};
    std::mutex               admission_mutex_;
    std::condition_variable  admission_cv_;
    bool                     input_admission_blocked_{false};

    mutable std::mutex       enabled_coord_mutex_;
    EnabledCoordEntry        enabled_coord_mirror_[MAX_ENABLED_COORDS]{};
    bool                     enabled_coord_configured_[MAX_ENABLED_COORDS]{};

    // Owned only in synthetic mode. In production these stay null and the
    // weight pool belongs to whoever bound it.
    std::unique_ptr<SyntheticExpertPool> synthetic_pools_[MAX_DEVICES];

    std::thread  feeder_thread_;
    std::thread  self_test_thread_;
    std::atomic<uint64_t> next_auto_id_{0};

    std::unique_ptr<IpcServer> ipc_server_;

    std::mutex weight_bind_mutex_;
};

#endif // HOST_SCHEDULER_CUH
