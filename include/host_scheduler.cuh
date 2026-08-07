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
#include "coordinate_daemons.cuh"
#include "result_store.cuh"
#include "ipc_server.cuh"

namespace tapid { struct DenseWeightSet; }

// CODEX-P1-003 / LONG_RUN_2 §12.3: cold-load state for DenseWeight belongs to
// HostScheduler, not the TapidRuntime facade. Idle -> Loading -> Installed on
// success, or Idle -> Loading -> Poisoned on a CUDA-side failure (host-only
// validation failures can still retry by transitioning back to Idle). A facade
// built against a HostScheduler that has already entered
// Loading/Installed/Poisoned observes the same state, so a new facade cannot
// bypass the cold-load guarantee.
//
// The state machine is the persistent fact; model_load_in_progress_ is the
// transient serialized fact. All host-only validation precedes the gate, then
// one CAS winner owns device mutation + program publish. Empty and non-empty
// manifests use the same gate, so concurrent loads fail without device changes.
enum class DenseLoadState : uint8_t {
    Idle     = 0u,
    Loading  = 1u,
    Installed= 2u,
    Poisoned = 3u,
};

static constexpr DenseLoadState kDenseLoadStateIdle      = DenseLoadState::Idle;
static constexpr DenseLoadState kDenseLoadStateLoading  = DenseLoadState::Loading;
static constexpr DenseLoadState kDenseLoadStateInstalled= DenseLoadState::Installed;
static constexpr DenseLoadState kDenseLoadStatePoisoned = DenseLoadState::Poisoned;

class HostScheduler {
public:
    HostScheduler() = default;
    ~HostScheduler();

    // gpu_ids: n_devices physical GPU indices (1 <= n_devices <= MAX_DEVICES),
    // mapping logical ids 0..n_devices-1 in order (issue #63). The count defines
    // the service's active device pool, immutable for its lifetime. Validation:
    // count in range, ids unique and valid CUDA devices. Returns false (and
    // tears down any partially created prefix) on any failure.
    bool Initialize(const int* gpu_ids, uint32_t n_devices);
    bool Initialize(const std::vector<int>& gpu_ids)
    {
        return Initialize(gpu_ids.data(), (uint32_t)gpu_ids.size());
    }

    // Launch-time realized topology (issue #63): 0 before Initialize succeeds.
    uint32_t active_device_count() const { return active_device_count_; }
    // Logical -> physical GPU id for the active prefix; -1 out of range.
    int physical_gpu_id(uint32_t logical_id) const
    {
        return logical_id < active_device_count_ ? gpu_ids_[logical_id] : -1;
    }
    void LaunchAll();
    void WaitForStop();
    void Shutdown();

    // Scheduler-lifetime model-load gate. TapidRuntime acquires it only after
    // all host-only manifest/program/weight validation has passed, and holds it
    // across optional DenseWeight mutation plus set_program publication. Every
    // manifest participates, including a program-only manifest, so a second
    // facade cannot race an in-flight dense load through the empty-weight path.
    bool TryBeginModelLoad(std::string* error = nullptr);
    void EndModelLoad();

    // Install an adapter-resolved DenseWeight bundle on every selected device.
    // Requires a successful TryBeginModelLoad owned by the caller. Host-only
    // validation failure leaves the persistent state Idle; once device mutation
    // starts, every failure transitions it to Poisoned. Success transitions it
    // to Installed, while the model-load gate remains held until set_program.
    bool InstallDenseWeights(const tapid::DenseWeightSet& set,
                             std::string* error = nullptr);

    // A set_program failure after DenseWeight device mutation must Poison the
    // scheduler before EndModelLoad releases the gate. A program-only publish
    // failure must not call this method because no dense state was mutated.
    void MarkDenseLoadPoisoned();

    // CODEX-P1-003: cold-load state lives on HostScheduler, not the facade.
    // IsDenseLoadInstalled reports whether a dense bundle has been successfully
    // installed on this scheduler; IsDenseLoadPoisoned reports whether a failed
    // install requires a restart before any new attempt. The same HostScheduler
    // shared by every TapidRuntime facade observes the same state.
    bool IsDenseLoadInstalled() const;
    bool IsDenseLoadPoisoned() const;

    bool IsAllStopped() const;

    // Submit a token batch for inference. Copies data, returns immediately.
    // expert_hint routes to an eligible device; ignored if expert has no device mapping.
    // n_rows (issue #28): logical row count of the submitted batch; 0 = legacy
    // full-block shape (EXPERT_DIM_0 rows). Stamped onto token_row_n + TokenId rows.
    void SubmitToken(uint64_t request_id, const float* data,
                     size_t n_elements, uint32_t expert_hint,
                     uint32_t n_rows = 0);

    // Block until request_id result is ready or timeout fires.
    // Returns empty vector on timeout. One-shot: entry removed on success.
    std::vector<float> FetchResult(uint64_t request_id,
                                   std::chrono::milliseconds timeout =
                                       std::chrono::milliseconds(5000));

    // Step 4.5 (issue #29): two-witness fetch — payload + terminal TokenId sidecar.
    // Returns false on timeout. One-shot like FetchResult.
    bool FetchResultWithTokenIds(uint64_t request_id,
                                 std::vector<float>& payload,
                                 std::vector<TokenId>& token_ids,
                                 std::chrono::milliseconds timeout =
                                     std::chrono::milliseconds(5000));

    // Activate self-test mode: generates synthetic SubmitToken calls with
    // TEST_INPUT_VALUE data and auto-incrementing request_ids.
    void StartSelfTest();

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
        std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));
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
    void ResetAgentTrace(int logical_id);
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

    // Route data to shortest-queue eligible device. Called by DataFeeder thread.
    void RouteToDevice(uint64_t request_id, const float* data,
                       size_t n_elements, uint32_t expert_hint, uint32_t n_rows);

    // Fixed-capacity slots; only [0, active_device_count_) are populated.
    // Inactive tail entries stay default/null (issue #63).
    int                          gpu_ids_[MAX_DEVICES]{};
    std::unique_ptr<DeviceAgent> agents_[MAX_DEVICES];
    cudaStream_t                 streams_[MAX_DEVICES]{};
    uint32_t                     active_device_count_{0};

    ExpertRouterMap*             h_router_map_{nullptr};
    cudaStream_t                 memcpy_streams_[MAX_DEVICES]{};

    // Shared result store — all DeviceAgents write here; callers FetchResult from here
    ResultStore                  result_store_;

    // Feeder queue: SubmitToken pushes here; DataFeeder thread drains
    struct FeedRequest {
        uint64_t          request_id;
        std::vector<float> data;
        uint32_t          expert_hint;
        uint32_t          n_rows;      // issue #28: 0 = legacy full-block shape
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

    std::thread  feeder_thread_;
    std::thread  self_test_thread_;
    std::atomic<uint64_t> next_auto_id_{0};

    std::unique_ptr<IpcServer> ipc_server_;

    // CODEX-P1-003 / LONG_RUN_2 §12.3.4: scheduler-lifetime DenseWeight load
    // state. Shared by every TapidRuntime facade built against this
    // HostScheduler, so a new facade cannot bypass the cold-load guarantee by
    // carrying its own bool.
    std::atomic<DenseLoadState> dense_load_state_{kDenseLoadStateIdle};
    // Serialized half of the model-load contract. Unlike the persistent dense
    // state, this flag covers both empty and non-empty manifests and is cleared
    // after set_program succeeds/fails. CAS gives fail-fast concurrent reject.
    std::atomic<bool> model_load_in_progress_{false};
};

#endif // HOST_SCHEDULER_CUH
