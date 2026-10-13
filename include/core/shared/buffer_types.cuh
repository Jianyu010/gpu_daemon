#ifndef BUFFER_TYPES_CUH
#define BUFFER_TYPES_CUH

#include <cuda/atomic>

#include "config.cuh"
#include "graph_instance.cuh"   // per-ScoreBoard graph instance (ScoreBoard embeds it)

namespace tapid::graph { struct DynamicGraphInstance; }

// ====================================================================
// Element type vocabulary (issue #71). Declared FIRST: StageDirective, Job,
// ExpertMapLocal and the substrate address helpers all take their element size
// from here, so it has to precede every one of them.
// ====================================================================

enum class DType : uint16_t { F32 = 0, F16, BF16, F8E4M3, F8E5M2, I32, U8 };

// Compile-time dimensions describe a DataBlock's allocation. These statuses
// validate the runtime-active rectangle before any host queue or device copy
// observes it. They are also what HostScheduler::SubmitToken[Typed] returns, so
// the one admission refusal that is not about shape rides here too.
enum class TensorShapeStatus : uint8_t {
    Ok = 0,
    NullData,
    ZeroExtent,
    ElementCountMismatch,
    RowCapacityExceeded,
    ColumnCapacityExceeded,
    // Not a shape error: a submit is refused while some active device has no
    // execution plan — no program loaded AND an empty PipelineDescriptor — since
    // nothing could ever issue the batch. Install one with set_program /
    // set_pipeline (facade: load_model) first. ValidateTensorShape never returns it.
    NoExecutionPlan,
};

__host__ inline TensorShapeStatus ValidateTensorShape(
    const void* data, size_t n_elements, uint32_t rows, uint32_t cols)
{
    if (data == nullptr) return TensorShapeStatus::NullData;
    if (rows == 0u || cols == 0u) return TensorShapeStatus::ZeroExtent;
    if ((uint64_t)rows * (uint64_t)cols != (uint64_t)n_elements)
        return TensorShapeStatus::ElementCountMismatch;
    if (rows > (uint32_t)N_ROWS_BUFFER)
        return TensorShapeStatus::RowCapacityExceeded;
    if (cols > (uint32_t)TOKEN_COL_CAP)
        return TensorShapeStatus::ColumnCapacityExceeded;
    return TensorShapeStatus::Ok;
}

// Bytes per element — the ONE place a DType becomes a stride multiplier (issue #71).
// Every byte-scaled address computation in the substrate takes its element size from
// here, so adding a dtype is one line rather than an audit of every pointer expression.
__host__ __device__ inline constexpr uint32_t DTypeBytes(DType d)
{
    return (d == DType::F32 || d == DType::I32)                      ? 4u
         : (d == DType::F16 || d == DType::BF16)                     ? 2u
                                                                     : 1u;  // F8E4M3/F8E5M2/U8
}

// ====================================================================
// Kernel dispatch enums
// Defined here so Job, TokenInBuffer, and TokenOutBuffer can carry them
// without introducing a circular include through func_registry.cuh.
// ====================================================================

// Opaque worker-op id: 0–63 are reserved for common ops and test fixtures;
// 64+ are the model-op range. Named ids belong to their authors, not core.
// Storage stays uint8_t; the MAX_WORKER_OP registry capacity is unchanged.
enum class FuncType : uint8_t {};

// A stage's logical output shape.  During the group-graph transition this is
// carried by KernelDescriptor; the final ABI stores it in StageDirective's
// former directive byte.
enum class StageShape : uint8_t {
    Uniform = 0,
    RowReduce = 1,
    Sequence = 2,
};

enum class StageDependency : uint8_t {
    TileLocal,
    RowStripe,
    FullBarrier,
};

struct GemmParams {
    uint32_t tile_m;
    uint32_t tile_n;
    uint32_t tile_k;
    uint32_t split_k;
};

struct NormParams {
    uint32_t vector_width;
    float epsilon;
    uint32_t reserved0;
    uint32_t reserved1;
};

struct ActParams {
    float alpha;
    float beta;
    uint32_t reserved0;
    uint32_t reserved1;
};

struct CommParams {
    uint32_t dst_device;
    uint32_t src_stage;
    uint32_t n_expected;
    uint32_t flags;
};

struct WeightRoleParams {
    uint32_t reserved[3];
    uint32_t weight_roles;
};

// Model-specific ops can carry encoded metadata and DenseWeight roles in the
// fixed 16-byte KernelParams ABI. The first word's high bit marks metadata
// rather than a tile_m row override; weight_roles remains the shared final word
// consumed by the DenseWeight issuer.
static constexpr uint32_t KERNEL_PARAM_METADATA_FLAG = 0x80000000u;
struct ExtendedGemmParams {
    uint32_t metadata;
    uint32_t tile_n;
    uint32_t tile_k;
    uint32_t weight_roles;
};

union KernelParams {
    GemmParams gemm;
    NormParams norm;
    ActParams act;
    CommParams comm;
    ExtendedGemmParams extended;
    // Explicit name for the final ABI word when a stage carries packed
    // DenseWeight roles.  It intentionally aliases the reserved final word of
    // every parameter view; producers and consumers must use this name rather
    // than pretending the word is split_k, norm.reserved1, or comm.flags.
    WeightRoleParams weights;
    uint32_t raw[4];
};

static_assert(offsetof(WeightRoleParams, weight_roles) + sizeof(uint32_t) ==
                  sizeof(WeightRoleParams),
              "weight_roles must remain the final KernelParams ABI word");
static_assert(sizeof(ExtendedGemmParams) == sizeof(KernelParams),
              "extended params must preserve the frozen KernelParams ABI");
static_assert(offsetof(GemmParams, split_k) == offsetof(NormParams, reserved1) &&
                  offsetof(ActParams, reserved1) == offsetof(NormParams, reserved1) &&
                  offsetof(CommParams, flags) == offsetof(NormParams, reserved1) &&
                  offsetof(ExtendedGemmParams, weight_roles) ==
                      offsetof(NormParams, reserved1),
              "packed weight roles require every KernelParams view to share its final word");

struct StageDirective {
    FuncType func;
    StageShape shape;
    StageDependency dep;
    // Activation dtype for this stage, as a DType code (issue #71). Rides the byte that was
    // `reserved0`, so sizeof(StageDirective) stays 20, the SOP/D8 size asserts hold, and the
    // UDS wire format is untouched -- python/tapid/protocol.py already packs this position
    // (as `_reserved`) and sends 0, which is DType::F32. Old senders therefore keep working.
    //
    // ONE code covers both the stage's input and its output: a stage reads and writes its
    // activations at the same width. Weight dtype is separate and comes from the weight pool
    // (ExpertMapLocal.dtype) -- BF16 weights with FP32 activations is the normal pairing.
    uint8_t dtype_code;
    KernelParams params;
};

// During the graph transition the former directive byte is interpreted as a
// shape only by the new group builder. Keeping these helpers (instead of a C++
// union alias) preserves constexpr aggregate initialization in existing SOPs.
__host__ __device__ inline StageShape StageDirectiveShape(
    const StageDirective& stage)
{
    return stage.shape;
}

__host__ __device__ inline void SetStageDirectiveShape(
    StageDirective& stage, StageShape shape)
{
    stage.shape = shape;
}

__host__ __device__ inline DType StageDType(const StageDirective& s)
{
    return (s.dtype_code <= (uint8_t)DType::U8) ? (DType)s.dtype_code : DType::F32;
}

static_assert(sizeof(StageDirective) == 20,
              "StageDirective size is part of the fixed host-command payload ABI");

struct PipelineDescriptor {
    cuda::atomic<uint32_t, cuda::thread_scope_system> version{0};
    uint32_t n_stages{0};
    StageDirective stages[MAX_PIPELINE_STAGES]{};
};

// ====================================================================
// Phase 5a · Step 2 — Pipeline (flat pc-program). DESIGN_step2_pipeline.md §4.
//
// Generalizes the single linear PipelineDescriptor into a flat, pc-indexed
// program of per-step node-kinds. The per-step "how" moves to SOP (Step 3).
// node_kind = recurring kind (= one SOP); pc = position in the flat program.
// ====================================================================

// Opaque pipeline node kind = SOP key (the old "BlockClass"). Named ids belong
// to each SOP registrar, not core: builtin registrars keep their ids local,
// tests share fixture-only names, and model kinds live in model contracts. A
// kind is valid exactly when a SOP is registered for it. No daemon branches on
// any id.
// Storage stays uint16_t; MAX_BLOCK_CLASS bounds the registry.
enum class BlockClass : uint16_t {};

// Step.flags bits (bit0/bit1 active in Step 2; rest reserved for 5b predicate-ref etc.).
static const uint8_t STEP_FLAG_TERMINAL      = 0x1u;  // produced block is not re-queued into the program
static const uint8_t STEP_FLAG_TERMINAL_META = 0x2u;  // sink claimed from the host-output (pinned-DRAM) pool
// Step 4.5 (issue #35, pull-forward #1): this step's SOP is a device-leaving boundary.
// Known at model registration (deployment strategy fixes the boundary); the Mode-P
// detector keys on it — admit the next batch at the leaving boundary, never at return.
static const uint8_t STEP_FLAG_DEVICE_BOUNDARY = 0x4u;

struct Step {
    BlockClass node_kind;   // SOP key (= old BlockClass / pipeline node kind)
    uint16_t   layer_idx;   // weight binding (WeightRef.layer_idx); ≤65535 layers
    uint32_t   next_pc;     // successor index; default pc+1; non-linear branches allowed
    uint8_t    flags;       // STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META; rest reserved
    // Direction 1 (#111): per-step layer offset inside a REPEAT body so a multi-layer
    // fold unit spans distinct layer_idx. Unroll stamps base + r*stride + layer_delta.
    uint8_t    layer_delta;
    uint8_t    _rsvd[2];    // explicit pad → no implicit padding; documents the 12-byte ABI
};
// node_kind(2)+layer_idx(2)+next_pc(4)+flags(1)+layer_delta(1)+pad(2) = 12. BlockClass is uint16_t (NOT 1B);
// do not #pragma pack — packing to 9 would misalign next_pc (bad for GPU loads). DESIGN_step2 §4.
static_assert(sizeof(Step) == 12, "Step is the fixed pc-program ABI (12 bytes)");

struct PipelineProgram {
    cuda::atomic<uint32_t, cuda::thread_scope_system> version{0};  // SAME seqlock as PipelineDescriptor
    uint32_t entry_pc{INVALID_PC};       // feeder stamps newly admitted terminal-input blocks with this
    uint32_t n_steps{0};
    Step     steps[MAX_PROGRAM_STEPS]{}; // flat, pc-indexed; unrolled from the section list at load
    uint32_t reserve_peak[MAX_PROGRAM_STEPS]{}; // suffix-max work-slab demand per pc (Step 2 stub computes it)
};

enum class SchedMode : uint8_t { T = 0, L = 1, P = 2 };   // T=throughput(default), L=latency, P=pipelined(5b)

// ====================================================================
// Phase 5a · Step 3 — SOP descriptor (DESIGN_step3_sop.md §2).
//
// The SOP is the DATA half (D3.1): a POD descriptor the SopFor registry
// stores. Each stage's StageShape selects separately registered compiled
// plan/decode code; fetch/fanout remain movement topology only.
// ====================================================================

// FetchRule — fan-in topology (cardinality × selection), KEY-GENERIC.
enum class FetchRule : uint8_t {
    Single = 0,             // claim 1 source block
    GatherByKeyWindow = 1,  // window-scan N sources by key (5b body; declaration tag in 5a)
};

// FanoutRule — fan-out LOCALITY CLASS only (selects the wrapper out_mode, Step 4).
// Transport (P2P/RDMA/UB) is never in the SOP or JobIssuer (§9 fan-out tiering).
enum class FanoutRule : uint8_t {
    SingleSink = 0,     // 1 dst (local or single-remote) → WriteLocal/WriteRemote
    BulkByDevice = 1,   // remote: ≤MAX_DEVICES bulk sends into pre-claimed reception blocks (5b body)
    LocalScatter = 2,   // local: per-row scatter into per-key slabs (5b body)
};

// WeightSource — which weight ROLE the stages bind → (region, indexing). Base-pointer
// selection only; per-op count/offsets are the Step-4 KernelDescriptor (§5).
enum class WeightSource : uint8_t { None = 0, RoutedExpert = 1, SharedExpert = 2, DenseWeight = 3 };

// JobHandlerMode — executor axis (D3.7): worker dispatch vs host-initiated DMA.
// RESERVED in 5a (WORKER only); the HOST branch + isolated host-action queue land in 5b.
enum class JobHandlerMode : uint8_t { WORKER = 0, HOST = 1 };

// OutputPcPolicy — how the produced carrier's pc is stamped (Step 2 §5.4 hook).
enum class OutputPcPolicy : uint8_t {
    DefaultNext = 0,        // pc_out = program[src.pc].next_pc (normal advance)
    RecirculateCurrent = 1, // pc_out = src.pc on a fresh retry/regroup carrier (Reduction SOP, 5b)
};

// Recombine rule (Combine-like SOPs; 5b wires first clients). Reserved-inert in 5a.
enum class CombineKeyRule : uint8_t { SeqKey = 0, TileKey = 1 };
enum class CombineOp      : uint8_t { Sum = 0, WeightedSum = 1, SliceAssembleThenSum = 2 };
enum class EmitRule       : uint8_t {
    EmitForwardBlock = 0,   // whole-window fire: counters==K over whole blocks (5a default)
    EmitPerSequence  = 1,   // Step 4.5 #34: ReadyEmitSelector — consume-on-arrival window sink,
                            //   per-sequence cohort emit (ContribCount + TokenId.seq_rows gates)
};

struct CombineRule {
    CombineKeyRule key_rule;
    CombineOp      op;
    EmitRule       emit;            // realized by ReadyEmitSelector (mechanism deferred, D3.6)
    uint8_t        _pad;
    uint16_t       expected_static; // 0 = derive from BatchContext / routing metadata / TP config
    uint16_t       _pad2;
};

struct SOP {
    uint16_t n_stages;
    // block-set (STATIC compute structure) — indexed from the batch's pre-reserved
    // ReservedSet at issue (Step-2 §5.7.1 / D2.28), never a fresh mid-pipeline global claim.
    //
    // n_pingpong is NO LONGER the authority for anything. The interval colouring
    // decides how many interior buffers a node needs (SopChainScratchSlabs
    // below is the same number, derived from the SOP), the load-time demand is
    // computed from that, and the issuer binds by colour. Registration now
    // checks that a SOP's declaration AGREES with the derivation, so the field
    // is a documented redundancy rather than an input.
    uint8_t  n_pingpong;    // transient scratch ring depth (work-pool claim lifetime)
    // n_pinned counts WORK-POOL blocks with SOP-duration claim lifetime (held source /
    // residual, BlockRole::Pinned). NOT terminal-pool related, NOT pinned host memory
    // (DESIGN_step3 §6 naming clarification). RESERVED in the 5a slice (must be 0).
    uint8_t  n_pinned;
    FetchRule      fetch;
    FanoutRule     fanout;
    WeightSource   weight_src;
    JobHandlerMode handler;
    OutputPcPolicy out_pc;
    uint8_t  has_combine;   // 0 = combine_rule unused (non-Recombine SOP)
    uint16_t _pad;
    CombineRule combine_rule;
    StageDirective stage[MAX_PIPELINE_STAGES];  // op (FuncType) + dep + KernelParams per stage
};

static_assert(sizeof(SOP) == 12 + sizeof(CombineRule) + MAX_PIPELINE_STAGES * sizeof(StageDirective),
              "SOP is a POD host-loadable descriptor (D3.1); no hidden padding drift");

// Lookup result: a missing registry entry must be distinguishable from a valid SOP at any id
// (including id 0, the zero-initialized BlockClass{}).
struct SopLookup {
    const SOP* sop;
    bool available;
};

#ifdef TAPID_TEST_PIPELINE_TRACE
// Step 2 Gate-B trace instrumentation (IMPLEMENT_step2 §25). NOT a production API — the ring,
// the DeviceConfig field, and every write site compile out unless TAPID_TEST_PIPELINE_TRACE is
// defined (the pipeline-test target builds all sources single-shot with the flag).
enum class TraceEvent : uint8_t {
    Issue = 0,          // JobIssuer selected a B_READY frontier and issued a SOP
    BudgetAdmit,        // term_in admission decremented the free counter
    BudgetShrink,       // suffix drop returned capacity while the ReservedSet stayed bound
    BudgetRelease,      // terminal/error released the bound ReservedSet
    ReservedSetClaim,   // bound ReservedSet was claimed at admission
    ReservedSetDrop,    // one or more reserved slabs entered B_DROPPED/final release
    // Step 4.5 boundary/lineage events (issue #32). src_device/dst_device carry the hop;
    // batch_id carries the traveling label (request_id == TokenId.seq_id today).
    BoundaryLeave,      // sender SBW published a remote reception block (per destination)
    BoundaryArrive,     // receiver JobIssuer claimed a landed reception block as a source
    Terminal,           // SBW published a terminal output (RemoteTerminal when the batch landed here)
    IssueFail,          // debug: an issue attempt released its claims and will retry
    ParkPublish,        // debug: SBW park/flip published a block (sink_dblock, pc_out = its pc)
    ReadyEmit,           // #34: per-sequence cohort emitted from a combine window
                        //   (batch_id = seq_id, source_dblock = window sink, sink_dblock = emit block)
    // Issue #122 latency probes (test-only, no behaviour change):
    // StampComplete — JobIssuer thread 0 finished the parallel stamp loop for one
    //   stage's tiles. Bounds the JobIssuer-side serial work + stamp phase.
    // SbwDetect    — historical: the retired ScoreBoardWatcher had just detected
    //   completion for one scoreboard. The id is kept so old traces still decode;
    //   nothing emits it since cleanup moved onto the completing worker (S6).
    // StampStart   — JobIssuer thread 0 finished the pre-stamp phase (plan/decode/
    //   validate per stage) and is about to enter the parallel stamp loop. Splits
    //   Issue->StampComplete into pre-stamp planning vs. actual enqueue work.
    StampComplete,
    SbwDetect,
    StampStart,
    // Issue #172 PR1: per-scoreboard-epoch worker markers, emitted once by the
    // completing worker CTA. clock_ns carries the STORED first/last worker event
    // timestamp (from CoreScoreboardProfile), not the emit-site clock, so the
    // record sits in the same globaltimer domain as StampComplete/ParkPublish.
    FirstJobStart,
    LastJobEnd,
    WorkerBodyBegin = 32, // opt-in real per-CTA OP intervals; see workers.cu
    WorkerBodyEnd = 33,
};

struct IssueTraceRecord {
    uint32_t round;          // monotonic cross-daemon trace counter
    TraceEvent event;        // issue vs budget/ledger transition
    uint8_t  source_pool;    // source pool for Issue; 0xFF if not applicable
    uint8_t  sink_pool;      // sink pool for Issue; proves current-step meta-pool selection
    uint8_t  reserved_n;     // current ReservedSet bound after this event
    uint16_t node_kind;      // Step 3 (inherited Gate-C debt): program[pc].node_kind at Issue; 0xFFFF n/a
    uint16_t layer_idx;      // Step 3: program[pc].layer_idx at Issue; 0xFFFF n/a
    uint32_t source_dblock;  // claimed source block id, or 0xFFFFFFFF
    uint32_t sink_dblock;    // claimed sink block id, or 0xFFFFFFFF
    uint32_t pc;             // source pc / budget owner pc
    uint32_t pc_out;         // stamped successor pc, or INVALID_PC
    uint32_t batch_id;       // batch correlation (from request_id / token_id.seq_id)
    uint32_t reserve_peak;   // suffix-max peak charged/released for this batch/frontier
    uint32_t free_before;    // work-pool free counter before budget event; 0xFFFFFFFF for pure Issue
    uint32_t free_after;     // work-pool free counter after budget event; 0xFFFFFFFF for pure Issue
    // Step 4.5 lineage fields (issue #32): valid on Boundary*/Terminal events; 0xFF otherwise.
    uint8_t  src_device;     // hop source (logical id)
    uint8_t  dst_device;     // hop destination (logical id)
    uint8_t  _lin_pad[2];
    // Issue #122 latency probe: device-global monotonic timestamp captured at the
    // emit site via %globaltimer PTX (one clock domain across all SMs, so a
    // JobIssuer StampComplete and the SBW ParkPublish that follows are directly
    // comparable). Test-only field; production builds compiled without
    // TAPID_TEST_PIPELINE_TRACE do not carry this struct at all.
    uint64_t clock_ns;
    // Per-SM cycle counter captured at the emit site via clock64(). Each CTA
    // runs on one SM; clock64 only advances while THAT CTA's threads are
    // actually executing. So clock64_delta / clock_ns_delta tells us what
    // fraction of wall time the CTA was scheduled vs. descheduled by the GPU's
    // CTA scheduler. 0 for events emitted from host-side trace dumps.
    uint64_t sm_clock;
};

#ifdef TAPID_TEST_WORKER_TIMELINE
static const uint32_t N_TRACE = 65536;
#else
static const uint32_t N_TRACE = 4096;
#endif

// One shared ring; JobIssuer and SBW both append, so the round index is one atomic across
// both daemons (a per-daemon home could not give a single monotonic order).
struct IssueTraceRing {
    IssueTraceRecord recs[N_TRACE];
    cuda::atomic<uint32_t, cuda::thread_scope_device> idx{0};
};
#endif  // TAPID_TEST_PIPELINE_TRACE

// HBM-resident runtime parameters. GPU code reads; host writes via UPDATE_CONFIG command.
struct RuntimeConfig {
    uint32_t hotspot_sb_threshold;        // default: HOTSPOT_SB_THRESHOLD
    uint32_t nanosleep_poll_delay_ns;     // default: NANOSLEEP_POLL_DELAY_NS
    uint32_t nanosleep_slot_wait_ns;      // default: NANOSLEEP_SLOT_WAIT_NS
    // Issue #130 idle-poll backoff ceiling. Set equal to (or below) nanosleep_poll_delay_ns
    // to disable backoff and restore the flat-poll behaviour -- that is the A/B control,
    // and UPDATE_CONFIG can flip it without a rebuild. The growth factor stays compile-time
    // (NANOSLEEP_POLL_GROWTH): the ceiling is what an experiment needs to move.
    uint32_t nanosleep_poll_max_ns;       // default: NANOSLEEP_POLL_MAX_NS
    uint32_t provider_idle_retract_iters; // default: PROVIDER_IDLE_RETRACT_ITERS
    uint32_t omni_retry_limit;            // default: OMNI_RETRY_LIMIT
    SchedMode sched_mode;                 // Step 2: T (default) / L / P; runtime-switchable via UpdateConfig
    uint32_t coord_daemon_pass_max_steps; // Step 5 test/debug: cap per selected coord pass; 0 = default
    uint32_t coord_grant_audit_budget;    // D5.11: Grant-daemon audit-scan slots per pass; 0 = full pool
    uint32_t coord_request_audit_budget;  // D5.11: Request-daemon audit-scan slots per pass; 0 = full pool
#ifdef TAPID_TEST_COORD
    // Test-only: host writes 1 to ask the CoordRequester to post one request.
    // The requester resets it to 0 after posting. Compiled out of production builds.
    uint32_t test_coord_inject;
    // Which CoordType the next inject posts (default TestEcho). Lets one binary drive
    // TestEcho / OneShotEcho / LayerEcho probes over the same generic post path.
    uint32_t test_coord_inject_type;
    // Deterministic payload cookie carried into the posted request's user[0], echoed back
    // by a OneShot finalize so the test can prove publish-before-reclaim ordering.
    uint32_t test_coord_cookie;
    // OneShot finalize publish marker (written on the provider before the slot is reclaimed):
    //   [0] = echoed cookie, [1] = provider_device_id + 1 (0 = unpublished / publish flag),
    //   [2] = expert_id, [3] = reclaim count (monotone).
    uint32_t test_coord_marker[4];
    // Host-signal substrate probe (Case host-signal-and-aba): host writes test_hs_signal_id then
    // flips test_hs_go=1; a coordination daemon emits that signal via EmitHostSignal, polls
    // HostSignalDone, tries a stale-generation ref, and writes results back (result_ready=1 last).
    uint32_t test_hs_go;            // 1 = run one probe pass; device resets to 0
    uint32_t test_hs_signal_id;     // SignalId to emit
    uint32_t test_hs_emit_ok;       // 1 = EmitHostSignal returned a valid ref
    uint32_t test_hs_done;          // 1 = HostSignalDone(ref) observed true (registered path)
    uint32_t test_hs_stale_done;    // 1 = a stale-generation ref falsely read done (must stay 0)
    uint32_t test_hs_rearm;         // count of self-rearm poll yields while the signal was pending
    uint32_t test_hs_result_ready;  // 1 = probe pass complete (host waits on this)
    // Layer-arbitration probe (Case layer-arbitration): host seeds per-layer pending work; the
    // Trigger daemon scans g_coord_trigger_control.enabled_by_layer in layer order under the
    // coord_daemon_pass_max_steps budget and posts one request per fire, recording the layer of
    // each post so the test can assert higher-priority layers are selected first.
    uint32_t test_layer_pending[COORD_URGENCY_LEVELS];  // remaining posts to generate per layer
    uint32_t test_layer_post_order[16];                 // layer of each posted request, in order
    uint32_t test_layer_post_n;                         // total posts recorded
    // Segment-policy burst probe (Case segment-stop-and-unready-rearm): drives one burst over a
    // synthetic record's state (test_seg_progress) using a real CoordSegmentPolicy built from
    // these fields, and reports which stop condition fired.
    uint32_t test_seg_go;           // 1 = run one burst; device resets to 0
    uint32_t test_seg_max_steps;    // CoordSegmentPolicy.max_steps (budget)
    uint32_t test_seg_target;       // CoordSegmentStop.cr_target (target state index)
    uint32_t test_seg_input_ready;  // 0 = external input unready (models the host done-flag, D5.11)
    uint32_t test_seg_progress;     // synthetic record state; persists across bursts (resume test)
    uint32_t test_seg_stop_reason;  // 0 none, 1 target, 2 budget, 3 unready
    uint32_t test_seg_rearm;        // incremented on an unready-input exit (self re-arm)
    uint32_t test_seg_result_ready; // 1 = burst complete (host waits on this)
    // Transport-intent probe (propose_transport / DirectWriteIntent). When set, test protocols
    // propose DirectWriteIntent; the Grant daemon then transports via FencedPeerStore (device P2P +
    // system fence) instead of the host-signal DMA, and increments the direct-transport counter.
    uint32_t test_xport_direct;        // 1 = test protocols propose DirectWriteIntent
    uint32_t test_xport_direct_count;  // device increments when the DirectWrite path runs
    // Granter-urgency probe: host writes 1 to post three LayerEcho requests in REVERSE priority
    // order (slot order = layer 2,1,0) in one pass, so slot order contradicts layer priority. The
    // provider's per-layer seeker must still claim layer 0 first — proving serving-side priority.
    uint32_t test_granter_go;
    uint32_t test_granter_claim_order[COORD_URGENCY_LEVELS];
    uint32_t test_granter_claim_n;
    uint32_t test_granter_claim_ready;  // published last, after a system fence
    // Request-queue FIFO-reclaim probe: create two CR slots and clean the younger one first.
    // The younger cleanup may mark its slot EMPTY, but must not advance head/count past the
    // still-live older slot. Cleaning the older slot then reclaims the contiguous EMPTY run.
    uint32_t test_crq_reclaim_go;
    uint32_t test_crq_reclaim_result_ready;
    uint32_t test_crq_reclaim_setup_ok;
    uint32_t test_crq_reclaim_count0;
    uint32_t test_crq_reclaim_head_adv_young;
    uint32_t test_crq_reclaim_count_after_young;
    uint32_t test_crq_reclaim_head_adv_old;
    uint32_t test_crq_reclaim_count_after_old;
    // Host-signal FIFO-reclaim order probe (Case host-signal-order-reclaim): emit TWO cells on the
    // same local HMQ, wait both done, then reclaim OUT of ring order (younger cell first). Proves
    // ReclaimHostSignal advances head only over the contiguous consumed run — reclaiming the younger
    // cell must NOT advance head (older still pending), so the emit capacity guard (count==tail-head)
    // keeps the older slot reserved. A bare per-completion head++ would free it early and let a later
    // emit wrap/reuse it (generation bump -> owner HostSignalDone hang). Device reports deltas.
    uint32_t test_hso_go;                 // 1 = run one order-probe pass; device resets to 0
    uint32_t test_hso_emit_ok;            // 1 = both emits returned valid refs
    uint32_t test_hso_both_done;          // 1 = both cells observed done
    uint32_t test_hso_count0;             // count with both outstanding (expect 2)
    uint32_t test_hso_head_adv_young;     // head advance after reclaiming the YOUNGER cell (expect 0)
    uint32_t test_hso_count_after_young;  // count after younger reclaim (expect 2 — older still held)
    uint32_t test_hso_head_adv_old;       // head advance after reclaiming the OLDER cell (expect 2)
    uint32_t test_hso_count_after_old;    // count after both reclaimed (expect 0)
    uint32_t test_hso_reuse_ok;           // 1 = a third emit after both reclaims got a fresh ref+done
    uint32_t test_hso_result_ready;       // 1 = probe pass complete (host waits on this)
    // D5.11 baton counters (Case baton-readiness): the Grant daemon increments these when it
    // consumes a generation-valid forward / revoke baton, proving producers (incl. cross-device
    // requesters) hand off readiness rather than the daemon re-deriving it by scan alone.
    uint32_t test_baton_ready_consumed;
    uint32_t test_baton_revoke_consumed;
    uint32_t test_request_baton_consumed;
    uint32_t test_xport_large_bytes;
    uint32_t test_xport_large_mismatches;
#endif
};

// Segment-burst stop reasons (Case segment-stop-and-unready-rearm).
static constexpr uint32_t COORD_SEG_STOP_NONE   = 0u;
static constexpr uint32_t COORD_SEG_STOP_TARGET = 1u;
static constexpr uint32_t COORD_SEG_STOP_BUDGET = 2u;
static constexpr uint32_t COORD_SEG_STOP_UNREADY = 3u;

#ifdef TAPID_TEST_COORD
// Test-only sentinel expert id for TestEcho coordination requests. A valid router-map
// index that no real workload routes to during the coord-registry test (no tokens submitted).
static constexpr uint32_t TEST_ECHO_EXPERT_ID = MAX_EXPERT_ID - 1u;
static constexpr uint32_t TEST_GRANTER_COOKIE = 0x4752414Eu;  // "GRAN"
#endif

enum class ConfigField : uint32_t {
    HotspotSbThreshold      = 0,
    NanosleepPollDelayNs    = 1,
    NanosleepSlotWaitNs     = 2,
    ProviderIdleRetractIters = 3,
    OmniRetryLimit          = 4,
    SchedMode               = 5,   // Step 2: select RuntimeConfig.sched_mode (value ∈ {0=T,1=L,2=P})
    CoordDaemonPassMaxSteps  = 6,
    CoordGrantAuditBudget    = 7,  // D5.11: Grant-daemon audit-scan slice per pass; 0 = full pool
    CoordRequestAuditBudget  = 8,  // D5.11: Request-daemon audit-scan slice per pass; 0 = full pool
    NanosleepPollMaxNs       = 9,  // #130: idle-poll backoff ceiling; <= poll delay disables backoff
};

struct UpdateConfigPayload {
    ConfigField field;
    uint32_t    value;
};

static_assert(sizeof(UpdateConfigPayload) <= CMD_PAYLOAD_BYTES,
              "UPDATE_CONFIG payload must fit in HostCommand payload");

enum class CoordType : uint8_t;
enum class ConditionType : uint8_t;

enum class HostCommandType : uint32_t {
    None = 0,
    SetPipeline = 1,
    UpdateDirective = 2,
    UpdateConfig = 3,
    SetProgram = 4,   // Step 2: install a flat pc-program (folded section list)
    EnableCoord = 5,
    DisableCoord = 6,
    UpdateCoordParams = 7,
#ifdef TAPID_TEST_COORD
    DebugInjectCoord = 8,
#endif
};

enum class HostCommandResult : uint32_t {
    Pending = 0,
    Ok = 1,
    InvalidType = 2,
    InvalidPayload = 3,
    Timeout = 4,
};

struct SetPipelinePayload {
    uint32_t n_stages;
    StageDirective stages[MAX_PIPELINE_STAGES];
};

struct UpdateDirectivePayload {
    uint32_t stage_idx;
    StageDirective directive;
};

enum class CoordUrgencyLayer : uint8_t {
    FaultControl = 0,
    EfficiencyCritical = 1,
    Background = 2,
};

struct EnableCoordPayload {
    uint16_t slot;
    ConditionType condition;
    CoordType raises;
    uint8_t urgency_layer;
    uint16_t param_slot;
};

struct DisableCoordPayload {
    uint16_t slot;
};

struct UpdateCoordParamsPayload {
    uint16_t slot;
    uint16_t param_slot;
    uint32_t value;
};

static_assert(sizeof(EnableCoordPayload) <= CMD_PAYLOAD_BYTES,
              "ENABLE_COORD payload must fit in HostCommand payload");
static_assert(sizeof(DisableCoordPayload) <= CMD_PAYLOAD_BYTES,
              "DISABLE_COORD payload must fit in HostCommand payload");
static_assert(sizeof(UpdateCoordParamsPayload) <= CMD_PAYLOAD_BYTES,
              "UPDATE_COORD_PARAMS payload must fit in HostCommand payload");

static_assert(sizeof(SetPipelinePayload) == 324,
              "D8 expects 4 + 16 * sizeof(StageDirective) bytes");
static_assert(sizeof(SetPipelinePayload) <= CMD_PAYLOAD_BYTES,
              "SET_PIPELINE payload must fit in HostCommand payload");

// Step 2 SetProgram payload — a folded section list (DESIGN_step2 §6.1). A section is either a
// RepeatBlock (tag=1: body × count with per-repeat layer stride) or a FlatTail (tag=2: literal steps).
// ApplySetProgram unrolls the sections into PipelineProgram.steps[] at load.
enum SectionTag : uint8_t { SECTION_REPEAT = 1, SECTION_FLAT = 2 };

struct ProgramSection {
    uint8_t  tag;            // SectionTag
    uint8_t  n_steps;        // active entries in steps[] (≤ MAX_SECTION_STEPS)
    uint16_t base_layer;     // RepeatBlock: layer_idx of repeat 0 (FlatTail: 0)
    uint16_t layer_stride;   // RepeatBlock: per-repeat layer increment (FlatTail: 0)
    uint16_t _pad;
    uint32_t count;          // RepeatBlock: number of repeats (FlatTail: 1)
    Step     steps[MAX_SECTION_STEPS];
};
// header 1+1+2+2+2+4 = 12 (Step is align-4) + MAX_SECTION_STEPS·12 = 396 bytes/section.
static_assert(sizeof(ProgramSection) == 12 + (int)MAX_SECTION_STEPS * 12,
              "ProgramSection ABI (12 header + MAX_SECTION_STEPS·12 steps)");

struct SetProgramPayload {
    uint32_t       entry_pc;
    uint8_t        n_sections;       // ≤ MAX_PROGRAM_SECTIONS
    uint8_t        _pad[3];
    ProgramSection sections[MAX_PROGRAM_SECTIONS];
};
static_assert(sizeof(SetProgramPayload) ==
                  8 + (int)MAX_PROGRAM_SECTIONS * (int)sizeof(ProgramSection),
              "SetProgramPayload = 8 header + MAX_PROGRAM_SECTIONS·ProgramSection");
static_assert(sizeof(SetProgramPayload) <= CMD_PAYLOAD_BYTES,
              "SET_PROGRAM payload must fit in HostCommand payload");

struct HostCommand {
    HostCommandType type{HostCommandType::None};
    uint32_t sequence{0};
    HostCommandResult result{HostCommandResult::Pending};
    uint8_t payload[CMD_PAYLOAD_BYTES]{};

    // D7 ready states: 0 empty/consumed, 1 host-published, 2 device-completed.
    cuda::atomic<uint32_t, cuda::thread_scope_system> ready{0};
};

struct HostCommandQueue {
    HostCommand slots[CMD_QUEUE_DEPTH];
};

enum BufferStatus {
    B_READY, // data ready to be used
    B_INUSE, // read-only access happening to this buffer
    B_FILLING, // write-only access happening to this buffer
    B_STALED, // data used, but not necessarily safe to remove
    B_CLEANED, // buffer zeroed out, safe to write new data in
    B_DROPPED, // suffix-drop handoff; finalized to B_CLEANED after producer completion
    B_ERROR // specifically for output buffer to be cleaned
};

// ====================================================================
// Phase 5a · Step 1 — data substrate (DataBlock)
//
// One DataBlock type replaces TokenInBuffer, TokenOutBuffer, and the ibuf
// scratch ring. Roles (SOURCE/SINK/SCRATCH/PINNED) are assigned per claim
// (Step 3), not baked into the type. See DESIGN_step1_data_substrate.md §2.
// ====================================================================

// BlockClass (pipeline node kind) is defined up with the Step-2 Pipeline types.

// Claim-time role only: Source=read input, Sink=write output, Scratch=temp workspace,
// Pinned=retained input/residual held past normal Source cleanup.
enum class BlockRole : uint8_t { Source, Sink, Scratch, Pinned };

// PoolId — terminal (pinned-mapped-DRAM meta, host I/O) vs work (HBM meta, internal + reception).
// Block ids are per-pool; BlockRef.pool_id selects the pool. (D1.1)
enum PoolId : uint32_t { POOL_TERMINAL = 0, POOL_WORK = 1, N_POOLS = 2 };

struct BlockRef {                    // logical substrate slot; address decoded by substrate (D1.14)
    uint32_t device_id;
    uint32_t pool_id;                // PoolId; block ids are per-pool
    uint32_t dblock_id;
    uint32_t row_id;
    uint32_t slot_epoch;             // protects against stale return to a recycled DataBlock
};

struct ScoreBoard;

enum class ReservedRole : uint8_t {
    Empty  = 0,
    Source = 1,
    Sink   = 2,
    Scratch = 3,
    Spare  = 4,
};

struct ReservedSet {
    BlockRef slab[M_MAX]{};
    uint8_t role[M_MAX]{};
    uint8_t active[M_MAX]{};
    uint8_t n{0};
    uint8_t direction{0};
    uint16_t _pad{0};
    uint32_t reserve_peak{0};
};

// Per-row TRAVELLING physical route sidecar (populated Step 8). `dest` is a generic next-hop/
// destination ref — origin-return (zig-zag) is just one case of forward addressing (D1.2).
struct DestRoute {
    uint64_t batch_id;               // client/correlation key (was per-buffer request_id)
    BlockRef dest;                   // Recombine destination ref: origin device (zig-zag return) or forward device
    uint32_t expert_id;              // receiver-side gather tag / combine grouping key
    uint32_t kv_loc;                 // reserved for decode (5b+); 0 in prefill
};

struct TokenId {                     // per-row logical identity — TRAVELS with the row (disaggregation/AFD; D1.8)
    uint64_t seq_id;                 // globally unique sequence id
    uint32_t pos;                    // position within the sequence (RoPE / mask / reassembly)
    uint32_t seq_rows;               // D1.8 amendment (#34): rows this sequence contributes in THIS
                                     //   submission window — the per-sequence re-gather gate unit
                                     //   (seq ready <=> ready_rows == seq_rows). NOT the logical
                                     //   conversation length (pos serves that axis). Fills the old
                                     //   align-8 pad: sizeof stays 16, arenas/strides unchanged.
};
static_assert(sizeof(TokenId) == 16, "TokenId ABI: seq_rows fills the align-8 pad (D1.8/#34)");

struct ContribCount {                // per-row (per-token) Recombine completion counter (D1.15). NOT a retained
    uint16_t expected;               //   anchor — just a counter: token done <=> arrived == expected.
    uint16_t arrived;                //   (no join_epoch — slot_epoch suffices; no B_RESERVED lifecycle.)
};                                   //   5a owns arena + reset/arrive/ready; 5b sets expected + consumes it.

struct DataBlock {
    void*    matrix;                 // optional local cached pointer; NOT the wire/meta authority
    // Storage dtype of the rows in `matrix` (issue #71). THE BLOCK IS THE AUTHORITY for what
    // it holds; a StageDirective only DECLARES what a stage wants. JobDecoder compares the
    // two and refuses the job when they disagree -- the only thing that can catch a pipeline
    // declared for a width its input was never written at. Zero-init is F32, matching the
    // FP32 arenas the pools are cut from.
    DType    dtype{DType::F32};
    uint32_t pool_id;                // terminal / work pool; matches BlockRef.pool_id
    uint32_t dblock_id;              // descriptor index inside that pool
    uint64_t matrix_offset_bytes;    // offset from the pool's HBM arena base
    uint32_t token_col_cap;          // FIXED physical row stride (allocated width); token_col_n <= this
    uint32_t slot_epoch;             // recycle generation; bumped on Release; BlockRef stale-check target
    int32_t  epoch_id;               // batch/run/debug correlation (NOT recycle safety)
    uint32_t token_row_n;            // current logical rows  — updated at claim/stamp (§5)
    uint32_t token_col_n;            // current logical cols  — updated at claim/stamp (§5)

    BlockClass block_class{BlockClass{}};         // CACHE of program[pc].node_kind (Step 2)
    uint16_t   layer_idx{0};                       // CACHE of program[pc].layer_idx (Step 2)
    uint32_t   pc{INVALID_PC};                      // Step 2 ADVANCEMENT AUTHORITY. Authoritative only once
                                                    //   STAMPED (feeder writes entry_pc; InitOutBuffer writes
                                                    //   pc' on a sink) BEFORE B_READY. Sentinel traps a bad fetch.
    ScoreBoard* bound_sb{nullptr};                  // bound ReservedSet ledger owner; null until pipeline-bound

    uint32_t   expert_id;            // gather key on the receiver (Step 8)
    cuda::atomic<uint32_t, cuda::thread_scope_device> count{0};  // local bump cursor (ExpertGrouped fill; Step 8)
    DestRoute*    dest_route{nullptr};   // per-row TRAVELLING route; into the dest-route arena; nullptr in Legacy
    TokenId*      token_id{nullptr};     // per-row logical identity; into the token-id arena; nullptr in Legacy (D1.8)
    ContribCount* contrib_count{nullptr};// per-row Recombine counter (R2/D1.15); 5a primitive live, 5b owns expected/consumer
    uint8_t*      valid{nullptr};        // per-row OCCUPANCY marker (R3); byte-per-row, NOT packed bits, so static-offset
                                         //   dispatch writers never CAS-contend. Reception-class only; nullptr elsewhere;
                                         //   zero-init at claim; CONSUMED by the GatherGroup regroup (does NOT travel).
                                         //   Reception is the sole SPARSE block class (breaks the dense-prefix invariant);
                                         //   regroup restores density: token_row_n = count = popcount(valid). Inert until 5b.
    // TODO(p5a R4): generic MoveRow(dst,dpos,src,spos) primitive that copies the matrix row + EVERY registered
    //   TRAVELLING sidecar (dest_route/token_id/contrib_count; `valid` excluded — it is the permutation driver)
    //   under ONE index. Enumerate sidecars via a substrate-owned registry so a new sidecar auto-participates
    //   with no WorkerOp edit. See IMPLEMENT_step1 §R4.
    uint32_t   n_rows_meta{0};       // valid length for row-parallel dest_route/token_id/contrib_count(/valid) arrays
    // Block-level routed-carrier header stamped by the router and read by core_ep_dispatch.
    uint32_t   routed_payload_cols{0};
    uint32_t   routed_slot_count{0};

    // Step 4.5 (issues #30/#31): reception-ring ownership. 0xFFFFFFFF = normal work block.
    // Otherwise: this block is a carved recv-ring slot fed by sender device `recv_src_device`;
    // local clean-claim paths skip it; release returns it to the ring (release-counter bump),
    // never to the local work budget. Functions like a terminal block, just on HBM.
    uint32_t   recv_src_device{0xFFFFFFFFu};

    // Step 4.5 (#34): combine-window RETAINED sink (Step-2 §5.9 retained-sink realization).
    // Never enters a batch ledger, never published by SBW, survives across consume/emit
    // firings; owned by the JobIssuer's window bookkeeping until the window closes.
    uint8_t    retained_sink{0u};

    // Client correlation id (FetchResult key); stamped by the feeder, travels the advance.
    // A block carries no op of its own: what runs on it is the program step's SOP, or on
    // the non-program path the installed PipelineDescriptor — never a per-block fallback.
    uint64_t request_id{0};

    // Issue #187 (I3): host-stamped monotone feed sequence of a terminal-input
    // block. Under TP every rank receives the same request with the same
    // feed_seq, and each JobIssuer admits strictly feed_seq == next, so all
    // ranks admit batches in one order. 0 on every non-terminal block.
    uint64_t feed_seq{0};

    cuda::atomic<BufferStatus, cuda::thread_scope_system> status{B_STALED};
};

// ====================================================================
// Phase 5a · Step 1 — substrate ABI reservations.
// These describe the interface shape only; loader/migration/dispatch behavior
// lands in later phases (5.2 loader, coordination migration, Step 7/8 dispatch).
// See DESIGN_step1_data_substrate.md §3e/§3f.
// ====================================================================

// --- Weight substrate (§3e, D1.9) — logical refs over fixed HBM capacity ---
enum class WeightRole : uint16_t {
    Invalid = UINT16_MAX,
};

static_assert((uint32_t)MAX_DENSE_WEIGHT_ROLES <= 0x100u,
              "packed DenseWeight role ids must fit in one byte");
struct Shape  { uint32_t dim[4]; uint32_t rank; };   // up to 4-D tensor extents
struct Stride { uint64_t dim[4]; };                  // element strides (bytes resolved by dtype)

struct WeightRef {
    uint16_t   layer_idx;
    WeightRole role;
    uint16_t   expert_id;     // INVALID for dense tensors
    uint16_t   shard_id;      // 0 in 5a; reserves TP / sharded dense weights
};

static const uint16_t WEIGHT_EXPERT_NONE = 0xFFFFu;
static const uint32_t DENSE_WEIGHT_SLOT_INVALID = 0xFFFFFFFFu;

struct TensorDesc {
    uint64_t offset_bytes;    // from WeightPool base
    uint64_t nbytes;
    DType    dtype;
    Shape    shape;
    Stride   stride;
    uint32_t owner_device;
    uint32_t desc_epoch;
};

struct WeightPool {
    void*    base;
    uint64_t capacity_bytes;
    uint64_t used_bytes;      // bump allocator in v1
    uint32_t desc_epoch;      // catalog epoch; ResolveWeight rejects torn publishes
    uint32_t _pad;
};

struct DenseWeightSlot {
    TensorDesc desc;
    uint8_t    valid;
    uint8_t    _pad[3];
};

// HBM-resident, direct-indexed descriptor table. The host loader publishes the
// table before installing the program; device-side resolution is O(1) and
// never sees checkpoint tensor names.
struct DenseWeightTable {
    DenseWeightSlot slots[MAX_DENSE_WEIGHT_SLOTS];
};

__host__ __device__ inline uint32_t DenseWeightSlotIndex(WeightRef ref)
{
    const uint32_t role = (uint32_t)ref.role;
    if (role >= (uint32_t)MAX_DENSE_WEIGHT_ROLES ||
        ref.expert_id != WEIGHT_EXPERT_NONE || ref.shard_id != 0u) {
        return DENSE_WEIGHT_SLOT_INVALID;
    }
    // Step.layer_idx == 0xFFFF means "n/a".  Do not reinterpret that existing
    // sentinel as a model-global tensor.  V1 exposes only per-layer weights;
    // add a distinct key type when a real global consumer lands.
    const uint32_t layer = (uint32_t)ref.layer_idx;
    if (layer >= (uint32_t)MAX_LAYERS) return DENSE_WEIGHT_SLOT_INVALID;
    return layer * (uint32_t)MAX_DENSE_WEIGHT_ROLES + role;
}

// --- Resource slots (§3e, D1.10) — expert-migration receive space ---
enum class ResourceType  : uint16_t { ExpertWeight, DenseWeightShard, KVBlock };
enum class ResourceState : uint8_t  { Free, Loading, Ready, Retracting, Draining };

struct ResourceSlot {
    ResourceType  type;
    ResourceState state;
    uint32_t  owner_device;
    uint32_t  slot_id;
    uint64_t  offset_bytes;
    uint64_t  capacity_bytes;
    WeightRef bound_weight;   // valid for weight resources
    uint32_t  slot_epoch;
};

// --- Routing/location map (§3f, D1.11) — single-writer bits + per (layer,expert) epoch ---
struct ExpertLocationEntry {
    uint64_t availability_bits;     // device bitset, or index into wider bitset storage
    uint32_t epoch;                 // bumped on publish/retract for this layer/expert
};

struct ExpertLocationMap {
    ExpertLocationEntry entries[MAX_LAYERS * MAX_EXPERTS_PER_LAYER];
};

// Poison value for ExpertMapLocal.ids[] on an UNBOUND pool. Zero-init is NOT
// safe here: a zeroed map matches expert_id 0 and ResolveExpertWeightById hands
// back a head into whatever `matrices` points at. Every id slot must hold this
// until a client binds a real pool through DeviceAgent::BindExpertPool.
static const uint32_t EXPERT_ID_UNBOUND = 0xFFFFFFFFu;

struct ExpertMapLocal {
    float* matrices;
    uint32_t ids[N_LOCAL_EXPERT_PER_DEVICE];
    // ELEMENTS, not bytes -- scaled by DTypeBytes(dtype) at every use (issue #71). The swap
    // map's offsets are BYTES; the two conventions live one function apart in
    // ResolveExpertWeightById, which is why that function hands back void*.
    uint32_t offsets[N_LOCAL_EXPERT_PER_DEVICE];
    // Storage dtype of every matrix in this pool. The HF loader already parses it into
    // TensorDesc.dtype; this is where it reaches the device. Zero-init == F32.
    DType dtype;
};

// ====================================================================
// C-EP1 · ExpertWeightTable (spec §8.5)
//
// The MoE-path replacement for ExpertMapLocal. ExpertMapLocal is single-layer
// (64 slots, no layer dim) and cannot hold a 256-expert + shared placement,
// nor does its per-op layout match the dense GEMM bodies the MoE path reuses.
// ExpertWeightTable keys by (layer, expert) and hands back ABSOLUTE device
// pointers to each expert's two matrices. The +1 slot in local_slot is the
// shared expert (expert id == MAX_EXPERTS_PER_LAYER == 256). Callers hold the
// device allocations; TAPID borrows the pointers (same model as DenseWeight).
// ====================================================================

// Poison value for local_slot[][] on an unbound table. Zero is NOT safe: a
// zeroed table would alias slot 0 and hand back whichever pointers entry[0] holds.
static const uint16_t EXPERT_SLOT_UNBOUND = 0xFFFFu;

struct ExpertWeightEntry {
    uint64_t gate_up;    // absolute device pointer to the packed [gate | up] matrix
    uint64_t down;       // absolute device pointer to the down matrix
    DType    dtype;      // storage dtype of both matrices (BF16 in the 122B loader)
};

struct ExpertWeightTable {
    uint16_t          local_slot[MAX_LAYERS][MAX_EXPERTS_PER_LAYER + 1];
    ExpertWeightEntry entry[MAX_LOCAL_EXPERT_SLOTS];
};
static_assert(MAX_LOCAL_EXPERT_SLOTS < EXPERT_SLOT_UNBOUND,
              "expert table capacity must fit uint16 local_slot without using sentinel");
static_assert(sizeof(ExpertWeightEntry) == 24u,
              "expert table entry ABI size changed; re-evaluate HBM and host copies");

// Bound expert placement, one entry per (layer, expert) the loader wants to
// place on a device. expert_id in [0, MAX_EXPERTS_PER_LAYER]; the value
// MAX_EXPERTS_PER_LAYER is the shared expert.
struct ExpertWeightBinding {
    uint32_t layer;
    uint32_t expert_id;
    uint64_t gate_up;    // absolute device pointer
    uint64_t down;       // absolute device pointer
    DType    dtype;
};

// Host-side bind descriptor: an array of ExpertWeightBinding, one logical id.
struct ExpertWeightPoolDesc {
    const ExpertWeightBinding* bindings;
    uint32_t                   n;
};

// enum ExpertStatusSwap {
//     SE_READY;
//     SE_STALED;
//     SE_MIGRATING;
// };

// struct ExpertMapSwap {
//     float* matrices;
//     uint32_t ids[N_MAX_SWAP_EXPERT] = -1;
//     uint32_t offsets[N_MAX_SWAP_EXPERT] = -1;
//     uint32_t status[N_MAX_SWAP_EXPERT] = SE_STALED;
// };

// Job out_mode — mechanical output-writer selection (Step-4 wrapper tier). Stamped by
// JobDecoder from SOP.fanout; the wrapper picks the transport from the locality tag.
enum class OutMode : uint8_t { WriteLocal = 0, WriteRemote = 1, LocalScatter = 2 };
static const uint16_t JOB_WEIGHT_SWAP_NONE = 0xFFFFu;

struct Job {
    uint32_t job_id;

    // Tile bounds in logical output-matrix coordinates.
    uint32_t output_row_beg;
    uint32_t output_col_beg;
    uint32_t output_row_end;
    uint32_t output_col_end;

    // Fully derived execution layout. Compile-time dimensions are allocation
    // caps only; workers copy these values and never re-derive active strides.
    uint32_t input_stride;
    uint32_t output_stride;
    uint32_t weight_stride;
    uint32_t inner_dim;

    // Strategy-decoded completion and previous-stage dependency keys.
    uint16_t active_cols;
    uint16_t dependency_tile;
    uint16_t completion_row;
    uint16_t completion_col;
    uint16_t dependency_row;
    uint16_t dependency_col;

    FuncType      func_type;       // set by JobIssuer from the stage directive before publish
    uint8_t accumulate;            // 0 = plain store, 1 = atomicAdd (TP/EP cross-worker, Phase 4+)
    uint8_t stage_idx;             // pipeline stage this job belongs to (0 = first stage)
    void*        output;  // matrix head pointer
    ScoreBoard*  sb;      // scoreboard for this job's batch

    // ---- Phase 5a Step 3 — pre-stamped operand ABI (DESIGN_step3 §5, A0 pin-down).
    // JobIssuer's JobDecoder RESOLVES and stamps every knowable pointer; the worker only
    // CONSUMES (address-decode vs mechanical-execute split). in[0] mirrors `input` during
    // the bring-up slice; weights migrate here from worker-side FindExpertById in Step 4.
    // Per-device output refs for BulkByDevice live in batch-scoped ScoreBoard state
    // (reserved recv_blocks[] ABI), NOT here (A0 decision 2026-07-03: keep Job
    // compact, no <=MAX_DEVICES refs per queue slot).
    const void*  in[MAX_JOB_INPUTS];
    const void*  wt[MAX_JOB_WEIGHTS];
    uint8_t n_in;
    uint8_t n_wt;
    OutMode     out_mode;        // from SOP.fanout (WriteLocal in the 5a slice)
    uint8_t transpose_b;         // set by JobDecoder for Qᵀ/Kᵀ-style stages (generic GEMM body reads)
    uint16_t weight_swap_slot;   // JOB_WEIGHT_SWAP_NONE unless stamped weight came from SwapExpertMap
    // Issue #71: operand dtypes, stamped by JobDecoder and copied verbatim into TileCtx.
    // Activation dtypes come from the stage (StageDirective.dtype_code); each weight dtype
    // comes from the pool the corresponding head was resolved out of. Zero-init == F32,
    // which is what a Job built by a pre-dtype path (or a raw-ABI probe) needs.
    DType in_dtype;
    DType wt_dtype[MAX_JOB_WEIGHTS];
    DType out_dtype;
};

// S5c: a Job is no longer stored anywhere. JobIssuer publishes one prototype
// per stage and the worker derives the rest, so this bound is now about how
// much a worker copies per job, not about queue memory.
static_assert(sizeof(Job) <= 128, "Job must stay queue-slot compact (A0 pin-down)");
static_assert(MAX_JOBS_PER_STAGE <= UINT16_MAX,
              "Job dependency_tile must represent every bounded stage job");
static_assert(TOKEN_COL_CAP <= UINT16_MAX,
              "Job active_cols must represent every DataBlock active width");
















struct ScoreBoard {
    int32_t epoch_id;
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_expected{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_published{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_finished{0};
    uint32_t n_stages{0};
    // The per-stage completion bookkeeping this used to carry --
    // stage_tile_done / stage_row_finished / stage_col_finished /
    // stage_jobs_expected / stage_jobs_finished / current_stage /
    // stage_tile_rows / stage_tile_cols -- existed to answer "may this waiting
    // job start". The graph answers that at load time: a list on the frontier
    // is unlocked by construction. Deleting it removes issue #122's ~6144
    // atomic stores per batch from InitScoreboard and 4 atomics per job from
    // MarkJobFinished, plus ~24.8 KiB per ScoreBoard.
    //
    // What survives is NOT the watcher's snapshot: it is the stage directive
    // table the OPERAND path reads. BuildTileCtx takes ctx.params from it
    // (issue #33 body-visible stage words) on every job, and the profile build
    // reads .dep to pick which readiness timestamp to publish. Both want the
    // batch's own directives, and this is the one copy of them a worker can
    // reach from a Job.
    StageDirective stage_directive[MAX_PIPELINE_STAGES]{};
    DataBlock* input;  // to be cleaned when jobs are all finished
    DataBlock* output; // published by CleanupTail on the completing worker
    ReservedSet reserved_set{}; // Step 2: linear work-pool ownership ledger for a bound pipeline
    DataBlock* input_blocks[MAX_GATHER_INPUTS]{}; // Whole-block gather; input is slot 0
    uint8_t n_input_blocks{0};
    DataBlock* recv_blocks[MAX_DEVICES]{};       // BulkByDevice destination table; output is slot 0
    // Step 4.5 (issues #30/#31): logical refs for the destination table so workers build
    // out_refs without dereferencing a remote descriptor (single-shot peer decode rule).
    // Local Tier-1 fanout keeps device_id == self; remote entries carry the peer id.
    BlockRef recv_refs[MAX_DEVICES]{};
    uint32_t n_recv{0};
    // C-EP2: per-destination row counts for BulkByDevice fan-out. A dispatch body
    // writes the exact row count it emitted to destination d via TileCtx::set_dest_rows;
    // CleanupTail then stamps that count onto each destination's token_row_n instead of
    // the uniform final_rows. DEST_ROWS_UNSET marks a destination whose body wrote no
    // count (a non-EP BulkByDevice SOP) — those fall back to final_rows. A real 0 is a
    // valid count (a destination that receives no rows still publishes, G2.3).
    uint32_t dest_rows[MAX_DEVICES]{};
    static constexpr uint32_t DEST_ROWS_UNSET = 0xFFFFFFFFu;
    // C-EP4 per-firing histogram/prefix cursors. One row per logical device,
    // one bucket per routed expert plus shared and SELF. Count/prefix/scatter
    // stages are separated by full barriers, so each body owns one phase.
    uint32_t ep_route_counts[MAX_DEVICES][MAX_EXPERTS_PER_LAYER + 2u]{};
    // Placement can change after count. Scatter must consume the same owner
    // set or its cursors no longer describe the destination reservations.
    uint32_t ep_owner_masks[MAX_EXPERTS_PER_LAYER]{};
    volatile uint32_t active_workers[N_WORKERS_PER_DEVICE]; // bit map for workers working on this job
    cuda::atomic<uint32_t, cuda::thread_scope_device> in_use;

    // Graph-orchestration instance (design §5). The retired per-tile CSR
    // instance (GraphInstance) is gone; the group-realized dynamic graph is the
    // acquisition authority and is embedded by pointer.
    tapid::graph::DynamicGraphInstance* dynamic_graph{nullptr};
};

// dynamic regime for cross-device coordinations

enum SwapExpertStatus {
    SE_EMPTY,
    SE_MIGRATING,
    SE_ACTIVE,
    SE_DRAINING,
    SE_STALE
};

struct SwapExpertSlot {
    uint64_t offset; // slot offset from the head pointer of Swap region
    uint32_t id;
    uint32_t requester_device_id;   // logical id, not physical id
    uint32_t cr_slot_idx;   // back-pointer into the Requester's CoordRequestQueue slot
    cuda::atomic<SwapExpertStatus, cuda::thread_scope_system> status{SE_EMPTY};
    // for draining stage. workers increment and decrement this value
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_act_job{0};
};

struct SwapExpertMap {
    float* matrices;
    SwapExpertSlot slots[N_MAX_SWAP_EXPERT];
};

struct ExpertRouterMap {
    // should be a 2D map. For demo purpose, I just did arrays of uint32_t for expert availability on each device
    // no lock design -- only providers would modify the (transposed) array of their corresponding gpu
    uint32_t expert_to_devices[MAX_EXPERT_ID][MAX_DEVICES];
    // Real MoE bindings are layer-specific. The legacy matrix demo continues
    // to use the map above; it cannot advertise a missing real layer weight.
    uint32_t layer_expert_to_devices[MAX_LAYERS][MAX_EXPERTS_PER_LAYER][MAX_DEVICES];
    uint32_t layer_table_bound[MAX_DEVICES];
};

// C-EP1/issue #188: compute one device's ExpertRouterMap column from a bound
// ExpertWeightTable. Pure and host-side — writes ONLY expert_to_devices[e][logical_id].
// The legacy map publishes only experts resident across EVERY active layer.
// The real EP map publishes each (layer, expert) independently, so adding one
// hot layer's replica does not require replicating that expert in all 48 layers.
// The shared expert (id ==
// MAX_EXPERTS_PER_LAYER) is deliberately skipped: it has no map slot
// (MAX_EXPERT_ID == MAX_EXPERTS_PER_LAYER) and resolves via the SHARED_EXPERT_ID
// self-lane path in ResolveExpertOwner. `active_layers` is the number of leading
// layers that host ANY expert (incl. the shared slot); trailing unbound layers are
// ignored. Call only after a successful table bind (a failed bind mutates nothing).
__host__ inline void ComputeExpertPlacement(ExpertRouterMap& map, uint32_t logical_id,
                                            const ExpertWeightTable& table)
{
    for (uint32_t l = 0; l < (uint32_t)MAX_LAYERS; ++l)
        for (uint32_t e = 0; e < (uint32_t)MAX_EXPERTS_PER_LAYER; ++e)
            map.layer_expert_to_devices[l][e][logical_id] =
                table.local_slot[l][e] != EXPERT_SLOT_UNBOUND ? 1u : 0u;
    map.layer_table_bound[logical_id] = 1u;
    uint32_t active_layers = 0u;
    for (uint32_t l = 0u; l < (uint32_t)MAX_LAYERS; ++l) {
        bool bound = false;
        for (uint32_t e = 0u; e <= (uint32_t)MAX_EXPERTS_PER_LAYER; ++e) {
            if (table.local_slot[l][e] != EXPERT_SLOT_UNBOUND) {
                bound = true;
                break;
            }
        }
        if (bound) active_layers = l + 1u;
    }

    for (uint32_t e = 0u; e < (uint32_t)MAX_EXPERT_ID; ++e) {
        map.expert_to_devices[e][logical_id] = 0u;
    }
    if (active_layers == 0u) return;

    for (uint32_t e = 0u; e < (uint32_t)MAX_EXPERTS_PER_LAYER; ++e) {
        bool local_every_layer = true;
        for (uint32_t l = 0u; l < active_layers; ++l) {
            if (table.local_slot[l][e] == EXPERT_SLOT_UNBOUND) {
                local_every_layer = false;
                break;
            }
        }
        if (local_every_layer) map.expert_to_devices[e][logical_id] = 1u;
    }
}

struct BatchContext {
    cuda::atomic<uint32_t, cuda::thread_scope_system> version{0};
    uint32_t seq_len{0};
    uint32_t batch_size{0};
    uint32_t n_tokens_per_expert[MAX_EXPERT_ID]{};
};

// Request Components

enum CoordStatus {
    CR_EMPTY,
    CR_PENDING,     // request posted, waiting for provider CAS
    CR_CLAIMED,     // provider won CAS battle (was CR_ACCEPTED)
    CR_GRANTED,     // permission issued to provider (provider might abort the help)
    CR_FULFILLED,    // provider finished weight transfer and is actively sharing workload
    CR_STALED,      // requester signals retraction needed (hotspot gone)
    CR_CANCELED,    // provider confirmed full retraction (written by provider via P2P, not requester)
    // Requester consumed this terminal slot, but an older FIFO slot still prevents reclaim.
    // Distinct from EMPTY so the cleaner cannot mistake a reserved-but-not-yet-published tail
    // slot for a completed slot while advancing the contiguous FIFO head.
    CR_RECLAIMED
};

// Phase 4B: the coordination type keys the per-leaf dispatch (condition / provider-initiate /
// host-action / device-finalize). The generic CAS protocol + CoordStatus state machine is
// type-agnostic; only the leaves vary. New in-tree types add an enum value + handlers + rebuild.
enum class CoordType : uint8_t {
    ExpertShare = 0,    // MoE expert weight migration (the original HelpSystem behavior)
#ifdef TAPID_TEST_COORD
    TestEcho    = 1,    // test-only: predictable no-op action exercising every state transition
    OneShotEcho = 2,
    LayerEcho = 3,
    LayerOneShotEcho = 4,
#endif
};

// Phase 4B: requester-side condition keys the detect+post seam. Each condition produces a
// request of some CoordType. New triggers (KV pressure, token reroute) add an enum value + leaf.
enum class ConditionType : uint8_t {
    ExpertHotspot = 0,   // scoreboard hotspot -> produces CoordType::ExpertShare
#ifdef TAPID_TEST_COORD
    TestInject = 1,
    LayerInject = 2,
#endif
};

enum class CoordLifecycle : uint8_t { Persistent = 0, OneShot = 1 };
enum class CoordRunMode : uint8_t { OneReadyStep = 0, BurstToMilestone = 1 };
static constexpr uint8_t COORD_STOP_NONE = 0xFFu;

struct CoordSegmentStop {
    uint8_t cr_target;
    uint8_t cg_target;
};

struct CoordSegmentPolicy {
    CoordRunMode run_mode;
    CoordSegmentStop stop_at;
    uint32_t max_steps;
    uint64_t timeout_ns;
};

struct CoordProtocol {
    CoordLifecycle lifecycle;
    CoordSegmentPolicy establish;
    CoordSegmentPolicy steady_or_retract;
};

// Registration-time lifecycle rule (D5.7/D5.11): a Persistent coordination type can be revoked and
// MUST drain before reclaim, so it must register a GrantOP.retract_drain hook. A OneShot type never
// retracts on the happy path and may omit it. Pure + host-callable; enforced in InitRegistries.
__host__ __device__ inline bool CoordLifecycleHookOk(CoordLifecycle lc, bool has_grant_op,
                                                     const void* retract_drain_fn)
{
    if (lc != CoordLifecycle::Persistent) return true;
    return has_grant_op && retract_drain_fn != nullptr;
}

struct CoordXferBlock {
    void* src;
    void* dst;
    uint64_t bytes;
    uint32_t src_dev;
    uint32_t dst_dev;
};

struct CoordTriggerEvent {
    ConditionType condition;
    CoordType raises;
    uint32_t user[COORD_USER_WORDS];
};

struct CoordRequest;
struct CoordGrant;

using CoordTriggerFn = bool (*)(void* context, CoordTriggerEvent* out);
using RequestBuildFn = void (*)(CoordRequest* out, const CoordTriggerEvent* ev);
using RequestShouldRetractFn = bool (*)(const CoordRequest* req);
using RequestFinalizeFn = void (*)(CoordRequest* req);
using GrantCanTakeFn = bool (*)(const CoordRequest* req);
using GrantClaimFn = uint32_t (*)(CoordRequest* req, uint32_t req_dev, uint32_t req_slot);
using GrantProposeTransportFn = bool (*)(CoordGrant* grant, CoordRequest* req);
using GrantFinalizeFn = void (*)(CoordGrant* grant, CoordRequest* req, uint32_t resource_slot);
using GrantRetractDrainFn = bool (*)(CoordGrant* grant);

struct CoordTrigger {
    CoordTriggerFn condition;
    CoordType raises;
};

struct RequestOP {
    RequestBuildFn build_request;
    RequestShouldRetractFn should_retract;
    RequestFinalizeFn req_finalize;
    uint8_t non_retractable;
};

struct GrantOP {
    GrantCanTakeFn can_take;
    GrantClaimFn claim;
    GrantProposeTransportFn propose_transport;
    GrantFinalizeFn finalize;
    GrantRetractDrainFn retract_drain;
};

struct EnabledCoordEntry {
    uint32_t enabled;
    ConditionType condition;
    CoordType raises;
    uint8_t urgency_layer;
    uint16_t param_slot;
    uint32_t generation;
};

struct CoordLayerIndex {
    uint16_t entries[MAX_ENABLED_COORDS];
    uint16_t count;
};

struct CoordTriggerControl {
    EnabledCoordEntry entries[MAX_ENABLED_COORDS];
    CoordLayerIndex enabled_by_layer[COORD_URGENCY_LEVELS];
};

struct CoordReadyRef {
    uint16_t slot;
    uint32_t generation;
};

// Baton ready set (D5.11 §3), bitmap form. Indexed by slot: `*_armed[slot]` is membership in the
// ready set and the paired `*_ready[slot]`/`*_revoke[slot]` ref carries the generation epoch the
// producer armed at. The producer arms via CAS(0->1) after its record write (release); the single
// consumer daemon clears the flag (release) BEFORE reading the record state, then validates state +
// generation and drops a stale baton (a slot reused by a new occupant). Forward progress and
// retraction are SEPARATE channels (grant_ready vs grant_revoke) so neither overwrites the other
// (§3 commitment 1); refs are generation-qualified against slot reuse (commitment 2). Cross-device
// producers (a requester arming a peer provider) touch these over P2P, hence system-scope atomics.
struct CoordReadyLayer {
    CoordReadyRef request_ready[CR_QUEUE_CAPACITY];
    CoordReadyRef grant_ready[GRANT_LIST_CAPACITY];
    CoordReadyRef grant_revoke[GRANT_LIST_CAPACITY];
    cuda::atomic<uint32_t, cuda::thread_scope_system> request_armed[CR_QUEUE_CAPACITY];
    cuda::atomic<uint32_t, cuda::thread_scope_system> grant_armed[GRANT_LIST_CAPACITY];
    cuda::atomic<uint32_t, cuda::thread_scope_system> revoke_armed[GRANT_LIST_CAPACITY];
};

struct CoordReadyQueues {
    CoordReadyLayer layer[COORD_URGENCY_LEVELS];
};

struct CoordRequest {
    uint32_t generation{0};
    uint32_t expert_id;             // protocol-level: grant tracking keys on it
    uint32_t requester_device_id;
    uint32_t provider_device_id;    // filled by Provider after CAS
    uint32_t grant_slot_idx;        // protocol-level resource handle into Provider's grant list
    CoordType type{CoordType::ExpertShare};  // keys per-leaf dispatch
    uint8_t urgency_layer{(uint8_t)CoordUrgencyLayer::EfficiencyCritical};
    CoordXferBlock xfer{};
    uint32_t user[COORD_USER_WORDS]{};
    union CoordPayload {
        // ExpertShare (and the TestEcho dummy that mirrors it): weight pointer + swap-region slot
        // matrix is UNTYPED and carries its element size alongside (issue #71): the host
        // memcpy this feeds was always byte-sized, and the provider must not have to guess
        // the requester's weight format. Free to widen -- the union is sized by kv_xfer (36B).
        struct { void* matrix; uint32_t swap_slot_idx; uint32_t element_size; } expert_share;
        // KvPageTransfer demonstrator arm — no consumer yet; proves the union is real
        struct { uint32_t page_ids[8]; uint32_t n_pages; } kv_xfer;
    } payload;
    cuda::atomic<CoordStatus, cuda::thread_scope_system> status{CR_EMPTY};
};

struct CoordRequestQueue {
    CoordRequest slots[CR_QUEUE_CAPACITY];
    cuda::atomic<uint32_t, cuda::thread_scope_system> count{0};
    cuda::atomic<uint32_t, cuda::thread_scope_system> head{0};
    cuda::atomic<uint32_t, cuda::thread_scope_system> tail{0};
#ifdef TAPID_TEST_COORD
    // Urgency probe publication barrier: all reverse-slot-order requests are PENDING before any
    // provider may select one. Without this gate the old test raced its own sequential posting.
    cuda::atomic<uint32_t, cuda::thread_scope_system> test_granter_batch_ready{0};
#endif
};

// provider components

enum CoordGrantStatus {
    CG_EMPTY,
    CG_PENDING,     // CAS obtained a request
    CG_GRANTED,     // requester confirmed permission; memcpy in progress
    CG_ACTIVE,      // memcpy done; provider actively serving (grant slot stays alive until retraction)
    CG_ABORTED,     // provider aborted help without informing requester
    CG_REVOKED      // requester triggered retraction; provider must drain, set CR_CANCELED, then clean
};

struct CoordGrant {
    uint32_t generation{0};
    uint32_t expert_id;             // copied from request
    uint32_t provider_device_id;    // copied from request, double checked with iterator
    uint32_t cr_slot_idx;           // index to the original help request
    uint32_t requester_device_id;   // needed by standalone CoordGrantTracker (separate block)
    uint32_t swap_slot_idx;         // index into local_sem; cached here so CoordGrantTracker
                                    // reads it locally instead of via P2P through the request
    CoordType type{CoordType::ExpertShare};  // copied from request; keys provider-side dispatch
    uint8_t urgency_layer{(uint8_t)CoordUrgencyLayer::EfficiencyCritical};
    CoordXferBlock xfer{};
    uint32_t user[COORD_USER_WORDS]{};
    uint16_t host_signal_cell{0xFFFFu};
    uint32_t host_signal_generation{0};
    cuda::atomic<CoordGrantStatus, cuda::thread_scope_system> status{CG_EMPTY};
};

struct CoordGrantList {
    // it is a list because there is no ordering of cancellation
    CoordGrant slots[GRANT_LIST_CAPACITY];       // could provide as many as the swap region allows
    cuda::atomic<uint32_t, cuda::thread_scope_system> count{0};
};

enum class HostSignalCompletion : uint8_t { Immediate = 0, StreamOrdered = 1 };

enum class SignalId : uint32_t {
    ExpertShareDma = 0,
#ifdef TAPID_TEST_COORD
    TestEcho = 1,
#endif
};

struct HostSignalRef {
    uint16_t cell;
    uint32_t generation;
};

struct HostSignalCell {
    uint32_t signal_id{UINT32_MAX};
    uint32_t generation{0};
    uint32_t payload[HOST_SIGNAL_PAYLOAD_WORDS]{};
    // Compatibility fields for the current ExpertShare DMA path. They are a typed view
    // over the signal payload in spirit; kept as fields to avoid a large unrelated DMA rewrite.
    CoordType type{CoordType::ExpertShare};
    // Untyped, like CoordXferBlock beside it (issue #71): this is a cudaMemcpyPeer address
    // pair with a byte count. The host DMA never interpreted the elements, and typing it
    // float* only invited a cast at every producer.
    void*    src{nullptr};
    void*    dst{nullptr};
    uint64_t size{0};
    uint32_t src_gpu{0};
    uint32_t dst_gpu{0};
    uint32_t swap_slot_idx{UINT32_MAX};
    cuda::atomic<uint32_t, cuda::thread_scope_system> state{0};  // 0 empty, 1 published, 2 done
};

struct HostSignalPool {
    HostSignalCell slots[HOST_SIGNAL_QUEUE_CAPACITY];
    cuda::atomic<uint32_t, cuda::thread_scope_system> count{0};
    cuda::atomic<uint32_t, cuda::thread_scope_system> head{0};
    cuda::atomic<uint32_t, cuda::thread_scope_system> tail{0};
};

using HostActionInstruction = HostSignalCell;
using HostActionQueue = HostSignalPool;

// Drain handshake — pinned-mapped; device writes 1 to request drain,
// host DrainTokenQueue writes 2 to ack after flushing pending tokens for that expert.
// Reset to 0 by device after swap slot cleanup completes.
struct HostDrainSignal {
    cuda::atomic<uint32_t, cuda::thread_scope_system> expert_drain[MAX_EXPERT_ID];
};

#endif
