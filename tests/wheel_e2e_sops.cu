// tests/wheel_e2e_sops.cu — Phase 5a · Step 4.5 SDK-pure developer TU
// (DESIGN_step4p5 §2.1/§2.3/§2.4; IMPLEMENT "SDK-Pure SOP / WorkerOP TU").
//
// Gate-A source contract: this TU includes ONLY public tapid/*.cuh — no
// sop_registry.cuh, scheduler_daemons.cuh, device_config.cuh, func_registry.cuh.
// Zero hardcoded model dims: extents come from KernelDescriptor dim rules +
// StageDirective params; delays come from params.comm (issue #33), never
// hidden scheduler state.

#include "tapid/sop.cuh"
#include "tapid/worker_op.cuh"

// Step-4.5 test id space (guarded local casts; stable within MAX_BLOCK_CLASS=64
// and the worker-op table cap — the source contract pins these).
namespace step45_ids {
constexpr BlockClass Straight      = (BlockClass)20;  // RowStripe + FullBarrier stress SOP
constexpr BlockClass LocalDispatch = (BlockClass)21;  // BulkByDevice route (local flavor)
constexpr BlockClass RouteRemote   = (BlockClass)22;  // BulkByDevice route (remote, Tiers 2-3)
constexpr BlockClass Regroup       = (BlockClass)23;  // LocalScatter exemplar
constexpr BlockClass Combine       = (BlockClass)24;  // Recombine (SeqKey, Sum)
constexpr BlockClass Output        = (BlockClass)25;  // single-stage terminal
constexpr BlockClass SlowStage     = (BlockClass)26;  // SlowIdentity churn stage
// Tier 2/3 movement vocabulary (issues #30/#31): masked BulkByDevice routes. The
// destination mask rides stage[0].params.gemm.split_k (bit d => logical device d).
constexpr BlockClass RouteToDev1   = (BlockClass)27;  // zig-zag leave:  all rows -> dev1
constexpr BlockClass RouteToDev0   = (BlockClass)28;  // zig-zag return: all rows -> dev0
constexpr BlockClass RouteFan01    = (BlockClass)29;  // T3 fan-out k=2: dev0 + dev1
constexpr BlockClass DevTag        = (BlockClass)30;  // device-distinct path tag stage

constexpr FuncType StageAffine     = (FuncType)10;
constexpr FuncType SlowIdentity    = (FuncType)11;
constexpr FuncType RouteByRule     = (FuncType)12;
constexpr FuncType RegroupLocal    = (FuncType)13;
constexpr FuncType DeviceTag       = (FuncType)14;
constexpr FuncType SumCombineBySeq = (FuncType)15;
constexpr FuncType RouteByMask     = (FuncType)16;
}  // namespace step45_ids

// ---------------- WorkerOP bodies ----------------

// Non-commutative exact transform keyed by stage: y = 3*x + (10000*(stage+1) + K%997).
// Catches skipped / duplicated / reordered stages and wrong pc stamping —
// identity-only oracles cannot (DESIGN §2.3).
__device__ bool StageAffineTagBody(tapid::TileCtx& ctx) {
    const float tag = 10000.0f * float(ctx.stage_idx + 1u) + float(ctx.K % 997u);
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / nc;
        const uint32_t c = ctx.col_beg + k % nc;
        ctx.out()[r * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c] * 3.0f + tag;
    }
    return true;
}

// Calibrated-delay identity (DESIGN §2.3 DelayConfig). Delay selection is public
// stage data (ctx.params, issue #33) + tile row coordinates — no hidden state.
// KernelParams is a UNION shared with GemmParams, and the Identity dim rule reads
// tile_m/tile_k — so the delay words live in the two fields Identity ignores:
//   gemm.tile_n  = row threshold | (axis << 16)   (axis 2 = row-threshold)
//   gemm.split_k = slow microseconds              (fast branch = no delay)
__device__ bool SlowIdentityBody(tapid::TileCtx& ctx) {
    const uint32_t axis      = ctx.params.gemm.tile_n >> 16;
    const uint32_t threshold = ctx.params.gemm.tile_n & 0xFFFFu;
    const uint32_t slow_us   = ctx.params.gemm.split_k;
    const bool slow = (axis == 2u) && (ctx.row_end > threshold);
    const uint32_t us = slow ? slow_us : 0u;
    for (uint32_t i = 0; i < us; i++) __nanosleep(1000u);
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / nc;
        const uint32_t c = ctx.col_beg + k % nc;
        ctx.out()[r * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c];
    }
    return true;
}

// Movement slice (DESIGN §2.4) — Tier 1 runs these through the WriteLocal port;
// Tiers 2-3 change only the transport port, never the bodies.
__device__ bool RouteByRuleBody(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k;
        for (uint32_t branch = 0; branch < 2u; branch++) {
            DestRoute route{};
            route.batch_id       = row;                         // receiver regroup key
            route.expert_id      = branch;                      // branch/contribution tag
            route.dest.device_id = branch;
            const BlockRef dst = ctx.out_ref_for_device(branch);
            ctx.emit_row(dst, row, route);   // transport port owns WriteLocal/WriteRemote (issue #30)
        }
    }
    return true;
}

__device__ bool RegroupLocalBody(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / nc;
        const uint32_t c = ctx.col_beg + k % nc;
        const DestRoute route = ctx.route(0, r);
        const uint32_t local_row = (uint32_t)route.batch_id;
        ctx.out()[local_row * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c];
    }
    return true;
}

// Route each row of this tile's column slice to EVERY masked destination device.
// Deterministic ⇒ the host computes the exact landing table (DESIGN §2.4).
__device__ bool RouteByMaskBody(tapid::TileCtx& ctx) {
    const uint32_t mask = ctx.params.gemm.split_k;
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k;
        for (uint32_t d = 0; d < (uint32_t)N_DEVICES; d++) {
            if (!((mask >> d) & 1u)) continue;
            DestRoute route{};
            route.batch_id       = row;    // receiver regroup key (row-preserving)
            route.expert_id      = d;      // branch/contribution tag
            route.dest.device_id = d;
            ctx.emit_row(ctx.out_ref_for_device(d), row, route);
        }
    }
    return true;
}

// Device-distinct path tag: out = in + 1000*(device_id+1). A misrouted row produces a
// wrong tag, never a silently-correct answer (DESIGN §2.4 movement op #3).
__device__ bool DeviceTagBody(tapid::TileCtx& ctx) {
    const float tag = 1000.0f * float(ctx.device_id + 1u);
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / nc;
        const uint32_t c = ctx.col_beg + k % nc;
        ctx.out()[r * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c] + tag;
    }
    return true;
}

__device__ bool SumCombineBySeqBody(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / nc;
        const uint32_t c = ctx.col_beg + k % nc;
        ctx.out()[r * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c] +
                                            ctx.in(1)[r * ctx.in_stride + c];
    }
    return true;
}

// ---------------- descriptors ----------------

namespace {

constexpr tapid::KernelDescriptor UNARY_ROW{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity};
constexpr tapid::KernelDescriptor BINARY_ROW{
    2u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity};

// Identity dim rule: rows = tile_m ? tile_m : runtime M (token_row_n — variable-size
// sequences, issue #28); cols = inner_K = tile_k. n_cols is fixed at 64 for the whole
// test vocabulary (a test profile, not a model dim leak: the harness matches it).
constexpr uint32_t kCols = 64u;

KernelParams identity_params() {
    KernelParams p{};
    p.gemm.tile_m = 0u;       // runtime rows from the block
    p.gemm.tile_n = kCols;
    p.gemm.tile_k = kCols;
    p.gemm.split_k = 0u;
    return p;
}

SOP Single(FuncType f, StageDependency dep = StageDependency::TileLocal) {
    SOP s{};
    s.n_stages   = 1;
    s.n_pingpong = 0;
    s.n_pinned   = 0;
    s.fetch      = FetchRule::Single;
    s.fanout     = FanoutRule::SingleSink;
    s.weight_src = WeightSource::None;
    s.handler    = JobHandlerMode::WORKER;
    s.out_pc     = OutputPcPolicy::DefaultNext;
    s.has_combine = 0;
    s.stage[0].func      = f;
    s.stage[0].directive = DirectiveType::Standard2D;
    s.stage[0].dep       = dep;
    s.stage[0].params    = identity_params();
    return s;
}

// Multi-stage stress SOP: RowStripe stage then FullBarrier stage (SBW WaitList mix).
SOP RowThenBarrier() {
    SOP s = Single(step45_ids::StageAffine, StageDependency::RowStripe);
    s.n_stages = 2;
    s.n_pingpong = 1;
    s.stage[1] = s.stage[0];
    s.stage[1].dep = StageDependency::FullBarrier;
    return s;
}

// SlowIdentity churn stage: tiles covering rows >= 128 take the slow branch
// (60 ms per tile), so a multi-stripe batch stalls at this stage while a short
// batch stays fast — deterministic skew from shape + public params; the delay
// only CONSTRUCTS the scenario, assertions read trace order (DESIGN §2.3).
SOP SlowStageSop() {
    SOP s = Single(step45_ids::SlowIdentity, StageDependency::RowStripe);
    s.stage[0].params.gemm.tile_n  = 128u | (2u << 16);  // threshold | axis=row
    s.stage[0].params.gemm.split_k = 400000u;            // slow branch: 400 ms per tile
    return s;
}

SOP BulkRoute(FuncType f) {
    SOP s = Single(f, StageDependency::RowStripe);
    s.fanout = FanoutRule::BulkByDevice;   // issue #31: JobIssuer path lands with Step 4.5
    s.combine_rule.expected_static = 2;    // fixed local k for the Step-4.5 movement gate
    return s;
}

// Masked cross-device route (Tier 2/3): destinations = device bitmask in split_k.
// expected_static = 1 — remote sinks are RECEIVER ring capacity, not local work demand.
SOP BulkRouteMask(uint32_t device_mask) {
    SOP s = Single(step45_ids::RouteByMask, StageDependency::RowStripe);
    s.fanout = FanoutRule::BulkByDevice;
    s.combine_rule.expected_static = 1;
    s.stage[0].params.gemm.split_k = device_mask;
    return s;
}

SOP Recombine() {
    SOP s = Single(step45_ids::SumCombineBySeq, StageDependency::RowStripe);
    s.fetch = FetchRule::GatherByKeyWindow;      // issue #34: ReadyEmitSelector hook
    s.has_combine = 1;
    s.combine_rule.key_rule        = CombineKeyRule::SeqKey;
    s.combine_rule.op              = CombineOp::Sum;
    s.combine_rule.emit            = EmitRule::EmitForwardBlock;
    s.combine_rule.expected_static = 2;
    return s;
}

const SOP SOP_STRAIGHT       = RowThenBarrier();
const SOP SOP_SLOW           = SlowStageSop();
const SOP SOP_LOCAL_DISPATCH = BulkRoute(step45_ids::RouteByRule);
const SOP SOP_ROUTE_REMOTE   = BulkRoute(step45_ids::RouteByRule);
const SOP SOP_REGROUP        = Single(step45_ids::RegroupLocal, StageDependency::RowStripe);
const SOP SOP_COMBINE        = Recombine();
const SOP SOP_OUTPUT         = Single(step45_ids::StageAffine, StageDependency::RowStripe);
const SOP SOP_ROUTE_TO_DEV1  = BulkRouteMask(1u << 1);
const SOP SOP_ROUTE_TO_DEV0  = BulkRouteMask(1u << 0);
const SOP SOP_ROUTE_FAN01    = BulkRouteMask((1u << 0) | (1u << 1));
const SOP SOP_DEV_TAG        = Single(step45_ids::DeviceTag, StageDependency::RowStripe);

}  // namespace

REGISTER_SOP(step45_straight,       step45_ids::Straight,      SOP_STRAIGHT);
REGISTER_SOP(step45_slow_stage,     step45_ids::SlowStage,     SOP_SLOW);
REGISTER_SOP(step45_local_dispatch, step45_ids::LocalDispatch, SOP_LOCAL_DISPATCH);
REGISTER_SOP(step45_route_remote,   step45_ids::RouteRemote,   SOP_ROUTE_REMOTE);
REGISTER_SOP(step45_regroup,        step45_ids::Regroup,       SOP_REGROUP);
REGISTER_SOP(step45_combine,        step45_ids::Combine,       SOP_COMBINE);
REGISTER_SOP(step45_output,         step45_ids::Output,        SOP_OUTPUT);
REGISTER_SOP(step45_route_to_dev1,  step45_ids::RouteToDev1,   SOP_ROUTE_TO_DEV1);
REGISTER_SOP(step45_route_to_dev0,  step45_ids::RouteToDev0,   SOP_ROUTE_TO_DEV0);
REGISTER_SOP(step45_route_fan01,    step45_ids::RouteFan01,    SOP_ROUTE_FAN01);
REGISTER_SOP(step45_dev_tag,        step45_ids::DevTag,        SOP_DEV_TAG);

REGISTER_WORKER_OP(step45_stage_affine,   step45_ids::StageAffine,     StageAffineTagBody,  UNARY_ROW);
REGISTER_WORKER_OP(step45_slow_identity,  step45_ids::SlowIdentity,    SlowIdentityBody,    UNARY_ROW);
REGISTER_WORKER_OP(step45_route_by_rule,  step45_ids::RouteByRule,     RouteByRuleBody,     UNARY_ROW);
REGISTER_WORKER_OP(step45_regroup_local,  step45_ids::RegroupLocal,    RegroupLocalBody,    UNARY_ROW);
REGISTER_WORKER_OP(step45_device_tag,     step45_ids::DeviceTag,       DeviceTagBody,       UNARY_ROW);
REGISTER_WORKER_OP(step45_sum_combine,    step45_ids::SumCombineBySeq, SumCombineBySeqBody, BINARY_ROW);
REGISTER_WORKER_OP(step45_route_by_mask,  step45_ids::RouteByMask,     RouteByMaskBody,     UNARY_ROW);
