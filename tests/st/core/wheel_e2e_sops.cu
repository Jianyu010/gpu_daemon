// tests/st/core/wheel_e2e_sops.cu — Phase 5a · Step 4.5 SDK-pure developer TU
// (DESIGN_step4p5 §2.1/§2.3/§2.4; IMPLEMENT "SDK-Pure SOP / WorkerOP TU").
//
// Gate-A source contract: this TU includes ONLY public tapid/*.cuh — no
// sop_registry.cuh, scheduler_daemons.cuh, device_config.cuh, func_registry.cuh.
// Zero hardcoded model dims: extents come from KernelDescriptor dim rules +
// StageDirective params; delays come from params.comm (issue #33), never
// hidden scheduler state.

#include "tapid/sop.cuh"
#include "tapid/worker_op.cuh"
#include "tapid/routed_carrier.cuh"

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
constexpr BlockClass CombineSeq    = (BlockClass)31;  // #34 per-sequence ReadyEmit combine
constexpr BlockClass RoutePrefixTwoKind = (BlockClass)33; // C-EP2: remote destination gets 2 rows
constexpr BlockClass RouteZeroRowsKind  = (BlockClass)34; // C-EP2: remote destination gets 0 rows
constexpr BlockClass StampExpertSegmentsKind = (BlockClass)35; // C-EP3 segment fixture
constexpr BlockClass SegmentedCopyKind = (BlockClass)36; // C-EP3 scheduler gate
constexpr BlockClass SegmentedWeightProbeKind = (BlockClass)37; // C-EP3 weight-table probe

constexpr FuncType StageAffine     = (FuncType)10;
constexpr FuncType SlowIdentity    = (FuncType)11;
constexpr FuncType RouteByRule     = (FuncType)12;
constexpr FuncType RegroupLocal    = (FuncType)13;
constexpr FuncType DeviceTag       = (FuncType)14;
constexpr FuncType SumCombineBySeq = (FuncType)15;
constexpr FuncType RouteByMask     = (FuncType)16;
constexpr FuncType AccumulateByRoute = (FuncType)17;  // #34 window-consume body
constexpr FuncType EmitCohort        = (FuncType)18;  // #34 cohort-emit body
constexpr FuncType RoutePrefixTwoFunc = (FuncType)19;  // C-EP2 row-count regression
constexpr FuncType RouteZeroRowsFunc  = (FuncType)20;  // C-EP2 zero-row regression
constexpr FuncType StampExpertSegmentsFunc = (FuncType)21; // C-EP3 segment fixture
constexpr FuncType SegmentedCopyFunc = (FuncType)22; // C-EP3 segment-aware worker
constexpr FuncType SegmentedWeightProbeFunc = (FuncType)23; // C-EP3 per-job weight probe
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
    // axis 2: row-threshold. axis 4 (#34 T3.2): row-threshold AND device-selective —
    // split_k packs {device << 24 | microseconds}; only that device's arm is slow.
    const uint32_t slow_us   = (axis == 4u) ? (ctx.params.gemm.split_k & 0xFFFFFFu)
                                            : ctx.params.gemm.split_k;
    const uint32_t slow_dev  = ctx.params.gemm.split_k >> 24;
    const bool slow = (axis == 2u && ctx.row_end > threshold) ||
                      (axis == 4u && ctx.row_end > threshold && ctx.device_id == slow_dev);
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
    uint16_t k_branches = 0u;
    for (uint32_t d = 0; d < (uint32_t)MAX_DEVICES; d++) k_branches += (mask >> d) & 1u;
    for (uint32_t k = ctx.tl.linear_id; k < nr; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k;
        for (uint32_t d = 0; d < (uint32_t)MAX_DEVICES; d++) {
            if (!((mask >> d) & 1u)) continue;
            DestRoute route{};
            route.batch_id       = row;    // receiver regroup key (row-preserving)
            route.expert_id      = d;      // branch/contribution tag
            route.dest.device_id = d;
            // #34: stamp the row's contribution expectation with the payload.
            ctx.emit_row(ctx.out_ref_for_device(d), row, route, k_branches);
        }
    }
    return true;
}

// C-EP2 regression bodies. The route destination is the remote device 1. The
// emitted rows are a prefix, so the receiver's dense active rectangle is easy
// to validate through the ordinary terminal result path.
__device__ bool RoutePrefixTwoRowsBody(tapid::TileCtx& ctx) {
    constexpr uint32_t kEmittedRows = 2u;
    if (ctx.tl.linear_id == 0u && ctx.row_beg == 0u) ctx.set_dest_rows(1u, kEmittedRows);
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k;
        if (row >= kEmittedRows) continue;
        DestRoute route{};
        route.batch_id = row;
        route.expert_id = 1u;
        route.dest.device_id = 1u;
        ctx.emit_row(ctx.out_ref_for_device(1u), row, route);
    }
    return true;
}

__device__ bool RouteZeroRowsBody(tapid::TileCtx& ctx) {
    if (ctx.tl.linear_id == 0u && ctx.row_beg == 0u) ctx.set_dest_rows(1u, 0u);
    return true;
}

// C-EP3 fixture: persist one sorted expert id per row for the next SOP's issuer.
__device__ bool StampExpertSegmentsBody(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k / nc;
        const uint32_t col = ctx.col_beg + k % nc;
        ctx.out()[row * ctx.out_stride + col] =
            ctx.in(0)[row * ctx.in_stride + col];
        if (col == 0u) {
            DestRoute route{};
            route.batch_id = row;
            route.expert_id = row;
            route.dest.device_id = ctx.device_id;
            ctx.set_route(row, route);
        }
    }
    return true;
}

// A mixed-expert rectangle writes a sentinel, making any cross-segment tile visible
// in the host payload oracle. The route id also confirms the preceding SOP's sidecar.
__device__ bool SegmentedCopyBody(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    const uint32_t first_expert = ctx.route(0u, ctx.row_beg).expert_id;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k / nc;
        const uint32_t col = ctx.col_beg + k % nc;
        const uint32_t expert = ctx.route(0u, row).expert_id;
        const bool isolated = expert == first_expert && expert == row;
        ctx.out()[row * ctx.out_stride + col] = isolated
            ? ctx.in(0)[row * ctx.in_stride + col] : -999.0f;
    }
    return true;
}

__device__ bool SegmentedWeightProbeBody(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    const uint32_t first_expert = ctx.route(0u, ctx.row_beg).expert_id;
    const bool self_lane = first_expert == EXPERT_SELF;
    if (!self_lane && (ctx.n_wt == 0u || ctx.weight(0u) == nullptr)) return false;
    const float scale = self_lane ? 1.0f : ctx.weight(0u)[0];
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k / nc;
        const uint32_t col = ctx.col_beg + k % nc;
        const uint32_t expert = ctx.route(0u, row).expert_id;
        const bool isolated = expert == first_expert &&
                              (self_lane ? expert == EXPERT_SELF : expert == row);
        ctx.out()[row * ctx.out_stride + col] = isolated
            ? ctx.in(0u)[row * ctx.in_stride + col] * scale : -999.0f;
    }
    return true;
}

constexpr tapid::KernelDescriptor SEGMENT_WEIGHT_PROBE_DESC{
    1u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform};

__host__ __device__ bool SegmentedTwoColumnTiling(
    const tapid::TileQuery& query, tapid::TileChoice* out) {
    if (out == nullptr || query.shape != StageShape::Uniform || query.cols == 0u)
        return false;
    const uint32_t rows_per_tile = query.rows == 0u
        ? 1u : tapid::CeilDivU32(query.rows, tapid::capacity::kListGroupCap);
    const uint32_t cols_per_tile = query.cols < 2u
        ? query.cols : tapid::CeilDivU32(query.cols, 2u);
    *out = tapid::TileChoice{rows_per_tile, cols_per_tile, true};
    return true;
}

// #34 window-consume body: mechanical row landing. The core pre-stamped the arrival's
// DestRoute at placement (batch_id = window dest row; kv_loc 0 = first branch STOREs,
// 1 = later branches ACCUMULATE). All readiness bookkeeping is core-side sidecar math.
__device__ bool AccumulateByRouteBody(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / nc;
        const uint32_t c = ctx.col_beg + k % nc;
        const DestRoute route = ctx.route(0, r);
        const uint32_t dest = (uint32_t)route.batch_id;
        const float v = ctx.in(0)[r * ctx.in_stride + c];
        if (route.kv_loc == 0u) {
            ctx.out()[dest * ctx.out_stride + c] = v;
        } else {
            ctx.out()[dest * ctx.out_stride + c] += v;
        }
    }
    return true;
}

// #34 cohort-emit body: copy the ready sequence's rows (kv_loc == 1 marks the cohort in
// the window's DestRoute) densely into the emit block, TokenId travelling with each row.
__device__ bool EmitCohortBody(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / nc;
        const uint32_t c = ctx.col_beg + k % nc;
        const DestRoute route = ctx.route(0, r);
        if (route.kv_loc != 1u) continue;   // not part of this cohort
        const uint32_t dest = (uint32_t)route.batch_id;
        ctx.out()[dest * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c];
        if (c == ctx.col_beg && ctx.token_out_ != nullptr && ctx.token_in_[0] != nullptr) {
            ctx.token_out_[dest] = ctx.token_in_[0][r];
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
    s.stage[0].shape = StageShape::Uniform;
    s.stage[0].dep       = dep;
    s.stage[0].params    = identity_params();
    return s;
}

// 5a substrate pull-forward (2026-07-07): Single fetch + LocalScatter fanout — the
// local per-key scatter path (receiver-side regroup into a local slab). The wrapper
// stamps out_mode=LocalScatter + the worker system-fences before completion
// (FencedPeerStore store+fence discipline). Cross-device BulkByDevice stays 5b.
SOP LocalScatterSingle(FuncType f, StageDependency dep = StageDependency::RowStripe) {
    SOP s = Single(f, dep);
    s.fanout = FanoutRule::LocalScatter;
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

// #34 T3.2 skew: only DEV1's arm of a multi-stripe sequence is slow (axis 4), so the
// slow sequence's fast arm lands in the combine window while its sibling still travels.
SOP SlowDev1StageSop() {
    SOP s = Single(step45_ids::SlowIdentity, StageDependency::RowStripe);
    s.stage[0].params.gemm.tile_n  = 128u | (4u << 16);            // threshold | axis=dev+row
    s.stage[0].params.gemm.split_k = 2000000u | (1u << 24);        // dev1, long slow tile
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

SOP BulkRouteRowsToDev1(FuncType f) {
    SOP s = Single(f, StageDependency::RowStripe);
    s.fanout = FanoutRule::BulkByDevice;
    s.combine_rule.expected_static = 1;
    s.stage[0].params.gemm.split_k = 1u << 1;
    return s;
}

SOP Recombine() {
    SOP s = Single(step45_ids::SumCombineBySeq, StageDependency::RowStripe);
    s.fetch = FetchRule::GatherByKeyWindow;      // whole-window fixed-count (5a default)
    s.has_combine = 1;
    s.combine_rule.key_rule        = CombineKeyRule::SeqKey;
    s.combine_rule.op              = CombineOp::Sum;
    s.combine_rule.emit            = EmitRule::EmitForwardBlock;
    s.combine_rule.expected_static = 2;
    return s;
}

// #34 per-sequence ReadyEmit combine: consume-on-arrival window + per-seq cohort emit.
// Convention: stage[0] = consume op (AccumulateByRoute), stage[1] = cohort-emit op
// (EmitCohort) — the core's emit firing runs single-stage with stage[1]'s directive.
SOP RecombinePerSeq() {
    SOP s = Single(step45_ids::AccumulateByRoute, StageDependency::RowStripe);
    s.fetch = FetchRule::GatherByKeyWindow;
    s.has_combine = 1;
    s.combine_rule.key_rule        = CombineKeyRule::SeqKey;
    s.combine_rule.op              = CombineOp::Sum;
    s.combine_rule.emit            = EmitRule::EmitPerSequence;   // #34 selector
    s.combine_rule.expected_static = 2;                           // fallback per-row k
    s.stage[1] = s.stage[0];
    s.stage[1].func = step45_ids::EmitCohort;
    return s;
}

const SOP SOP_STRAIGHT       = RowThenBarrier();
const SOP SOP_SLOW           = SlowStageSop();
const SOP SOP_LOCAL_DISPATCH = BulkRoute(step45_ids::RouteByRule);
const SOP SOP_ROUTE_REMOTE   = BulkRoute(step45_ids::RouteByRule);
const SOP SOP_REGROUP        = LocalScatterSingle(step45_ids::RegroupLocal, StageDependency::RowStripe);
const SOP SOP_COMBINE        = Recombine();
const SOP SOP_OUTPUT         = Single(step45_ids::StageAffine, StageDependency::RowStripe);
const SOP SOP_ROUTE_TO_DEV1  = BulkRouteMask(1u << 1);
const SOP SOP_ROUTE_TO_DEV0  = BulkRouteMask(1u << 0);
const SOP SOP_ROUTE_FAN01    = BulkRouteMask((1u << 0) | (1u << 1));
const SOP SOP_ROUTE_PREFIX_TWO = BulkRouteRowsToDev1(step45_ids::RoutePrefixTwoFunc);
const SOP SOP_ROUTE_ZERO_ROWS  = BulkRouteRowsToDev1(step45_ids::RouteZeroRowsFunc);
const SOP SOP_STAMP_EXPERT_SEGMENTS = Single(
    step45_ids::StampExpertSegmentsFunc, StageDependency::RowStripe);
const SOP SOP_SEGMENTED_COPY = Single(
    step45_ids::SegmentedCopyFunc, StageDependency::FullBarrier);
SOP MakeSegmentedWeightProbeSop() {
    SOP s = Single(step45_ids::SegmentedWeightProbeFunc,
                   StageDependency::FullBarrier);
    s.weight_src = WeightSource::RoutedExpert;
    return s;
}
const SOP SOP_SEGMENTED_WEIGHT_PROBE = MakeSegmentedWeightProbeSop();
const SOP SOP_DEV_TAG        = Single(step45_ids::DeviceTag, StageDependency::RowStripe);
const SOP SOP_COMBINE_SEQ    = RecombinePerSeq();
const SOP SOP_SLOW_DEV1      = SlowDev1StageSop();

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
REGISTER_SOP(step45_route_prefix_two, step45_ids::RoutePrefixTwoKind, SOP_ROUTE_PREFIX_TWO);
REGISTER_SOP(step45_route_zero_rows,  step45_ids::RouteZeroRowsKind,  SOP_ROUTE_ZERO_ROWS);
REGISTER_SOP(step45_stamp_expert_segments, step45_ids::StampExpertSegmentsKind,
             SOP_STAMP_EXPERT_SEGMENTS);
REGISTER_SOP(step45_segmented_copy, step45_ids::SegmentedCopyKind, SOP_SEGMENTED_COPY);
REGISTER_SOP_TILING(step45_segmented_copy_tiling, step45_ids::SegmentedCopyKind,
                    SegmentedTwoColumnTiling);
REGISTER_SOP(step45_segmented_weight_probe, step45_ids::SegmentedWeightProbeKind,
             SOP_SEGMENTED_WEIGHT_PROBE);
REGISTER_SOP_TILING(step45_segmented_weight_probe_tiling,
                    step45_ids::SegmentedWeightProbeKind,
                    SegmentedTwoColumnTiling);
REGISTER_SOP(step45_dev_tag,        step45_ids::DevTag,        SOP_DEV_TAG);
REGISTER_SOP(step45_combine_seq,    step45_ids::CombineSeq,    SOP_COMBINE_SEQ);
REGISTER_SOP(step45_slow_dev1,      (BlockClass)32,            SOP_SLOW_DEV1);

REGISTER_WORKER_OP(step45_stage_affine,   step45_ids::StageAffine,     StageAffineTagBody,  UNARY_ROW);
REGISTER_WORKER_OP(step45_slow_identity,  step45_ids::SlowIdentity,    SlowIdentityBody,    UNARY_ROW);
REGISTER_WORKER_OP(step45_route_by_rule,  step45_ids::RouteByRule,     RouteByRuleBody,     UNARY_ROW);
REGISTER_WORKER_OP(step45_regroup_local,  step45_ids::RegroupLocal,    RegroupLocalBody,    UNARY_ROW);
REGISTER_WORKER_OP(step45_device_tag,     step45_ids::DeviceTag,       DeviceTagBody,       UNARY_ROW);
REGISTER_WORKER_OP(step45_sum_combine,    step45_ids::SumCombineBySeq, SumCombineBySeqBody, BINARY_ROW);
REGISTER_WORKER_OP(step45_route_by_mask,  step45_ids::RouteByMask,     RouteByMaskBody,     UNARY_ROW);
REGISTER_WORKER_OP(step45_route_prefix_two, step45_ids::RoutePrefixTwoFunc, RoutePrefixTwoRowsBody, UNARY_ROW);
REGISTER_WORKER_OP(step45_route_zero_rows,  step45_ids::RouteZeroRowsFunc,  RouteZeroRowsBody, UNARY_ROW);
REGISTER_WORKER_OP(step45_stamp_expert_segments, step45_ids::StampExpertSegmentsFunc,
                   StampExpertSegmentsBody, UNARY_ROW);
REGISTER_WORKER_OP(step45_segmented_copy, step45_ids::SegmentedCopyFunc,
                   SegmentedCopyBody, UNARY_ROW);
REGISTER_WORKER_OP(step45_segmented_weight_probe,
                   step45_ids::SegmentedWeightProbeFunc,
                   SegmentedWeightProbeBody, SEGMENT_WEIGHT_PROBE_DESC);
REGISTER_WORKER_OP(step45_accum_by_route, step45_ids::AccumulateByRoute, AccumulateByRouteBody, UNARY_ROW);
REGISTER_WORKER_OP(step45_emit_cohort,    step45_ids::EmitCohort,      EmitCohortBody,      UNARY_ROW);
