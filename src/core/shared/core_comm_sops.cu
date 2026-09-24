// core_comm_sops.cu — core-owned communication SOPs (issue #187).
//
// LowerProgram (parallel_strategies.cuh) inserts these node kinds into the
// PHYSICAL program; models never name them. They are deployment plumbing, not
// model math, so they live in core and are registered through the same public
// REGISTER_* SDK surface a model uses.
//
//   core_tp_bcast (kind 64) — copy every row of a TP partial to every rank of
//                             the TP group, self included (self-lane ring).
//   core_tp_sum   (kind 65) — reduce the tp_degree partials of one (pc, request)
//                             in FIXED source-rank order; the result is the
//                             replicated activation, bit-identical on every rank.
//   core_pp_route (kind 66) — copy every row to the device of the next PP stage.
//
// bcast and pp_route share one body: "copy each row to every destination the
// issuer claimed". Which destinations those are is the plan's business
// (FanoutMaskFor); the SOP only carries kFanoutMaskFromPlan.

#include "tapid/sop.cuh"
#include "tapid/worker_op.cuh"
#include "tapid/tiling.cuh"
#include "tapid/stage_tiling.cuh"
#include "core/shared/parallel_strategies.cuh"

namespace {

using tapid::ps::kCorePpRouteKind;
using tapid::ps::kCoreTpBcastKind;
using tapid::ps::kCoreTpSumKind;
using tapid::ps::kFanoutMaskFromPlan;

// FuncType ids 160-179 are reserved for issue #187 core ops.
inline constexpr FuncType kCoreRowFanoutOp = (FuncType)160;
inline constexpr FuncType kCoreOrderedSumOp = (FuncType)161;

__device__ bool CoreRowFanoutBody(tapid::TileCtx& ctx)
{
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    for (uint32_t d = 0u; d < (uint32_t)MAX_DEVICES; d++) {
        const BlockRef ref = ctx.out_ref_for_device(d);
        if (ref.pool_id != POOL_WORK) continue;   // unmasked slot: explicit null ref
        for (uint32_t k = ctx.tl.linear_id; k < nr; k += ctx.tl.stride) {
            const uint32_t row = ctx.row_beg + k;
            DestRoute route{};
            route.batch_id = row;
            route.dest.device_id = d;
            ctx.emit_row(ref, row, route, /*expected=*/1u);
        }
    }
    return true;
}

__device__ bool CoreOrderedSumBody(tapid::TileCtx& ctx)
{
    const uint32_t n = ctx.n_in;
    if (n == 0u || n > (uint32_t)MAX_JOB_INPUTS) return false;
    // Operand order = ascending source device. Insertion sort over <= MAX_JOB_INPUTS.
    uint32_t order[MAX_JOB_INPUTS];
    for (uint32_t i = 0u; i < n; i++) order[i] = i;
    for (uint32_t i = 1u; i < n; i++) {
        const uint32_t v = order[i];
        uint32_t j = i;
        while (j > 0u && ctx.input_src_device(order[j - 1u]) > ctx.input_src_device(v)) {
            order[j] = order[j - 1u];
            j--;
        }
        order[j] = v;
    }
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / nc;
        const uint32_t c = ctx.col_beg + k % nc;
        const uint64_t at = (uint64_t)r * ctx.in_stride + c;
        float acc = ctx.in(order[0])[at];
        for (uint32_t i = 1u; i < n; i++) acc += ctx.in(order[i])[at];
        ctx.out()[(uint64_t)r * ctx.out_stride + c] = acc;
    }
    return true;
}

constexpr tapid::KernelDescriptor ROW_FANOUT{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity};
// Two operands until the N-way gather table lands (issue #187 S4); ValidatePlan
// rejects tp_degree > MAX_JOB_INPUTS meanwhile.
constexpr tapid::KernelDescriptor ORDERED_SUM{
    2u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity};

// Runtime-width row stage: tile_m/tile_n/tile_k = 0 -> rows and columns come from
// the source block (Identity dim rule), so one SOP serves every model width.
KernelParams RuntimeWidthParams(uint32_t split_k)
{
    KernelParams p{};
    p.gemm.tile_m = 0u;
    p.gemm.tile_n = 0u;
    p.gemm.tile_k = 0u;
    p.gemm.split_k = split_k;
    return p;
}

SOP MakeCoreFanoutSop()
{
    SOP s{};
    s.n_stages = 1;
    s.n_pingpong = 0;
    s.n_pinned = 0;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::BulkByDevice;
    s.weight_src = WeightSource::None;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    s.has_combine = 0;
    s.combine_rule.expected_static = 1u;   // remote sink = receiver ring capacity
    s.stage[0].func = kCoreRowFanoutOp;
    s.stage[0].shape = StageShape::Uniform;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[0].params = RuntimeWidthParams(kFanoutMaskFromPlan);
    s.stage[0].dtype_code = (uint8_t)DType::F32;
    return s;
}

SOP MakeCoreTpSumSop()
{
    SOP s{};
    s.n_stages = 1;
    s.n_pingpong = 0;
    s.n_pinned = 0;
    s.fetch = FetchRule::GatherByKeyWindow;   // arity from the plan (GatherArityFor)
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::None;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    s.has_combine = 0;
    s.combine_rule.expected_static = 0u;
    s.stage[0].func = kCoreOrderedSumOp;
    s.stage[0].shape = StageShape::Uniform;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[0].params = RuntimeWidthParams(0u);
    s.stage[0].dtype_code = (uint8_t)DType::F32;
    return s;
}

// Pointwise row tiling: at least one row group per list (capacity floor), at
// most 8 rows per job, full width up to 2048 columns.
__host__ __device__ inline bool CoreRowTiling(const tapid::TileQuery& q, tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u || q.shape != StageShape::Uniform) return false;
    const uint32_t floor_rows = q.rows == 0u
        ? 1u : tapid::CeilDivU32(q.rows, tapid::capacity::kListGroupCap);
    uint32_t rows = q.rows < 8u ? (q.rows == 0u ? 1u : q.rows) : 8u;
    if (rows < floor_rows) rows = floor_rows;
    *out = tapid::TileChoice{rows, q.cols < 2048u ? q.cols : 2048u};
    return true;
}

const SOP CORE_TP_BCAST_SOP = MakeCoreFanoutSop();
const SOP CORE_PP_ROUTE_SOP = MakeCoreFanoutSop();
const SOP CORE_TP_SUM_SOP   = MakeCoreTpSumSop();

}  // namespace

REGISTER_WORKER_OP(core_row_fanout, kCoreRowFanoutOp, CoreRowFanoutBody, ROW_FANOUT);
REGISTER_WORKER_OP(core_ordered_sum, kCoreOrderedSumOp, CoreOrderedSumBody, ORDERED_SUM);

REGISTER_SOP(core_tp_bcast, kCoreTpBcastKind, CORE_TP_BCAST_SOP);
REGISTER_SOP(core_pp_route, kCorePpRouteKind, CORE_PP_ROUTE_SOP);
REGISTER_SOP(core_tp_sum, kCoreTpSumKind, CORE_TP_SUM_SOP);

REGISTER_SOP_TILING(core_tp_bcast_tiling, kCoreTpBcastKind, CoreRowTiling);
REGISTER_SOP_TILING(core_pp_route_tiling, kCorePpRouteKind, CoreRowTiling);
REGISTER_SOP_TILING(core_tp_sum_tiling, kCoreTpSumKind, CoreRowTiling);
