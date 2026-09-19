// models/sop/qwen3_6_27b_dense/route_sop.cu
//
// 2-card PP boundary SOP for Qwen3.6-27B dense. Inserts a cross-device hop in
// the flat pc-program: GPU0 runs layers 0..31, this node fans the layer-31
// activation rows out to logical device 1 (BulkByDevice, mask = 1<<1), and GPU1
// picks up the landed recv-ring block at the next pc (layer 32) and runs to the
// terminal. The body is a pure row-copy via emit_row (P2P WriteRemote) -- no
// weights, no compute -- so 1-card and 2-card outputs are expected to be
// bit-identical, which is the correctness signal.
//
// Modeled on tests/st/core/wheel_e2e_sops.cu BulkRouteMask(1<<1), but dimensioned for
// the real 5120-hidden Qwen activation (not the 64-col test vocabulary) and
// linked into libtapid_py.so via QWEN27B_SOP_SRCS (wildcard).

#include "route_sop.cuh"

#include "tapid/sop.cuh"
#include "tapid/worker_op.cuh"

namespace {

inline constexpr FuncType kRouteToDev1Op = (FuncType)80;

// Emit every row of this tile's column slice to logical device 1.
// Row-preserving (batch_id = row) so the receiver admits it as a straight-pc
// continuation. expected = 1: a single contributor per destination row.
__device__ bool RouteToDev1Body(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k;
        DestRoute route{};
        route.batch_id       = row;
        route.expert_id      = 1u;
        route.dest.device_id = 1u;
        ctx.emit_row(ctx.out_ref_for_device(1u), row, route, /*expected=*/1u);
    }
    return true;
}

constexpr tapid::KernelDescriptor UNARY_ROUTE{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity};

KernelParams route_params() {
    KernelParams p{};
    p.gemm.tile_m  = 0u;                 // runtime rows (token_row_n)
    p.gemm.tile_n  = qwen27b::kHidden;   // 5120 -- activation width
    p.gemm.tile_k  = qwen27b::kHidden;   // Identity: cols = inner_K = 5120
    p.gemm.split_k = 1u << 1u;           // device mask: bit 1 -> dev1
    return p;
}

SOP MakeRouteToDev1Sop(DType dtype) {
    SOP s{};
    s.n_stages   = 1;
    s.n_pingpong = 0;
    s.n_pinned   = 0;
    s.fetch      = FetchRule::Single;
    s.fanout     = FanoutRule::BulkByDevice;
    s.weight_src = WeightSource::None;
    s.handler    = JobHandlerMode::WORKER;
    s.out_pc     = OutputPcPolicy::DefaultNext;
    s.has_combine = 0;
    s.combine_rule.expected_static = 1u;   // remote sink = receiver ring capacity
    s.stage[0].func       = kRouteToDev1Op;
    s.stage[0].shape  = StageShape::Uniform;
    s.stage[0].dep        = StageDependency::RowStripe;
    s.stage[0].params      = route_params();
    s.stage[0].dtype_code = (uint8_t)dtype;
    return s;
}

const SOP QWEN27B_ROUTE_TO_DEV1_SOP      = MakeRouteToDev1Sop(DType::F32);
const SOP QWEN27B_ROUTE_TO_DEV1_BF16_SOP = MakeRouteToDev1Sop(DType::BF16);

// Synthetic-width variant: tile_k=0 makes BuildTileCtx fall back to EXPERT_DIM_0,
// matching the example/chain bench SOP blocks (so the route can be exercised with
// non-qwen SOPs while the qwen multi-stage path is still bring-up).
SOP MakeRouteToDev1BlockSop(DType dtype) {
    SOP s = MakeRouteToDev1Sop(dtype);
    s.stage[0].params.gemm.tile_k = 0u;   // inner_K = EXPERT_DIM_0 at runtime
    return s;
}
const SOP QWEN27B_ROUTE_TO_DEV1_BLOCK_SOP = MakeRouteToDev1BlockSop(DType::F32);

}  // namespace

REGISTER_WORKER_OP(qwen27b_route_to_dev1, kRouteToDev1Op, RouteToDev1Body, UNARY_ROUTE);
REGISTER_SOP(qwen27b_route_to_dev1,     qwen27b_sopdev::kRouteToDev1NodeKind,
             QWEN27B_ROUTE_TO_DEV1_SOP);
REGISTER_SOP(qwen27b_route_to_dev1_bf16, qwen27b_sopdev::kRouteToDev1Bf16NodeKind,
             QWEN27B_ROUTE_TO_DEV1_BF16_SOP);
REGISTER_SOP(qwen27b_route_to_dev1_block, qwen27b_sopdev::kRouteToDev1BlockNodeKind,
             QWEN27B_ROUTE_TO_DEV1_BLOCK_SOP);
