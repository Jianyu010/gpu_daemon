// WorkerOP half of the chained-GEMV orchestration experiment.
//
// The body is a thin adapter: it unpacks TileCtx into gemv_chain::TileArgs and
// calls the SAME device function the standalone baseline kernels call. There
// is deliberately no math here, so "TAPID is slower" can never be explained
// by a different GEMV.

#include "tapid/worker_op.cuh"
#include "kernels/gemv_chain_tile.cuh"
#include "gemv_chain_ids.cuh"

namespace {

__device__ bool GemvChainBody(tapid::TileCtx& ctx)
{
    if (ctx.in_[0] == nullptr || ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        ctx.in_dtype != DType::F32 || ctx.out_dtype != DType::F32 ||
        ctx.weight_dtype(0) != DType::F32 ||
        ctx.K == 0u || ctx.N == 0u) {
        return false;
    }

    extern __shared__ float smem[];
    const gemv_chain::TileArgs args{
        static_cast<const float*>(ctx.in_[0]),
        static_cast<const float*>(ctx.wt_[0]),
        static_cast<float*>(ctx.out_),
        ctx.in_stride,
        ctx.weight_stride,
        ctx.out_stride,
        ctx.K,
        ctx.row_beg, ctx.row_end,
        ctx.col_beg, ctx.col_end};
    gemv_chain::Tile(args, smem, ctx.tl.linear_id);
    return true;
}

// FullBarrier is the point of the experiment: the next GEMV may not touch a
// single output column until the whole previous GEMV has landed. RowStripe
// would let the graph overlap stages, which is exactly the "row stripe
// unblocks one row in the next GEMV" gimmick this run is meant to exclude.
// GemmLike is the dim rule: rows tile the M axis, columns tile the N axis.
constexpr tapid::KernelDescriptor kGemvChainDesc{
    1u, 1u, StageDependency::FullBarrier, tapid::KernelDimRule::GemmLike};

}  // namespace

REGISTER_WORKER_OP(gemv_chain_sgemv,
                   gemv_chain::kGemvChainOp,
                   GemvChainBody,
                   kGemvChainDesc);
