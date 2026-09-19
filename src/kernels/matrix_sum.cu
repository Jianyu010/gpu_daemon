#include "kernels/op_ids.cuh"
#include "kernels/matrix_sum.cuh"

__device__ bool MatrixSumBody(tapid::TileCtx& ctx)
{
    // FP32-only: the guarded accessors return nullptr for a non-F32 operand.
    const float* in  = ctx.in(0);
    const float* wt  = ctx.weight(0);
    float*       out = ctx.out();
    if (in == nullptr || out == nullptr || wt == nullptr) return false;
    const ThreadLayout& t = ctx.tl;

    const uint32_t tile_row_offset = ctx.row_beg;
    const uint32_t tile_col_offset = ctx.col_beg;
    const uint32_t tile_height     = ctx.row_end - ctx.row_beg;
    const uint32_t tile_width      = ctx.col_end - ctx.col_beg;

    const uint64_t tile_elements = (uint64_t)tile_height * tile_width;
    for (uint64_t linear = t.linear_id; linear < tile_elements; linear += t.stride) {
        const uint32_t local_row = (uint32_t)(linear / tile_width);
        const uint32_t local_col = (uint32_t)(linear % tile_width);
        const uint32_t global_row = tile_row_offset + local_row;
        const uint32_t global_col = tile_col_offset + local_col;
        const uint64_t in_idx = (uint64_t)global_row * ctx.in_stride + global_col;
        const uint64_t out_idx = (uint64_t)global_row * ctx.out_stride + global_col;
        const uint64_t wt_idx = (uint64_t)global_row * ctx.weight_stride + global_col;
        out[out_idx] = in[in_idx] + wt[wt_idx];
    }

    return true;
}

namespace {

constexpr tapid::KernelDescriptor EXPERT_ELEMENTWISE_DESC{
    1u, 1u, StageDependency::TileLocal, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::ExpertMatrix, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u};

}  // namespace

REGISTER_WORKER_OP(matrix_sum, common_op::MatrixSum, MatrixSumBody, EXPERT_ELEMENTWISE_DESC);
