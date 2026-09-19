#include "kernels/op_ids.cuh"
#include "kernels/softmax.cuh"
#include <float.h>

// Row-wise softmax.
// Each thread independently processes rows from the tile. The registered
// Standard2D strategy emits one full-width job per row group for this op.
// No weight operand.
__device__ bool SoftmaxBody(tapid::TileCtx& ctx)
{
    // FP32-only: the guarded accessors return nullptr for a non-F32 operand.
    const float* in  = ctx.in(0);
    float*       out = ctx.out();
    if (in == nullptr || out == nullptr) return false;
    const ThreadLayout& t = ctx.tl;

    const uint32_t tile_height = ctx.row_end - ctx.row_beg;

    const uint32_t active_cols = ctx.N;
    for (uint32_t local_row = t.linear_id; local_row < tile_height;
         local_row += t.stride) {
    const uint32_t global_row = ctx.row_beg + local_row;
    const float* in_row  = in  + (uint64_t)global_row * ctx.in_stride;
    float*       out_row = out + (uint64_t)global_row * ctx.out_stride;

    // Pass 1: row maximum for numerical stability
    float max_val = -FLT_MAX;
    for (uint32_t c = 0; c < active_cols; c++) {
        max_val = fmaxf(max_val, in_row[c]);
    }

    // Pass 2: compute exp(x - max) and accumulate sum
    float sum = 0.f;
    for (uint32_t c = 0; c < active_cols; c++) {
        float e = expf(in_row[c] - max_val);
        out_row[c] = e;
        sum += e;
    }

    // Pass 3: normalize
    const float inv_sum = 1.f / sum;
    for (uint32_t c = 0; c < active_cols; c++) {
        out_row[c] *= inv_sum;
    }
    }

    return true;
}

namespace {

constexpr tapid::KernelDescriptor ROW_REDUCE_DESC{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::RowReduce, 0u};

}  // namespace

REGISTER_WORKER_OP(softmax, common_op::Softmax, SoftmaxBody, ROW_REDUCE_DESC);
