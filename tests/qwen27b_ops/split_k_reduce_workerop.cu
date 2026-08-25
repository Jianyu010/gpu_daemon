// Deterministic reduction for issue #143's split-K MLP down projection.
// Split jobs write FP32 partial planes into the recycled RMSNorm scratch; this
// stage sums planes in ascending slice order and adds the original residual.

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "tapid/weights.cuh"
#include "models/qwen27b_contract.cuh"

namespace {

__device__ bool SplitKReduceBody(tapid::TileCtx& ctx)
{
    if (ctx.n_in < 2u || ctx.in_[0] == nullptr || ctx.in_[1] == nullptr ||
        ctx.out_ == nullptr || ctx.N == 0u || ctx.tl.stride == 0u) {
        return false;
    }

    const uint32_t n_slices =
        tapid::UnpackSplitK(ctx.params.weights.weight_roles);
    // The split strategy deliberately falls back to one ordinary DownAccum
    // job per output tile above 128 rows. JobDecoder sends that stage straight
    // to the sink, so this final stage is a synchronization-only no-op there.
    if (ctx.row_end > ROW_DIM_PER_BLOCK || n_slices <= 1u) {
        return true;
    }
    if (n_slices > 8u || (uint64_t)n_slices * ctx.row_end > N_ROWS_BUFFER) {
        return false;
    }

    const float* partials = static_cast<const float*>(ctx.in_[0]);
    const tapid::RuntimeInput residual(ctx.in_[1], ctx.in_dtype);
    const tapid::RuntimeOutput out(ctx.out_, ctx.out_dtype);
    const uint32_t tile_height = ctx.row_end - ctx.row_beg;
    const uint32_t tile_width = ctx.col_end - ctx.col_beg;
    const uint64_t tile_elements = (uint64_t)tile_height * tile_width;

    for (uint64_t linear = ctx.tl.linear_id;
         linear < tile_elements; linear += ctx.tl.stride) {
        const uint32_t local_row = (uint32_t)(linear / tile_width);
        const uint32_t local_col = (uint32_t)(linear % tile_width);
        const uint32_t row = ctx.row_beg + local_row;
        const uint32_t col = ctx.col_beg + local_col;
        float sum = 0.0f;
        for (uint32_t slice = 0u; slice < n_slices; slice++) {
            const uint64_t partial_row = (uint64_t)slice * ctx.row_end + row;
            sum += partials[partial_row * ctx.in_stride + col];
        }
        const uint64_t out_idx = (uint64_t)row * ctx.out_stride + col;
        out[out_idx] = sum + residual[out_idx];
    }
    return true;
}

}  // namespace

REGISTER_WORKER_OP(qwen27b_split_k_reduce,
                   qwen27b::op::SplitKReduce,
                   SplitKReduceBody,
                   qwen27b::desc::SplitKReduce);
