// Qwen3.6 RMSNorm: a self-contained client WorkerOP translation unit.
// It intentionally stays behind the public SDK boundary (tapid/*.cuh only).

#include "tapid/worker_op.cuh"

#include "qwen36_ids.cuh"

namespace {

__device__ __forceinline__ float WarpSum(float value)
{
    constexpr unsigned kFullWarp = 0xFFFFFFFFu;
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(kFullWarp, value, offset);
    }
    return value;
}

__device__ bool Qwen36RmsNormBody(tapid::TileCtx& ctx)
{
    // RowStripe1D is a correctness contract, not a performance hint: every
    // participating warp must see the complete vector whose mean square it
    // reduces. Refuse a partial-column job instead of silently normalizing it.
    if (ctx.n_in < 1u || ctx.n_wt < 1u || ctx.in(0) == nullptr ||
        ctx.weight(0) == nullptr || ctx.out() == nullptr || ctx.N == 0u ||
        ctx.tl.stride == 0u || ctx.tl.stride % warpSize != 0u ||
        ctx.K != ctx.N || ctx.col_beg != 0u || ctx.col_end != ctx.N) {
        return false;
    }

    constexpr unsigned kFullWarp = 0xFFFFFFFFu;
    const uint32_t lane = ctx.tl.linear_id & (warpSize - 1u);
    const uint32_t warp = ctx.tl.linear_id / warpSize;
    const uint32_t n_warps = ctx.tl.stride / warpSize;
    const float epsilon = ctx.params.norm.epsilon;
    const float* input = ctx.in(0);
    const float* scale = ctx.weight(0);
    float* output = ctx.out();

    for (uint32_t row = ctx.row_beg + warp; row < ctx.row_end; row += n_warps) {
        float square_sum = 0.0f;
        for (uint32_t col = lane; col < ctx.N; col += warpSize) {
            const float x = input[(uint64_t)row * ctx.in_stride + col];
            square_sum += x * x;
        }
        square_sum = WarpSum(square_sum);
        const float inv_rms = __shfl_sync(
            kFullWarp, rsqrtf(square_sum / (float)ctx.N + epsilon), 0);

        for (uint32_t col = lane; col < ctx.N; col += warpSize) {
            const float x = input[(uint64_t)row * ctx.in_stride + col];
            output[(uint64_t)row * ctx.out_stride + col] = x * inv_rms * scale[col];
        }
    }
    return true;
}

constexpr tapid::KernelDescriptor QWEN36_RMSNORM_DESC{
    /*n_inputs=*/1u,
    /*n_weights=*/1u,
    StageDependency::RowStripe,
    tapid::KernelDimRule::NormLike,
};

}  // namespace

REGISTER_WORKER_OP(qwen36_rmsnorm, qwen36::RmsNorm,
                   Qwen36RmsNormBody, QWEN36_RMSNORM_DESC);
