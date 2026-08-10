// tests/qwen27b_ops/rmsnorm_workerop.cu
//
// RMSNorm WorkerOP for the Qwen3.6-27B port (Intern B, task B1).
//
// Kernel-developer surface: this TU includes ONLY public `tapid/*.cuh` headers
// plus the frozen contract header `models/qwen27b_contract.cuh`. It must keep
// passing `bash tests/sdk_boundary_lint.sh --extra-dropin-dir tests/qwen27b_ops`.
//
// NOTE: issue #70 — `tapid/worker_op.cuh` uses `printf` without `<cstdio>`, so a
// minimal SDK-only TU fails to compile until that core fix lands. The include
// below is the documented workaround; remove it once #70 is merged.
#include <cstdio>

#include "tapid/worker_op.cuh"
#include "models/qwen27b_contract.cuh"

namespace {

// F32 warp-per-row RMSNorm:
//   y[r,c] = x[r,c] * rsqrt(mean(x[r,:]^2) + eps) * weight[c]
//
// Each warp owns one row and reduces across its 32 lanes with warp shuffles
// (full mask). A row that straddles multiple column tiles would see only part
// of the vector, so the body refuses a partial-column job rather than silently
// computing a wrong statistic. For the tiny golden tier (hidden=128 ==
// COL_DIM_PER_BLOCK) the harness launches exactly one column tile per row, so
// every warp sees the complete vector.
//
// Accumulation is F32 (week-1 discipline; Qwen3.6 sets mamba_ssm_dtype=f32).
__device__ __forceinline__ float WarpSum(float v)
{
    constexpr unsigned kFull = 0xFFFFFFFFu;
    for (int off = warpSize / 2; off > 0; off /= 2) {
        v += __shfl_down_sync(kFull, v, off);
    }
    return v;
}

__device__ bool RmsNormBody(tapid::TileCtx& ctx)
{
    // A partial-column job would normalize over only part of the row — refuse
    // it instead of producing a plausible-but-wrong result.
    if (ctx.in(0) == nullptr || ctx.weight(0) == nullptr || ctx.out() == nullptr ||
        ctx.N == 0u || ctx.K != ctx.N || ctx.col_beg != 0u || ctx.col_end != ctx.N ||
        ctx.tl.stride == 0u || ctx.tl.stride % warpSize != 0u) {
        return false;
    }

    constexpr unsigned kFull = 0xFFFFFFFFu;
    const uint32_t lane  = ctx.tl.linear_id & (warpSize - 1u);
    const uint32_t warp  = ctx.tl.linear_id / warpSize;
    const uint32_t n_warps = ctx.tl.stride / warpSize;
    const float    eps     = 1.0e-6f;                 // Qwen3.6 rms_norm_eps
    const float*   x       = ctx.in(0);
    const float*   scale   = ctx.weight(0);
    float*         out     = ctx.out();

    for (uint32_t row = ctx.row_beg + warp; row < ctx.row_end; row += n_warps) {
        float sq = 0.0f;
        for (uint32_t c = lane; c < ctx.N; c += warpSize) {
            const float v = x[(uint64_t)row * ctx.in_stride + c];
            sq += v * v;
        }
        sq = WarpSum(sq);
        const float inv_rms = __shfl_sync(kFull, rsqrtf(sq / (float)ctx.N + eps), 0);

        for (uint32_t c = lane; c < ctx.N; c += warpSize) {
            const float v = x[(uint64_t)row * ctx.in_stride + c];
            out[(uint64_t)row * ctx.out_stride + c] = v * inv_rms * scale[c];
        }
    }
    return true;
}

}  // namespace

// The descriptor is FROZEN in the contract header §4 (do not edit it here):
//   {1 input, 1 weight, RowStripe, Identity}
// RowStripe: the next stage waits for all columns of the row (the norm must
//   finish before anything consumes it).
// Identity: cols = inner_K = tile_k (in/out share the hidden width).
REGISTER_WORKER_OP(qwen27b_rmsnorm,
                   qwen27b::op::RmsNorm,
                   RmsNormBody,
                   qwen27b::desc::RmsNorm);
