// models/workerop/qwen3_5_122b_moe/qwen35_rmsnorm_workerop.cu
//
// RMSNorm WorkerOP for the Qwen3.5-122B port (Intern B, task B1).
//
// Kernel-developer surface: this TU includes ONLY public `tapid/*.cuh` headers
// plus the frozen contract header `models/model_assembly/qwen3_5_122b_moe/mixer_contract.cuh`. It must keep
// passing `bash tests/ut/source_contracts/sdk_boundary_lint.sh --extra-dropin-dir models/workerop/qwen3_6_27b_dense`.

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_5_122b_moe/mixer_contract.cuh"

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

// Lane load depth. A lane's column loop strides by warpSize with a runtime
// trip count, so written as one load per iteration it can neither unroll nor
// pipeline: ONE load in flight per lane, 160 round trips per 5120-wide row (the
// #140 staging defect). Issuing U loads per iteration keeps U in flight. The
// arithmetic -- the lane's sum order and the (v * inv_rms) * scale product --
// is unchanged, so the output is bit-identical to the one-load loop.
constexpr uint32_t kLaneLoadDepth = 16u;

__device__ __forceinline__ float LoadScale(const float* p, uint32_t i) { return p[i]; }
__device__ __forceinline__ float LoadScale(const __nv_bfloat16* p, uint32_t i)
{
    return __bfloat162float(p[i]);
}

// One row, one lane, F32 activations. Collective (warp shuffles): every lane of
// the warp must call it for the same row.
template <typename TS>
__device__ __forceinline__ void RmsNormRowF32(
    const float* x, uint64_t xrow, const TS* scale, float* y, uint64_t yrow,
    uint32_t N, uint32_t lane, float eps)
{
    constexpr unsigned kFull = 0xFFFFFFFFu;
    constexpr uint32_t U = kLaneLoadDepth;
    const uint32_t step = (uint32_t)warpSize;
#if defined(TAPID_ROUTER_ACCUMULATION) && TAPID_ROUTER_ACCUMULATION >= 3
    // MoE reference-arithmetic candidate: PyTorch's contiguous FP32 reduction
    // vectorizes widths >128 into four independent accumulators per lane,
    // then combines in source order and shuffles at offsets 1,2,4,8,16.
    // Match pow(2), mean and multiply rounding explicitly. Other model builds
    // and unsupported vector widths retain their original arithmetic.
    if(N>128u && N%4u==0u) {
        float values[4]={};
        for(uint32_t base=4u*lane;base<N;base+=128u) {
            #pragma unroll
            for(uint32_t i=0;i<4u;i++) {
                float value=x[xrow+base+i];
                values[i]=__fadd_rn(values[i],__fmul_rn(value,value));
            }
        }
        float total=__fadd_rn(__fadd_rn(__fadd_rn(values[0],values[1]),values[2]),values[3]);
        #pragma unroll
        for(uint32_t offset=1u;offset<32u;offset*=2u)
            total=__fadd_rn(total,__shfl_down_sync(kFull,total,offset));
        total=__shfl_sync(kFull,total,0);
        float inv=rsqrtf(__fadd_rn(__fmul_rn(total,__fdiv_rn(1.0f,(float)N)),eps));
        for(uint32_t col=lane;col<N;col+=32u)
            y[yrow+col]=__fmul_rn(__fmul_rn(x[xrow+col],inv),LoadScale(scale,col));
        return;
    }
#endif
    float sq = 0.0f;
    uint32_t c = lane;
    for (; c + (U - 1u) * step < N; c += U * step) {
        float v[U];
        #pragma unroll
        for (uint32_t u = 0u; u < U; u++) v[u] = x[xrow + c + u * step];
        #pragma unroll
        for (uint32_t u = 0u; u < U; u++) sq += v[u] * v[u];
    }
    for (; c < N; c += step) {
        const float v = x[xrow + c];
        sq += v * v;
    }
    sq = WarpSum(sq);
    const float inv_rms = __shfl_sync(kFull, rsqrtf(sq / (float)N + eps), 0);

    c = lane;
    for (; c + (U - 1u) * step < N; c += U * step) {
        float v[U];
        float w[U];
        #pragma unroll
        for (uint32_t u = 0u; u < U; u++) {
            v[u] = x[xrow + c + u * step];
            w[u] = LoadScale(scale, c + u * step);
        }
        #pragma unroll
        for (uint32_t u = 0u; u < U; u++) y[yrow + c + u * step] = v[u] * inv_rms * w[u];
    }
    for (; c < N; c += step) {
        y[yrow + c] = x[xrow + c] * inv_rms * LoadScale(scale, c);
    }
}

__device__ bool RmsNormBody(tapid::TileCtx& ctx)
{
    // A partial-column job would normalize over only part of the row — refuse
    // it instead of producing a plausible-but-wrong result.
    if (ctx.in_[0] == nullptr || ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 1u) ||
        ctx.N == 0u || ctx.K != ctx.N || ctx.col_beg != 0u || ctx.col_end != ctx.N ||
        ctx.tl.stride == 0u || ctx.tl.stride % warpSize != 0u) {
        return false;
    }

    constexpr unsigned kFull = 0xFFFFFFFFu;
    const uint32_t lane  = ctx.tl.linear_id & (warpSize - 1u);
    const uint32_t warp  = ctx.tl.linear_id / warpSize;
    const uint32_t n_warps = ctx.tl.stride / warpSize;
    const float    eps     = 1.0e-6f;                 // Qwen3.6 rms_norm_eps
    const tapid::RuntimeInput x(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput scale(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeOutput out(ctx.out_, ctx.out_dtype);

    if (ctx.in_dtype == DType::F32 && ctx.out_dtype == DType::F32 &&
        (scale.dtype() == DType::F32 || scale.dtype() == DType::BF16)) {
        const float* xf = x.raw_as<float>();
        float* yf = static_cast<float*>(ctx.out_);
        if (scale.dtype() == DType::BF16) {
            const __nv_bfloat16* sb = scale.raw_as<__nv_bfloat16>();
            for (uint32_t row = ctx.row_beg + warp; row < ctx.row_end; row += n_warps) {
                RmsNormRowF32(xf, (uint64_t)row * ctx.in_stride, sb, yf,
                              (uint64_t)row * ctx.out_stride, ctx.N, lane, eps);
            }
        } else {
            const float* sf = scale.raw_as<float>();
            for (uint32_t row = ctx.row_beg + warp; row < ctx.row_end; row += n_warps) {
                RmsNormRowF32(xf, (uint64_t)row * ctx.in_stride, sf, yf,
                              (uint64_t)row * ctx.out_stride, ctx.N, lane, eps);
            }
        }
        return true;
    }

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
REGISTER_WORKER_OP(qwen35_122b_rmsnorm,
                   qwen35_122b::op::RmsNorm,
                   RmsNormBody,
                   qwen35_122b::mixer::desc::RmsNorm);
