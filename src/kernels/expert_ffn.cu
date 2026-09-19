#include "kernels/op_ids.cuh"
#include "kernels/expert_ffn.cuh"
#include "tapid/worker_op.cuh"

// ---------------------------------------------------------------------------
// Stage 0: H = SiLU(X·Wg) ⊙ (X·Wu)
// Two weight matrices accumulated in parallel, then a SwiGLU epilogue.
// ---------------------------------------------------------------------------
// FP32 entry points kept as thin wrappers: existing callers (worker bodies, the
// standalone kernel test) are unchanged, and the FP32 path is the same code the
// templates generate for <float,float,float>.
__device__ void GateUpSwiGLUTile(
    const float* X, const float* Wg, const float* Wu, float* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t)
{
    GateUpSwiGLUTileT<float, float, float>(X, Wg, Wu, H, row_beg, row_end,
                                           col_beg, col_end, K, N, t);
}

// ---------------------------------------------------------------------------
// Stage 1: Y = H·Wd  (runtime-dim GEMM; same structure as gemm.cu but K,N args).
// ---------------------------------------------------------------------------
__device__ void DownTile(
    const float* Hin, const float* Wd, float* Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t)
{
    DownTileT<float, float, float>(Hin, Wd, Y, row_beg, row_end,
                                   col_beg, col_end, K, N, t);
}

// Activations read and write at one width (emit_row refuses a converting hop).
// DenseWeight tensors are independently typed: a GateUp job may legally carry
// F32 Wg and BF16 Wu, or the reverse. Unsupported tags are refused rather than
// reinterpreted.
__device__ __forceinline__ bool FfnActivationDTypeSupported(const tapid::TileCtx& ctx)
{
    return ctx.in_dtype == ctx.out_dtype &&
           (ctx.in_dtype == DType::F32 || ctx.in_dtype == DType::BF16);
}

__device__ __forceinline__ bool FfnWeightDTypeSupported(
    const tapid::TileCtx& ctx, uint32_t index)
{
    const DType dtype = ctx.weight_dtype(index);
    return dtype == DType::F32 || dtype == DType::BF16;
}

template <typename TA, typename TC>
__device__ void RunGateUpForActivations(tapid::TileCtx& ctx)
{
    if (ctx.weight_dtype(0) == DType::F32 &&
        ctx.weight_dtype(1) == DType::F32) {
        GateUpSwiGLUTileStridedT<TA, float, float, TC>(
            ctx.in_as<TA>(0), ctx.wt_as<float>(0), ctx.wt_as<float>(1), ctx.out_as<TC>(),
            ctx.row_beg, ctx.row_end, ctx.col_beg, ctx.col_end, ctx.K, ctx.N,
            ctx.in_stride, ctx.out_stride, ctx.weight_stride, ctx.tl);
    } else if (ctx.weight_dtype(0) == DType::F32) {
        GateUpSwiGLUTileStridedT<TA, float, __nv_bfloat16, TC>(
            ctx.in_as<TA>(0), ctx.wt_as<float>(0), ctx.wt_as<__nv_bfloat16>(1),
            ctx.out_as<TC>(), ctx.row_beg, ctx.row_end, ctx.col_beg, ctx.col_end,
            ctx.K, ctx.N, ctx.in_stride, ctx.out_stride, ctx.weight_stride, ctx.tl);
    } else if (ctx.weight_dtype(1) == DType::F32) {
        GateUpSwiGLUTileStridedT<TA, __nv_bfloat16, float, TC>(
            ctx.in_as<TA>(0), ctx.wt_as<__nv_bfloat16>(0), ctx.wt_as<float>(1),
            ctx.out_as<TC>(), ctx.row_beg, ctx.row_end, ctx.col_beg, ctx.col_end,
            ctx.K, ctx.N, ctx.in_stride, ctx.out_stride, ctx.weight_stride, ctx.tl);
    } else {
        GateUpSwiGLUTileStridedT<TA, __nv_bfloat16, __nv_bfloat16, TC>(
            ctx.in_as<TA>(0), ctx.wt_as<__nv_bfloat16>(0),
            ctx.wt_as<__nv_bfloat16>(1), ctx.out_as<TC>(),
            ctx.row_beg, ctx.row_end, ctx.col_beg, ctx.col_end, ctx.K, ctx.N,
            ctx.in_stride, ctx.out_stride, ctx.weight_stride, ctx.tl);
    }
}

template <typename TA, typename TC>
__device__ void RunDownForActivations(tapid::TileCtx& ctx)
{
    if (ctx.weight_dtype(0) == DType::F32) {
        DownTileStridedT<TA, float, TC>(
            ctx.in_as<TA>(0), ctx.wt_as<float>(0), ctx.out_as<TC>(),
            ctx.row_beg, ctx.row_end, ctx.col_beg, ctx.col_end, ctx.K, ctx.N,
            ctx.in_stride, ctx.out_stride, ctx.weight_stride, ctx.tl);
    } else {
        DownTileStridedT<TA, __nv_bfloat16, TC>(
            ctx.in_as<TA>(0), ctx.wt_as<__nv_bfloat16>(0), ctx.out_as<TC>(),
            ctx.row_beg, ctx.row_end, ctx.col_beg, ctx.col_end, ctx.K, ctx.N,
            ctx.in_stride, ctx.out_stride, ctx.weight_stride, ctx.tl);
    }
}

__device__ bool GateUpSwiGLUBody(tapid::TileCtx& ctx)
{
    if (ctx.n_in < 1u || ctx.n_wt < 2u || ctx.in_[0] == nullptr ||
        ctx.wt_[0] == nullptr || ctx.wt_[1] == nullptr || ctx.out_ == nullptr) {
        return false;
    }
    if (!FfnActivationDTypeSupported(ctx) ||
        !FfnWeightDTypeSupported(ctx, 0) || !FfnWeightDTypeSupported(ctx, 1)) {
        return false;
    }

    if (ctx.in_dtype == DType::F32) RunGateUpForActivations<float, float>(ctx);
    else RunGateUpForActivations<__nv_bfloat16, __nv_bfloat16>(ctx);
    return true;
}

__device__ bool DownBody(tapid::TileCtx& ctx)
{
    if (ctx.n_in < 1u || ctx.n_wt < 1u || ctx.in_[0] == nullptr ||
        ctx.wt_[0] == nullptr || ctx.out_ == nullptr) {
        return false;
    }
    if (!FfnActivationDTypeSupported(ctx) || !FfnWeightDTypeSupported(ctx, 0)) {
        return false;
    }

    if (ctx.in_dtype == DType::F32) RunDownForActivations<float, float>(ctx);
    else RunDownForActivations<__nv_bfloat16, __nv_bfloat16>(ctx);
    return true;
}

namespace {

constexpr tapid::KernelDescriptor GATEUP_DESC{
    1u, 2u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, (uint32_t)EXPERT_FFN_GATEUP_SMEM_BYTES,
    128u, 256u, 16384u};

constexpr tapid::KernelDescriptor DOWN_DESC{
    1u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, (uint32_t)EXPERT_FFN_DOWN_SMEM_BYTES,
    128u, 256u, 16384u,
    /*expert_matrix_base=*/2u};  // packed [gate | up | down]: Down reads matrix 2

}  // namespace

REGISTER_WORKER_OP(gate_up_swiglu, common_op::GateUpSwiGLU, GateUpSwiGLUBody, GATEUP_DESC);
REGISTER_WORKER_OP(down, common_op::Down, DownBody, DOWN_DESC);
