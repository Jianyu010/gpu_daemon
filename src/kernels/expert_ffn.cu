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

// Supported storage combinations (issue #71 step 5). Three, not nine: activations
// read and write at one width (emit_row refuses a converting hop), and the weight
// pool has its own dtype. The mixed row is the one the Qwen port actually wants --
// BF16 weights halve the resident 100 GiB while activations stay FP32.
//
//   activations   weights   note
//   F32           F32       the shipped path, byte-identical to before
//   F32           BF16      weight-memory win, full-precision activations
//   BF16          BF16      full BF16 storage
//
// Anything else returns false rather than reinterpreting bytes. A body that
// guesses is the failure mode this whole migration exists to remove.
__device__ __forceinline__ bool FfnDTypeSupported(const tapid::TileCtx& ctx)
{
    const bool act_ok = (ctx.in_dtype == ctx.out_dtype) &&
                        (ctx.in_dtype == DType::F32 || ctx.in_dtype == DType::BF16);
    const bool wt_ok  = (ctx.wt_dtype == DType::F32 || ctx.wt_dtype == DType::BF16);
    // BF16 activations with FP32 weights is legal but pointless (no memory saved on
    // the big operand), and it doubles the instantiation count. Not offered.
    const bool combo_ok = !(ctx.in_dtype == DType::BF16 && ctx.wt_dtype == DType::F32);
    return act_ok && wt_ok && combo_ok;
}

__device__ bool GateUpSwiGLUBody(tapid::TileCtx& ctx)
{
    if (ctx.n_in < 1u || ctx.n_wt < 2u || ctx.in_[0] == nullptr ||
        ctx.wt_[0] == nullptr || ctx.wt_[1] == nullptr || ctx.out_ == nullptr) {
        return false;
    }
    if (!FfnDTypeSupported(ctx)) return false;

    if (ctx.in_dtype == DType::F32 && ctx.wt_dtype == DType::F32) {
        GateUpSwiGLUTileStridedT<float, float, float>(
            ctx.in_as<float>(0), ctx.wt_as<float>(0), ctx.wt_as<float>(1), ctx.out_as<float>(),
            ctx.row_beg, ctx.row_end, ctx.col_beg, ctx.col_end, ctx.K, ctx.N,
            ctx.in_stride, ctx.out_stride, ctx.weight_stride, ctx.tl);
    } else if (ctx.in_dtype == DType::F32) {          // BF16 weights, FP32 activations
        GateUpSwiGLUTileStridedT<float, __nv_bfloat16, float>(
            ctx.in_as<float>(0), ctx.wt_as<__nv_bfloat16>(0), ctx.wt_as<__nv_bfloat16>(1),
            ctx.out_as<float>(),
            ctx.row_beg, ctx.row_end, ctx.col_beg, ctx.col_end, ctx.K, ctx.N,
            ctx.in_stride, ctx.out_stride, ctx.weight_stride, ctx.tl);
    } else {                                          // all BF16
        GateUpSwiGLUTileStridedT<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>(
            ctx.in_as<__nv_bfloat16>(0), ctx.wt_as<__nv_bfloat16>(0),
            ctx.wt_as<__nv_bfloat16>(1), ctx.out_as<__nv_bfloat16>(),
            ctx.row_beg, ctx.row_end, ctx.col_beg, ctx.col_end, ctx.K, ctx.N,
            ctx.in_stride, ctx.out_stride, ctx.weight_stride, ctx.tl);
    }
    return true;
}

__device__ bool DownBody(tapid::TileCtx& ctx)
{
    if (ctx.n_in < 1u || ctx.n_wt < 1u || ctx.in_[0] == nullptr ||
        ctx.wt_[0] == nullptr || ctx.out_ == nullptr) {
        return false;
    }
    if (!FfnDTypeSupported(ctx)) return false;

    if (ctx.in_dtype == DType::F32 && ctx.wt_dtype == DType::F32) {
        DownTileStridedT<float, float, float>(
            ctx.in_as<float>(0), ctx.wt_as<float>(0), ctx.out_as<float>(),
            ctx.row_beg, ctx.row_end, ctx.col_beg, ctx.col_end, ctx.K, ctx.N,
            ctx.in_stride, ctx.out_stride, ctx.weight_stride, ctx.tl);
    } else if (ctx.in_dtype == DType::F32) {
        DownTileStridedT<float, __nv_bfloat16, float>(
            ctx.in_as<float>(0), ctx.wt_as<__nv_bfloat16>(0), ctx.out_as<float>(),
            ctx.row_beg, ctx.row_end, ctx.col_beg, ctx.col_end, ctx.K, ctx.N,
            ctx.in_stride, ctx.out_stride, ctx.weight_stride, ctx.tl);
    } else {
        DownTileStridedT<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>(
            ctx.in_as<__nv_bfloat16>(0), ctx.wt_as<__nv_bfloat16>(0),
            ctx.out_as<__nv_bfloat16>(),
            ctx.row_beg, ctx.row_end, ctx.col_beg, ctx.col_end, ctx.K, ctx.N,
            ctx.in_stride, ctx.out_stride, ctx.weight_stride, ctx.tl);
    }
    return true;
}

namespace {

constexpr tapid::KernelDescriptor GATEUP_DESC{
    1u, 2u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike};

constexpr tapid::KernelDescriptor DOWN_DESC{
    1u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike};

}  // namespace

REGISTER_WORKER_OP(gate_up_swiglu, FuncType::GateUpSwiGLU, GateUpSwiGLUBody, GATEUP_DESC);
REGISTER_WORKER_OP(down, FuncType::Down, DownBody, DOWN_DESC);
