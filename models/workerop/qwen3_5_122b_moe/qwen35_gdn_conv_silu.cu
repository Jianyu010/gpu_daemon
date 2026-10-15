// models/workerop/qwen3_5_122b_moe/qwen35_gdn_conv_silu.cu
//
// Stage 2 of the GDN LinearMixer SOP.
// Pipeline input:  [qkv(QKV_DIM) | z(V_DIM) | ba(2*NV)]  = [rows, K]
//                  real: [10240 | 6144 | 96] = 16480
// Weight:          conv kernel [QKV_DIM, 4] — depthwise, one 4-tap filter per channel
// Output:          [conv_qkv(QKV_DIM) | z(V_DIM) | ba(2*NV)]  = [rows, K]
//
// Operation:
//   cols [0, QKV_DIM): causal depthwise conv1d(width=4) + SiLU
//   cols [QKV_DIM, K): pass through unchanged
//
// NOTE: dim_rule=Identity sets ctx.weight_stride=K, but the conv weight has only
// 4 columns. This body hardcodes CONV_WIDTH=4 for weight indexing.

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_5_122b_moe/mixer_contract.cuh"
#include "gdn_prefill_e2e.cuh"

namespace {

constexpr uint32_t CONV_WIDTH = qwen35_122b::mixer::kLinConvWidth;  // 4

__device__ bool GdnConvSiLUBody(tapid::TileCtx& ctx)
{
    const bool encoded =
        qwen35_122b::mixer::gdn_e2e::HasEncodedDims(ctx.params.extended.metadata);
    qwen35_122b::mixer::gdn_e2e::Dims dims{};
    if (ctx.in_[0] == nullptr || ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 1u)) {
        return false;
    }
    if (encoded && !qwen35_122b::mixer::gdn_e2e::DecodeParams(
                       ctx.params.extended.metadata, &dims)) return false;

    const uint32_t n_rows  = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols  = ctx.col_end - ctx.col_beg;
    const uint32_t QKV_DIM = encoded
        ? 2u * dims.nk * dims.dk + dims.nv * dims.dv
        : qwen35_122b::mixer::kLinQkvDim;
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput conv_weight(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);

    for (uint32_t k = ctx.tl.linear_id; k < n_rows * n_cols; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;

        if (c < QKV_DIM) {
            // Causal depthwise conv: output[r] sees input[r-3..r].
            float acc = 0.0f;
            for (uint32_t tap = 0; tap < CONV_WIDTH; tap++) {
                const int src_row = (int)r - (int)(CONV_WIDTH - 1 - tap);
                if (src_row >= 0) {
                    acc += input[(uint64_t)src_row * ctx.in_stride + c]
                         * conv_weight[(uint64_t)c * CONV_WIDTH + tap];
                }
            }
            // SiLU: x * sigmoid(x)
            output[(uint64_t)r * ctx.out_stride + c] =
#if defined(TAPID_GDN_HF_OPERANDS) && TAPID_GDN_HF_OPERANDS
                __fdiv_rn(acc,__fadd_rn(1.0f,expf(-acc)));
#else
                acc * (1.0f / (1.0f + expf(-acc)));
#endif
        } else {
            // Pass through: z, ba
            output[(uint64_t)r * ctx.out_stride + c] =
                input[(uint64_t)r * ctx.in_stride + c];
        }
    }
    return true;
}

constexpr tapid::KernelDescriptor GDN_CONV_SILU_DESC{
    1u, 1u, StageDependency::FullBarrier, tapid::KernelDimRule::Identity};

}  // namespace

REGISTER_WORKER_OP(qwen35_122b_gdn_conv_silu,
                   qwen35_122b::op::GdnConvSiLU,
                   GdnConvSiLUBody,
                   GDN_CONV_SILU_DESC);
