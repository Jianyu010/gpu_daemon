// tests/qwen27b_ops/gdn_conv_silu.cu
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
#include "models/qwen27b_contract.cuh"

namespace {

constexpr uint32_t CONV_WIDTH = qwen27b::kLinConvWidth;  // 4

__device__ bool GdnConvSiLUBody(tapid::TileCtx& ctx)
{
    if (ctx.in(0) == nullptr || ctx.weight(0) == nullptr || ctx.out() == nullptr) {
        return false;
    }

    const uint32_t n_rows  = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols  = ctx.col_end - ctx.col_beg;
    const uint32_t QKV_DIM = qwen27b::kLinQkvDim;  // 10240 (real); tiny golden has 160

    for (uint32_t k = ctx.tl.linear_id; k < n_rows * n_cols; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;

        if (c < QKV_DIM) {
            // Causal depthwise conv: output[r] sees input[r-3..r].
            float acc = 0.0f;
            for (uint32_t tap = 0; tap < CONV_WIDTH; tap++) {
                const int src_row = (int)r - (int)(CONV_WIDTH - 1 - tap);
                if (src_row >= 0) {
                    acc += ctx.in(0)[(uint64_t)src_row * ctx.in_stride + c]
                         * ctx.weight(0)[(uint64_t)c * CONV_WIDTH + tap];
                }
            }
            // SiLU: x * sigmoid(x)
            ctx.out()[(uint64_t)r * ctx.out_stride + c] =
                acc * (1.0f / (1.0f + expf(-acc)));
        } else {
            // Pass through: z, ba
            ctx.out()[(uint64_t)r * ctx.out_stride + c] =
                ctx.in(0)[(uint64_t)r * ctx.in_stride + c];
        }
    }
    return true;
}

constexpr tapid::KernelDescriptor GDN_CONV_SILU_DESC{
    1u, 1u, StageDependency::FullBarrier, tapid::KernelDimRule::Identity};

}  // namespace

REGISTER_WORKER_OP(qwen27b_gdn_conv_silu,
                   qwen27b::op::GdnConvSiLU,
                   GdnConvSiLUBody,
                   GDN_CONV_SILU_DESC);
