// models/workerop/qwen3_5_122b_moe/qwen35_gdn_gate_norm.cu
//
// Stage 5 of the GDN LinearMixer SOP: RMSNorm-gated output.
// Matches vLLM RMSNormGated(normalized_shape=head_v_dim, norm_before_gate=True,
// activation="silu"): per-head RMSNorm over head_v_dim elements, gate with SiLU(z).
//
// Input:  single buffer [scan_out(V_DIM) | z(V_DIM)]
// Weight: gate norm scale [DV], shared across value heads
// Output: gated [V_DIM]

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_5_122b_moe/mixer_contract.cuh"
#include "gdn_prefill_e2e.cuh"

namespace {

constexpr float EPS = 1e-6f;

__device__ bool GdnGateNormBody(tapid::TileCtx& ctx)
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

    const uint32_t n_rows = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols = ctx.col_end - ctx.col_beg;
    const uint32_t V_DIM  = ctx.N;
    const uint32_t K      = ctx.K;
    // Detect tail: pipeline K==2*V_DIM; golden K==2*V_DIM+2 with [NV|DV] tail
    const bool has_tail = (K != 2u * V_DIM);
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput scale(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);
    const uint32_t NV = encoded ? dims.nv :
        (has_tail ? (uint32_t)input[K - 2u] : qwen35_122b::mixer::kLinValueHeads);
    const uint32_t DV = encoded ? dims.dv :
        (has_tail ? (uint32_t)input[K - 1u] : qwen35_122b::mixer::kLinValueHeadDim);
    if (V_DIM != NV * DV || K < 2u * V_DIM) return false;

#if defined(TAPID_ROUTER_ACCUMULATION) && TAPID_ROUTER_ACCUMULATION >= 5
    // The HF 128-wide per-head mean is not vectorized along input. Each lane
    // has four independent squared values, a source-order combine and ascending
    // shuffles. HF then multiplies by rsqrt and computes SiLU as z/(1+exp(-z));
    // s/sqrt followed by z*reciprocal is only equivalent over real numbers.
    if(DV==128u && ctx.in_dtype==DType::F32 && ctx.out_dtype==DType::F32 &&
       ctx.col_beg%DV==0u && ctx.col_end%DV==0u && ctx.tl.stride%32u==0u) {
        const uint32_t lane=ctx.tl.linear_id%32u,warp=ctx.tl.linear_id/32u;
        const uint32_t warps=ctx.tl.stride/32u,heads=n_cols/DV;
        for(uint32_t item=warp;item<n_rows*heads;item+=warps) {
            const uint32_t row=ctx.row_beg+item/heads;
            const uint32_t base=ctx.col_beg+(item%heads)*DV;
            float value[4];
            #pragma unroll
            for(uint32_t i=0;i<4u;i++) {
                float x=input[(uint64_t)row*ctx.in_stride+base+lane+32u*i];
                value[i]=__fmul_rn(x,x);
            }
            float sum=__fadd_rn(__fadd_rn(__fadd_rn(value[0],value[1]),value[2]),value[3]);
            #pragma unroll
            for(uint32_t off=1u;off<32u;off*=2u)sum=__fadd_rn(sum,__shfl_down_sync(0xffffffffu,sum,off));
            sum=__shfl_sync(0xffffffffu,sum,0);
            const float inv=rsqrtf(__fadd_rn(__fmul_rn(sum,1.0f/128.0f),EPS));
            #pragma unroll
            for(uint32_t i=0;i<4u;i++) {
                const uint32_t col=base+lane+32u*i;
                float z=input[(uint64_t)row*ctx.in_stride+V_DIM+col];
                float normalized=__fmul_rn(input[(uint64_t)row*ctx.in_stride+col],inv);
                float silu=__fdiv_rn(z,__fadd_rn(1.0f,expf(-z)));
                output[(uint64_t)row*ctx.out_stride+col]=__fmul_rn(__fmul_rn(scale[col%DV],normalized),silu);
            }
        }
        return true;
    }
#endif

    for (uint32_t k = ctx.tl.linear_id; k < n_rows * n_cols; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;
        const uint32_t h = c / DV;

        // Per-head RMS over DV elements
        float sum_sq = 0.0f;
        const uint32_t head_beg = h * DV;
        for (uint32_t d = 0; d < DV; d++) {
            const float v = input[(uint64_t)r * ctx.in_stride + head_beg + d];
            sum_sq += v * v;
        }
        const float rms = sqrtf(sum_sq / (float)DV + EPS);

        const float s = input[(uint64_t)r * ctx.in_stride + c];
        const float z = input[(uint64_t)r * ctx.in_stride + V_DIM + c];
        // Qwen3.6 stores one normalized_shape=head_v_dim vector, shared by heads.
        const float w = scale[c % DV];

        output[(uint64_t)r * ctx.out_stride + c] =
            (s / rms) * w * z * (1.0f / (1.0f + expf(-z)));
    }
    return true;
}

constexpr tapid::KernelDescriptor GDN_GATE_NORM_DESC = qwen35_122b::mixer::desc::GdnGateNorm;

}  // namespace

REGISTER_WORKER_OP(qwen35_122b_gdn_gate_norm,
                   qwen35_122b::op::GdnGateNorm,
                   GdnGateNormBody,
                   GDN_GATE_NORM_DESC);
