// models/workerop/qwen3_5_122b_moe/qwen35_gdn_scan_prep.cu
//
// Stage 3 of the GDN LinearMixer SOP: L2-norm q/k + compute g,beta from ba.
// Input:  [conv_qkv(QKV_DIM) | z(V_DIM) | ba(2*NV)]  + optional tail dims
// Weights: wt(0)=A_log[NV], wt(1)=dt_bias[NV]
// Output: [qkv_normed(QKV_DIM) | z(V_DIM) | g(NV) | beta(NV) | NK | DK | NV | DV]

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_5_122b_moe/mixer_contract.cuh"
#include "gdn_prefill_e2e.cuh"

namespace {

static constexpr uint32_t BARE_K  = qwen35_122b::mixer::kLinQkvDim + qwen35_122b::mixer::kLinVDim + 2u * qwen35_122b::mixer::kLinValueHeads;
static constexpr float    EPS     = 1e-6f;

__device__ float sigmoid(float x)       { return 1.0f / (1.0f + expf(-x)); }
__device__ float softplus(float x) {
#if defined(TAPID_GDN_HF_OPERANDS) && TAPID_GDN_HF_OPERANDS
    return (x > 20.0f) ? x : log1pf(expf(x));
#else
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
#endif
}

__device__ bool GdnScanPrepBody(tapid::TileCtx& ctx)
{
    const bool encoded =
        qwen35_122b::mixer::gdn_e2e::HasEncodedDims(ctx.params.extended.metadata);
    qwen35_122b::mixer::gdn_e2e::Dims encoded_dims{};
    if (ctx.in_[0] == nullptr || ctx.wt_[0] == nullptr ||
        ctx.wt_[1] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 2u) ||
        (encoded && !qwen35_122b::mixer::gdn_e2e::DecodeParams(
                        ctx.params.extended.metadata, &encoded_dims))) return false;
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput a_log(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeInput dt_bias(ctx.wt_[1], ctx.weight_dtype(1));
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);

    const uint32_t n_rows  = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols  = ctx.col_end - ctx.col_beg;
    const uint32_t row_beg = ctx.row_beg;
    const uint32_t K       = ctx.K;

    const bool has_tail = (K != BARE_K);
    const uint32_t NK = has_tail ? (uint32_t)input[K - 4u] : qwen35_122b::mixer::kLinKeyHeads;
    const uint32_t DK = has_tail ? (uint32_t)input[K - 3u] : qwen35_122b::mixer::kLinKeyHeadDim;
    const uint32_t NV = has_tail ? (uint32_t)input[K - 2u] : qwen35_122b::mixer::kLinValueHeads;
    const uint32_t DV = has_tail ? (uint32_t)input[K - 1u] : qwen35_122b::mixer::kLinValueHeadDim;
    if (encoded && (NK != encoded_dims.nk || DK != encoded_dims.dk ||
                    NV != encoded_dims.nv || DV != encoded_dims.dv)) return false;
    const uint32_t QKV_DIM = NK*DK + NK*DK + NV*DV;
    const uint32_t V_DIM   = NV * DV;

    // L2 norm: shared memory [n_rows*NK] each
    extern __shared__ float smem[];
    float* q_norm_inv = smem;
    float* k_norm_inv = q_norm_inv + n_rows * NK;

    const uint32_t tid   = ctx.tl.linear_id;
    const uint32_t n_thr = ctx.tl.stride;

    // ---- compute per-head L2 norms (use local row index) ----
#if defined(TAPID_GDN_HF_OPERANDS) && TAPID_GDN_HF_OPERANDS
    if(DK==128u && ctx.in_dtype==DType::F32 && n_thr%32u==0u) {
        const uint32_t lane=tid%32u,warp=tid/32u,warps=n_thr/32u;
        for(uint32_t i=warp;i<n_rows*NK;i+=warps) {
            const uint32_t gr=row_beg+i/NK,hk=i%NK;
            float qv[4],kv[4];
            #pragma unroll
            for(uint32_t j=0;j<4u;j++) {
                float q=input[(uint64_t)gr*ctx.in_stride+hk*DK+lane+32u*j];
                float k=input[(uint64_t)gr*ctx.in_stride+NK*DK+hk*DK+lane+32u*j];
                qv[j]=__fmul_rn(q,q);kv[j]=__fmul_rn(k,k);
            }
            float qs=__fadd_rn(__fadd_rn(__fadd_rn(qv[0],qv[1]),qv[2]),qv[3]);
            float ks=__fadd_rn(__fadd_rn(__fadd_rn(kv[0],kv[1]),kv[2]),kv[3]);
            #pragma unroll
            for(uint32_t off=1u;off<32u;off*=2u) {
                qs=__fadd_rn(qs,__shfl_down_sync(0xffffffffu,qs,off));
                ks=__fadd_rn(ks,__shfl_down_sync(0xffffffffu,ks,off));
            }
            if(lane==0u) {
                q_norm_inv[i]=rsqrtf(__fadd_rn(qs,EPS));
                k_norm_inv[i]=rsqrtf(__fadd_rn(ks,EPS));
            }
        }
    } else
#endif
    for (uint32_t i = tid; i < n_rows * NK; i += n_thr) {
        const uint32_t local_r = i / NK;
        const uint32_t hk      = i % NK;
        const uint32_t gr      = row_beg + local_r;    // global row
        float sq_q = 0.0f, sq_k = 0.0f;
        for (uint32_t d = 0; d < DK; d++) {
            const float q = input[(uint64_t)gr * ctx.in_stride + hk * DK + d];
            const float kval = input[(uint64_t)gr * ctx.in_stride + NK * DK + hk * DK + d];
            sq_q += q * q;
            sq_k += kval * kval;
        }
        q_norm_inv[i] = rsqrtf(sq_q + EPS);
        k_norm_inv[i] = rsqrtf(sq_k + EPS);
    }
    __syncthreads();

    // ---- write output (use local row for smem, global row for I/O) ----
    const uint32_t ba_col = QKV_DIM + V_DIM;
    for (uint32_t k = tid; k < n_rows * n_cols; k += n_thr) {
        const uint32_t local_r = k / n_cols;         // 0..n_rows-1
        const uint32_t c       = ctx.col_beg + k % n_cols;
        const uint32_t gr      = row_beg + local_r;  // global row

        float val;
        if (c < QKV_DIM) {
            val = input[(uint64_t)gr * ctx.in_stride + c];
            if (c < NK * DK) {
                val *= q_norm_inv[local_r * NK + c / DK];
            } else if (c < 2u * NK * DK) {
                val *= k_norm_inv[local_r * NK + (c - NK * DK) / DK];
            }
        } else if (c < QKV_DIM + V_DIM) {
            val = input[(uint64_t)gr * ctx.in_stride + c];  // z: copy
        } else if (c < QKV_DIM + V_DIM + 2u * NV) {
            const uint32_t off = c - (QKV_DIM + V_DIM);
            if (off < NV) {
                val = -expf(a_log[off]) *
                      softplus(input[(uint64_t)gr * ctx.in_stride + ba_col + NV + off] +
                               dt_bias[off]);
            } else {
                val = sigmoid(input[(uint64_t)gr * ctx.in_stride + ba_col + (off - NV)]);
            }
        } else {
            // tail dims: [NK | DK | NV | DV]
            switch (c - (QKV_DIM + V_DIM + 2u * NV)) {
                case 0: val = (float)NK; break;
                case 1: val = (float)DK; break;
                case 2: val = (float)NV; break;
                default: val = (float)DV; break;
            }
        }
        output[(uint64_t)gr * ctx.out_stride + c] = val;
    }
    return true;
}

constexpr tapid::KernelDescriptor GDN_SCAN_PREP_DESC = qwen35_122b::mixer::desc::GdnScanPrep;

}  // namespace

REGISTER_WORKER_OP(qwen35_122b_gdn_scan_prep,
                   qwen35_122b::op::GdnScanPrep,
                   GdnScanPrepBody,
                   GDN_SCAN_PREP_DESC);
