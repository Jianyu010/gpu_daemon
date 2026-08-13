// tests/qwen27b_ops/gdn_scan_prep.cu
//
// Stage 3 of the GDN LinearMixer SOP: L2-norm q/k + compute g,beta from ba.
// Input:  [conv_qkv(QKV_DIM) | z(V_DIM) | ba(2*NV)]  + optional tail dims
// Weights: wt(0)=A_log[NV], wt(1)=dt_bias[NV]
// Output: [qkv_normed(QKV_DIM) | z(V_DIM) | g(NV) | beta(NV) | NK | DK | NV | DV]

#include "tapid/worker_op.cuh"
#include "models/qwen27b_contract.cuh"
#include "models/gdn_prefill_e2e.cuh"

namespace {

static constexpr uint32_t BARE_K  = qwen27b::kLinQkvDim + qwen27b::kLinVDim + 2u * qwen27b::kLinValueHeads;
static constexpr float    EPS     = 1e-6f;

__device__ float sigmoid(float x)       { return 1.0f / (1.0f + expf(-x)); }
__device__ float softplus(float x)      { return (x > 20.0f) ? x : logf(1.0f + expf(x)); }

__device__ bool GdnScanPrepBody(tapid::TileCtx& ctx)
{
    const bool packed =
        qwen27b::gdn_e2e::IsPacked(ctx.params.gemm.split_k);
    qwen27b::gdn_e2e::Dims packed_dims{};
    if (ctx.in(0) == nullptr || ctx.weight(0) == nullptr ||
        (!packed && ctx.weight(1) == nullptr) || ctx.out() == nullptr ||
        (packed && !qwen27b::gdn_e2e::DecodeParams(
                       ctx.params.gemm.split_k, &packed_dims))) return false;

    const uint32_t n_rows  = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols  = ctx.col_end - ctx.col_beg;
    const uint32_t row_beg = ctx.row_beg;
    const uint32_t K       = ctx.K;

    const bool has_tail = (K != BARE_K);
    const uint32_t NK = has_tail ? (uint32_t)ctx.in(0)[K - 4u] : qwen27b::kLinKeyHeads;
    const uint32_t DK = has_tail ? (uint32_t)ctx.in(0)[K - 3u] : qwen27b::kLinKeyHeadDim;
    const uint32_t NV = has_tail ? (uint32_t)ctx.in(0)[K - 2u] : qwen27b::kLinValueHeads;
    const uint32_t DV = has_tail ? (uint32_t)ctx.in(0)[K - 1u] : qwen27b::kLinValueHeadDim;
    if (packed && (NK != packed_dims.nk || DK != packed_dims.dk ||
                   NV != packed_dims.nv || DV != packed_dims.dv)) return false;
    const uint32_t QKV_DIM = NK*DK + NK*DK + NV*DV;
    const uint32_t V_DIM   = NV * DV;
    const auto layout = qwen27b::gdn_e2e::MakeWeightLayout(
        qwen27b::gdn_e2e::kHidden, packed_dims);
    const float* a_log = packed ? ctx.weight(0) + layout.a_log : ctx.weight(0);
    const float* dt_bias = packed ? ctx.weight(0) + layout.dt_bias : ctx.weight(1);

    // L2 norm: shared memory [n_rows*NK] each
    extern __shared__ float smem[];
    float* q_norm_inv = smem;
    float* k_norm_inv = q_norm_inv + n_rows * NK;

    const uint32_t tid   = ctx.tl.linear_id;
    const uint32_t n_thr = ctx.tl.stride;

    // ---- compute per-head L2 norms (use local row index) ----
    for (uint32_t i = tid; i < n_rows * NK; i += n_thr) {
        const uint32_t local_r = i / NK;
        const uint32_t hk      = i % NK;
        const uint32_t gr      = row_beg + local_r;    // global row
        float sq_q = 0.0f, sq_k = 0.0f;
        for (uint32_t d = 0; d < DK; d++) {
            sq_q += ctx.in(0)[(uint64_t)gr * ctx.in_stride + hk * DK + d] *
                    ctx.in(0)[(uint64_t)gr * ctx.in_stride + hk * DK + d];
            sq_k += ctx.in(0)[(uint64_t)gr * ctx.in_stride + NK * DK + hk * DK + d] *
                    ctx.in(0)[(uint64_t)gr * ctx.in_stride + NK * DK + hk * DK + d];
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
            val = ctx.in(0)[(uint64_t)gr * ctx.in_stride + c];
            if (c < NK * DK) {
                val *= q_norm_inv[local_r * NK + c / DK];
            } else if (c < 2u * NK * DK) {
                val *= k_norm_inv[local_r * NK + (c - NK * DK) / DK];
            }
        } else if (c < QKV_DIM + V_DIM) {
            val = ctx.in(0)[(uint64_t)gr * ctx.in_stride + c];  // z: copy
        } else if (c < QKV_DIM + V_DIM + 2u * NV) {
            const uint32_t off = c - (QKV_DIM + V_DIM);
            if (off < NV) {
                val = -expf(a_log[off]) *
                      softplus(ctx.in(0)[(uint64_t)gr * ctx.in_stride + ba_col + NV + off] +
                               dt_bias[off]);
            } else {
                val = sigmoid(ctx.in(0)[(uint64_t)gr * ctx.in_stride + ba_col + (off - NV)]);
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
        ctx.out()[(uint64_t)gr * ctx.out_stride + c] = val;
    }
    return true;
}

constexpr tapid::KernelDescriptor GDN_SCAN_PREP_DESC = qwen27b::desc::GdnScanPrep;

}  // namespace

REGISTER_WORKER_OP(qwen27b_gdn_scan_prep,
                   qwen27b::op::GdnScanPrep,
                   GdnScanPrepBody,
                   GDN_SCAN_PREP_DESC);
