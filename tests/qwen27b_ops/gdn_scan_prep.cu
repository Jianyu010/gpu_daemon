// tests/qwen27b_ops/gdn_scan_prep.cu
//
// Stage 3 of the GDN LinearMixer SOP: L2-norm q/k + compute g,beta from ba.
//
// Input:  [conv_qkv(QKV_DIM) | z(V_DIM) | ba(2*NV)]
//         real: [10240 | 6144 | 96] = 16480
// Weights: wt(0)=A_log[NV], wt(1)=dt_bias[NV]
// Output: [qkv_normed(QKV_DIM) | z(V_DIM) | g(NV) | beta(NV) | NK | DK | NV | DV]
//         tail columns: NK,DK,NV,DV as float32 so GdnScan can read dims at runtime.

#include "tapid/worker_op.cuh"
#include "models/qwen27b_contract.cuh"

namespace {

// Pipeline bare input width = QKV_DIM + V_DIM + 2*NV
static constexpr uint32_t BARE_K = qwen27b::kLinQkvDim + qwen27b::kLinVDim + 2u * qwen27b::kLinValueHeads;
// 10240+6144+96 = 16480
static constexpr float    EPS = 1e-6f;

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ float softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

__device__ bool GdnScanPrepBody(tapid::TileCtx& ctx)
{
    if (ctx.in(0) == nullptr || ctx.weight(0) == nullptr ||
        ctx.weight(1) == nullptr || ctx.out() == nullptr) return false;

    const uint32_t n_rows = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols = ctx.col_end - ctx.col_beg;
    const uint32_t K      = ctx.K;
    const uint32_t N      = ctx.N;

    // Detect tail [NK|DK|NV|DV] at end of input (pipeline: K==BARE_K, golden: K>BARE_K)
    const bool has_tail = (K != BARE_K);
    const uint32_t NK = has_tail ? (uint32_t)ctx.in(0)[K - 4u] : qwen27b::kLinKeyHeads;
    const uint32_t DK = has_tail ? (uint32_t)ctx.in(0)[K - 3u] : qwen27b::kLinKeyHeadDim;
    const uint32_t NV = has_tail ? (uint32_t)ctx.in(0)[K - 2u] : qwen27b::kLinValueHeads;
    const uint32_t DV = has_tail ? (uint32_t)ctx.in(0)[K - 1u] : qwen27b::kLinValueHeadDim;
    const uint32_t QKV_DIM = NK*DK + NK*DK + NV*DV;
    const uint32_t V_DIM   = NV * DV;

    // L2 norm for q/k: shared memory [n_rows*NK] each
    extern __shared__ float smem[];
    float* q_norm_inv = smem;
    float* k_norm_inv = q_norm_inv + n_rows * NK;

    const uint32_t tid = ctx.tl.linear_id;
    const uint32_t n_thr = ctx.tl.stride;

    for (uint32_t i = tid; i < n_rows * NK; i += n_thr) {
        const uint32_t t  = i / NK;
        const uint32_t hk = i % NK;
        float sq_q = 0.0f, sq_k = 0.0f;
        for (uint32_t d = 0; d < DK; d++) {
            float vq = ctx.in(0)[(uint64_t)t * K + hk * DK + d];
            float vk = ctx.in(0)[(uint64_t)t * K + NK * DK + hk * DK + d];
            sq_q += vq * vq; sq_k += vk * vk;
        }
        q_norm_inv[i] = rsqrtf(sq_q + EPS);
        k_norm_inv[i] = rsqrtf(sq_k + EPS);
    }
    __syncthreads();

    for (uint32_t k = tid; k < n_rows * n_cols; k += n_thr) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;

        if (c < QKV_DIM) {
            // q/k: L2 norm; v: copy
            float val = ctx.in(0)[(uint64_t)r * K + c];
            if (c < NK * DK) {
                val *= q_norm_inv[r * NK + c / DK];
            } else if (c < 2u * NK * DK) {
                val *= k_norm_inv[r * NK + (c - NK * DK) / DK];
            }
            ctx.out()[(uint64_t)r * N + c] = val;
        } else if (c < QKV_DIM + V_DIM) {
            // z: copy
            ctx.out()[(uint64_t)r * N + c] = ctx.in(0)[(uint64_t)r * K + c];
        } else if (c < QKV_DIM + V_DIM + 2u * NV) {
            // g, beta
            const uint32_t off = c - (QKV_DIM + V_DIM);
            const uint32_t ba_col = QKV_DIM + V_DIM;
            float val;
            if (off < NV) {
                val = -expf(ctx.weight(0)[off]) *
                      softplus(ctx.in(0)[(uint64_t)r * K + ba_col + NV + off] +
                               ctx.weight(1)[off]);
            } else {
                val = sigmoid(ctx.in(0)[(uint64_t)r * K + ba_col + (off - NV)]);
            }
            ctx.out()[(uint64_t)r * N + c] = val;
        } else {
            // Tail dims: [NK | DK | NV | DV]
            float val;
            switch (c - (QKV_DIM + V_DIM + 2u * NV)) {
                case 0: val = (float)NK; break;
                case 1: val = (float)DK; break;
                case 2: val = (float)NV; break;
                default: val = (float)DV; break;
            }
            ctx.out()[(uint64_t)r * N + c] = val;
        }
    }
    return true;
}

constexpr tapid::KernelDescriptor GDN_SCAN_PREP_DESC = qwen27b::desc::GdnScanPrep;

}  // namespace

REGISTER_WORKER_OP(qwen27b_gdn_scan_prep,
                   qwen27b::op::GdnScanPrep,
                   GdnScanPrepBody,
                   GDN_SCAN_PREP_DESC);
