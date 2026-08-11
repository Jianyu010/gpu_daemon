// tests/qwen27b_ops/gdn_scan.cu
//
// Stage 4 of the GDN LinearMixer SOP: gated delta recurrence.
//
// Input:  [qkv_normed(QKV_DIM) | z(V_DIM) | g(NV) | beta(NV) | NK | DK | NV | DV]
//         tail: cols K-4=NK, K-3=DK, K-2=NV, K-1=DV  (all float32)
// Output: [scan_out(NV*DV) | z(NV*DV)]
//
// All dimensions are read from the tail at runtime — no tier dependency.

#include "tapid/worker_op.cuh"
#include "models/qwen27b_contract.cuh"

namespace {

static constexpr uint32_t MAX_DV = 128;

__device__ bool GdnScanBody(tapid::TileCtx& ctx)
{
    if (ctx.in(0) == nullptr || ctx.out() == nullptr) return false;

    const uint32_t M     = ctx.row_end - ctx.row_beg;
    const uint32_t K     = ctx.K;
    const uint32_t N_OUT = ctx.N;
    const uint32_t tid   = ctx.tl.linear_id;
    const uint32_t n_thr = ctx.tl.stride;

    // Read dimensions from tail: [NK | DK | NV | DV] at last 4 columns
    const uint32_t NK = (uint32_t)ctx.in(0)[K - 4u];
    const uint32_t DK = (uint32_t)ctx.in(0)[K - 3u];
    const uint32_t NV = (uint32_t)ctx.in(0)[K - 2u];
    const uint32_t DV = (uint32_t)ctx.in(0)[K - 1u];
    const uint32_t GQA = NV / NK;

    // Compute offsets
    const uint32_t QKV_DIM = NK*DK + NK*DK + NV*DV;  // q+k+v
    const uint32_t V_DIM   = NV * DV;                 // z / scan_out
    const uint32_t GB_OFF  = QKV_DIM + V_DIM;         // g starts here

    const bool has_init_state = (ctx.n_in >= 2u && ctx.in(1) != nullptr);

    // ---- recurrence ----
    for (uint32_t hv = tid; hv < NV; hv += n_thr) {
        const uint32_t kh = hv / GQA;
        float state[MAX_DV][MAX_DV] = {};
        // Load initial state if provided (prefill with prefix, or decode)
        if (has_init_state) {
            const float* src = ctx.in(1) + (uint64_t)hv * DV * DV;
            for (uint32_t i = 0; i < DV; i++)
                for (uint32_t j = 0; j < DV; j++)
                    state[i][j] = src[i * DV + j];
        }

        for (uint32_t t = 0; t < M; t++) {
            const float* in_row = ctx.in(0) + (uint64_t)t * K;

            const float g_t   = in_row[GB_OFF + hv];
            const float beta_t = in_row[GB_OFF + NV + hv];

            const uint32_t q_off = kh * DK;
            const uint32_t k_off = NK * DK + kh * DK;
            const uint32_t v_off = 2u * NK * DK + hv * DV;

            // S = g*S + v⊗k
            for (uint32_t i = 0; i < DV; i++) {
                const float vi = in_row[v_off + i];
                for (uint32_t j = 0; j < DV; j++) {
                    state[i][j] = g_t * state[i][j] + vi * in_row[k_off + j];
                }
            }
            // o = beta * (S@q)
            const uint32_t out_off = (uint64_t)t * N_OUT + hv * DV;
            for (uint32_t i = 0; i < DV; i++) {
                float acc = 0.0f;
                for (uint32_t j = 0; j < DV; j++) {
                    acc += state[i][j] * in_row[q_off + j];
                }
                ctx.out()[out_off + i] = acc * beta_t;
            }
        }
    }

    // ---- pass through z ----
    for (uint32_t i = tid; i < M * V_DIM; i += n_thr) {
        const uint32_t t = i / V_DIM;
        const uint32_t c = i % V_DIM;
        ctx.out()[(uint64_t)t * N_OUT + V_DIM + c] =
            ctx.in(0)[(uint64_t)t * K + QKV_DIM + c];
    }

    return true;
}

constexpr tapid::KernelDescriptor GDN_SCAN_DESC = qwen27b::desc::GdnScan;

}  // namespace

REGISTER_WORKER_OP(qwen27b_gdn_scan,
                   qwen27b::op::GdnScan,
                   GdnScanBody,
                   GDN_SCAN_DESC);
