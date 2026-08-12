// tests/qwen27b_ops/gdn_input_proj.cu
//
// Stage 1 of the GDN LinearMixer SOP: fused qkvz + ba projection.
// Takes RMSNorm output, produces [qkv | z | ba] in one pass.
//
// 2 weights:
//   weight(0): w_qkvz_kmajor [K, QKVZ_DIM]  (real: [5120, 16384])
//   weight(1): w_ba_kmajor   [K, BA_DIM]    (real: [5120, 96])
// Output: [qkv(QKV_DIM) | z(V_DIM) | ba(BA_DIM)]
//   real: qkv=10240, z=6144, ba=96, total=16480
//
// Column layout:
//   cols [0, QKVZ_DIM):      GEMM with weight(0)  — q+k+v+z
//   cols [QKVZ_DIM, N):      GEMM with weight(1)  — b+a

#include "tapid/worker_op.cuh"
#include "models/qwen27b_contract.cuh"
#include "models/gdn_prefill_e2e.cuh"

namespace {

static constexpr uint32_t BK = 16u;  // K-tile size for shared-memory GEMM blocking

// Tiled GEMM with separate weight/output column offsets.
// out_col: where the result goes in Y. wt_off: column offset within W.
__device__ void GemmTile(
    const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t out_col_beg, uint32_t out_col_end, uint32_t wt_col_off,
    uint32_t K, uint32_t in_stride, uint32_t weight_stride, uint32_t out_stride,
    const ThreadLayout& t)
{
    const uint32_t tile_row = row_beg;
    const uint32_t tile_h   = row_end - row_beg;
    const uint32_t tile_w   = out_col_end - out_col_beg;

    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    extern __shared__ float smem[];
    float* sA = smem;
    float* sB = sA + BK * ROW_DIM_PER_BLOCK;

    for (uint32_t k_base = 0; k_base < K; k_base += BK) {
        for (uint32_t i = t.linear_id; i < ROW_DIM_PER_BLOCK * BK; i += t.stride) {
            uint32_t m = i / BK, k = i % BK;
            uint32_t gr = tile_row + m, gk = k_base + k;
            sA[k * ROW_DIM_PER_BLOCK + m] =
                (m < tile_h && gk < K) ? X[(uint64_t)gr * in_stride + gk] : 0.f;
        }
        for (uint32_t i = t.linear_id; i < BK * COL_DIM_PER_BLOCK; i += t.stride) {
            uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
            uint32_t gk = k_base + k, wc = wt_col_off + n;
            sB[k * COL_DIM_PER_BLOCK + n] =
                (gk < K && n < tile_w) ? W[(uint64_t)gk * weight_stride + wc] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t k = 0; k < BK; k++) {
            #pragma unroll
            for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                float a = sA[k * ROW_DIM_PER_BLOCK + t.y * ROW_DIM_PER_THREAD + r];
                #pragma unroll
                for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++)
                    acc[r][c] += a * sB[k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        uint32_t gr = tile_row + t.y * ROW_DIM_PER_THREAD + r;
        if (gr >= row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            uint32_t gc = out_col_beg + t.x * COL_DIM_PER_THREAD + c;
            if (gc >= out_col_end) continue;
            Y[(uint64_t)gr * out_stride + gc] = acc[r][c];
        }
    }
}

__device__ bool GdnInputProjBody(tapid::TileCtx& ctx)
{
    const bool packed =
        qwen27b::gdn_e2e::IsPacked(ctx.params.gemm.split_k);
    qwen27b::gdn_e2e::Dims dims{};
    if (ctx.in(0) == nullptr || ctx.weight(0) == nullptr ||
        (!packed && ctx.weight(1) == nullptr) || ctx.out() == nullptr ||
        (packed && !qwen27b::gdn_e2e::DecodeParams(
                       ctx.params.gemm.split_k, &dims))) {
        return false;
    }

    const uint32_t row_beg  = ctx.row_beg;
    const uint32_t row_end  = ctx.row_end;
    const uint32_t col_beg  = ctx.col_beg;
    const uint32_t col_end  = ctx.col_end;
    const uint32_t K_raw    = ctx.K;           // input width (may include tail)
    const uint32_t N        = ctx.N;           // total output width
    const bool has_tail = !packed && (K_raw != qwen27b::kHidden);
    const uint32_t K = has_tail ? (K_raw - 2u) : K_raw;

    // weight(0): qkvz_proj [K, QKVZ_DIM]. We derive QKVZ_DIM from N and BA_DIM.
    // BA_DIM = 2 * num_v_heads, which for real model is 96.
    // For robustness we read BA_DIM from the golden's weight shape via N.
    // Actually, the contract defines: N = qkv_dim + value_dim + 2*num_v_heads.
    // For testing, we let the caller supply the split via the descriptor.
    const uint32_t QKV_DIM = packed
        ? 2u * dims.nk * dims.dk + dims.nv * dims.dv
        : qwen27b::kLinQkvDim;
    const uint32_t V_DIM = packed
        ? dims.nv * dims.dv
        : qwen27b::kLinVDim;
    const uint32_t QKVZ_DIM = has_tail
        ? (uint32_t)ctx.in(0)[K_raw - 2u]
        : QKV_DIM + V_DIM;
    const uint32_t BA_DIM = has_tail
        ? (uint32_t)ctx.in(0)[K_raw - 1u]
        : (packed ? 2u * dims.nv : qwen27b::kLinValueHeads * 2u);
    const uint32_t DATA_DIM = QKVZ_DIM + BA_DIM;
    if (packed && (K != qwen27b::gdn_e2e::kHidden || N != DATA_DIM + 4u)) {
        return false;
    }

    const auto layout = qwen27b::gdn_e2e::MakeWeightLayout(K, dims);
    const float* w_qkvz = packed ? ctx.weight(0) + layout.qkvz : ctx.weight(0);
    const float* w_ba = packed ? ctx.weight(0) + layout.ba : ctx.weight(1);

    // Dispatch to the correct weight based on column range.
    if (col_beg < QKVZ_DIM) {
        uint32_t w0_end = col_end;
        if (w0_end > QKVZ_DIM) w0_end = QKVZ_DIM;
        GemmTile(ctx.in(0), w_qkvz, ctx.out(),
                 row_beg, row_end, col_beg, w0_end, col_beg,
                 K, ctx.in_stride, QKVZ_DIM, ctx.out_stride, ctx.tl);
    }
    if (col_end > QKVZ_DIM && col_beg < DATA_DIM) {
        uint32_t out_beg = (col_beg > QKVZ_DIM) ? col_beg : QKVZ_DIM;
        uint32_t out_end = (col_end < DATA_DIM) ? col_end : DATA_DIM;
        uint32_t wt_beg  = (col_beg > QKVZ_DIM) ? (col_beg - QKVZ_DIM) : 0u;
        GemmTile(ctx.in(0), w_ba, ctx.out(),
                 row_beg, row_end, out_beg, out_end, wt_beg,
                 K, ctx.in_stride, BA_DIM, ctx.out_stride, ctx.tl);
    }
    if (packed && col_end > DATA_DIM) {
        const uint32_t meta_beg = col_beg > DATA_DIM ? col_beg : DATA_DIM;
        const uint32_t meta_end = col_end < DATA_DIM + 4u ? col_end : DATA_DIM + 4u;
        const float meta[4] = {
            (float)dims.nk, (float)dims.dk, (float)dims.nv, (float)dims.dv};
        for (uint32_t i = ctx.tl.linear_id;
             i < (row_end - row_beg) * (meta_end - meta_beg);
             i += ctx.tl.stride) {
            const uint32_t r = row_beg + i / (meta_end - meta_beg);
            const uint32_t c = meta_beg + i % (meta_end - meta_beg);
            ctx.out()[(uint64_t)r * ctx.out_stride + c] = meta[c - DATA_DIM];
        }
    }
    return true;
}

constexpr tapid::KernelDescriptor GDN_INPUT_PROJ_DESC =
    qwen27b::desc::GdnInputProj;

}  // namespace

REGISTER_WORKER_OP(qwen27b_gdn_input_proj,
                   qwen27b::op::GdnInputProj,
                   GdnInputProjBody,
                   GDN_INPUT_PROJ_DESC);
