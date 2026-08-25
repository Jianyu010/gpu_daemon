// tests/qwen27b_ops/qkv_proj.cu
//
// Stage 0 of the FullMixer (FA) SOP: fused QKV projection.
//   hidden_states [rows, hidden] → [q | gate | k | v]
//
// Three weights (k-major, [in, out]):
//   weight(0): Wq [hidden, q_dim + gate_dim]
//   weight(1): Wk [hidden, k_dim]
//   weight(2): Wv [hidden, v_dim]
//
// Output layout: [q(q_dim) | gate(q_dim) | k(k_dim) | v(v_dim)].
//   The q+gate section comes from ONE GEMM with Wq; the golden arranges Wq's
//   columns as [q columns | gate columns] so no reorder happens here.
//
// Production and reduced widths are decoded from the metadata word. DenseWeight
// roles occupy the final KernelParams word, so dimension metadata must not use
// the historical split_k alias.

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/qwen27b_contract.cuh"
#include "models/fa_prefill_e2e.cuh"

namespace {

static constexpr uint32_t BK = 16u;

__device__ void GemmTile(
    tapid::RuntimeInput X, tapid::RuntimeInput W, tapid::RuntimeOutput Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t out_col_beg, uint32_t out_col_end, uint32_t wt_col_off,
    uint32_t K, uint32_t in_stride, uint32_t weight_stride, uint32_t out_stride,
    const ThreadLayout& t)
{
    const uint32_t tile_h = row_end - row_beg;
    const uint32_t tile_w = out_col_end - out_col_beg;

    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    // Double-buffered shared tiles (issue #142).
    // sA: 2 * BK * ROW_DIM_PER_BLOCK; sB: 2 * BK * COL_DIM_PER_BLOCK.
    extern __shared__ float smem[];
    float* sA = smem;
    float* sB = sA + 2u * BK * ROW_DIM_PER_BLOCK;

    const uint32_t n_tiles = (K + BK - 1u) / BK;

    // Prologue: stage tile 0 into buffer 0.
    if (n_tiles > 0u) {
        StageTile(ROW_DIM_PER_BLOCK * BK, t,
            [&](uint32_t i) -> float {
                uint32_t m = i / BK, k = i % BK;
                uint32_t gr = row_beg + m, gk = k;
                return (m < tile_h && gk < K) ? X[(uint64_t)gr * in_stride + gk] : 0.f;
            },
            [&](uint32_t i, float v) { sA[(i % BK) * ROW_DIM_PER_BLOCK + i / BK] = v; });
        StageTile(BK * COL_DIM_PER_BLOCK, t,
            [&](uint32_t i) -> float {
                uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                uint32_t gk = k, wc = wt_col_off + n;
                return (gk < K && n < tile_w) ? W[(uint64_t)gk * weight_stride + wc] : 0.f;
            },
            [&](uint32_t i, float v) { sB[i] = v; });
        __syncthreads();
    }

    for (uint32_t ti = 0u; ti < n_tiles; ti++) {
        const uint32_t cur  = ti & 1u;
        const uint32_t next = (ti + 1u) & 1u;
        const uint32_t k_base = ti * BK;
        const float* sA_cur = sA + cur * BK * ROW_DIM_PER_BLOCK;
        const float* sB_cur = sB + cur * BK * COL_DIM_PER_BLOCK;

        // Stage next K-tile into the OTHER buffer (loads issued before accumulate).
        if (ti + 1u < n_tiles) {
            const uint32_t nk = (ti + 1u) * BK;
            const uint32_t a_off = next * BK * ROW_DIM_PER_BLOCK;
            const uint32_t b_off = next * BK * COL_DIM_PER_BLOCK;
            StageTile(ROW_DIM_PER_BLOCK * BK, t,
                [&](uint32_t i) -> float {
                    uint32_t m = i / BK, k = i % BK;
                    uint32_t gr = row_beg + m, gk = nk + k;
                    return (m < tile_h && gk < K) ? X[(uint64_t)gr * in_stride + gk] : 0.f;
                },
                [&](uint32_t i, float v) { sA[a_off + (i % BK) * ROW_DIM_PER_BLOCK + i / BK] = v; });
            StageTile(BK * COL_DIM_PER_BLOCK, t,
                [&](uint32_t i) -> float {
                    uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    uint32_t gk = nk + k, wc = wt_col_off + n;
                    return (gk < K && n < tile_w) ? W[(uint64_t)gk * weight_stride + wc] : 0.f;
                },
                [&](uint32_t i, float v) { sB[b_off + i] = v; });
        }

        // Accumulate from the current buffer.
        #pragma unroll
        for (uint32_t k = 0; k < BK; k++) {
            #pragma unroll
            for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                float a = sA_cur[k * ROW_DIM_PER_BLOCK + t.y * ROW_DIM_PER_THREAD + r];
                #pragma unroll
                for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++)
                    acc[r][c] += a * sB_cur[k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        uint32_t gr = row_beg + t.y * ROW_DIM_PER_THREAD + r;
        if (gr >= row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            uint32_t gc = out_col_beg + t.x * COL_DIM_PER_THREAD + c;
            if (gc >= out_col_end) continue;
            Y[(uint64_t)gr * out_stride + gc] = acc[r][c];
        }
    }
}

__device__ bool QkvProjBody(tapid::TileCtx& ctx)
{
    qwen27b::fa_e2e::Dims dims{};
    const bool has_dims = qwen27b::fa_e2e::DecodeParams(
        ctx.params.extended.metadata, &dims);
    if (ctx.in_[0] == nullptr || ctx.out_ == nullptr ||
        ctx.wt_[0] == nullptr || ctx.wt_[1] == nullptr ||
        ctx.wt_[2] == nullptr || !tapid::RuntimeTileStorageSupported(ctx, 3u)) {
        return false;
    }
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput w_q(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeInput w_k(ctx.wt_[1], ctx.weight_dtype(1));
    const tapid::RuntimeInput w_v(ctx.wt_[2], ctx.weight_dtype(2));
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);

    const uint32_t row_beg = ctx.row_beg, row_end = ctx.row_end;
    const uint32_t col_beg = ctx.col_beg, col_end = ctx.col_end;
    const uint32_t K = ctx.K;   // hidden

    const uint32_t NQ  = has_dims ? dims.nq  : qwen27b::kNumQHeads;
    const uint32_t NKV = has_dims ? dims.nkv : qwen27b::kNumKVHeads;
    const uint32_t HD  = has_dims ? dims.hd  : qwen27b::kHeadDim;
    const uint32_t Q_DIM  = NQ * HD;
    const uint32_t GATE_DIM = Q_DIM;
    const uint32_t K_DIM  = NKV * HD;
    const uint32_t V_DIM  = K_DIM;
    const uint32_t QG_SECTION = Q_DIM + GATE_DIM;   // 2*q_dim
    const uint32_t K_SECTION_BEG = QG_SECTION;
    const uint32_t V_SECTION_BEG = QG_SECTION + K_DIM;

    // q+gate section
    if (col_beg < QG_SECTION) {
        uint32_t end = col_end < QG_SECTION ? col_end : QG_SECTION;
        GemmTile(input, w_q, output, row_beg, row_end, col_beg, end, col_beg,
                 K, ctx.in_stride, QG_SECTION, ctx.out_stride, ctx.tl);
    }
    // k section
    if (col_end > K_SECTION_BEG && col_beg < V_SECTION_BEG) {
        uint32_t beg = col_beg > K_SECTION_BEG ? col_beg : K_SECTION_BEG;
        uint32_t end = col_end < V_SECTION_BEG ? col_end : V_SECTION_BEG;
        GemmTile(input, w_k, output, row_beg, row_end, beg, end, beg - K_SECTION_BEG,
                 K, ctx.in_stride, K_DIM, ctx.out_stride, ctx.tl);
    }
    // v section
    if (col_end > V_SECTION_BEG) {
        uint32_t beg = col_beg > V_SECTION_BEG ? col_beg : V_SECTION_BEG;
        GemmTile(input, w_v, output, row_beg, row_end, beg, col_end, beg - V_SECTION_BEG,
                 K, ctx.in_stride, V_DIM, ctx.out_stride, ctx.tl);
    }
    return true;
}

constexpr tapid::KernelDescriptor QKV_PROJ_DESC = qwen27b::desc::QkvProj;

}  // namespace

REGISTER_WORKER_OP(qwen27b_qkv_proj,
                   qwen27b::op::QkvProj,
                   QkvProjBody,
                   QKV_PROJ_DESC);
