// tests/qwen27b_ops/gdn_out_proj_accum.cu
//
// Stage 6 of the GDN LinearMixer SOP: out_proj [V_DIM→hidden] + residual add.
// n_in=2: in(0)=gated_out [rows, V_DIM], in(1)=residual (SOP source, padded to V_DIM)
// n_wt=1: wd_kmajor [V_DIM, hidden]

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/qwen27b_contract.cuh"
#include "models/gdn_prefill_e2e.cuh"

namespace {

static constexpr uint32_t BK = 16u;

__device__ bool GdnOutProjAccumBody(tapid::TileCtx& ctx)
{
    const bool encoded =
        qwen27b::gdn_e2e::HasEncodedDims(ctx.params.extended.metadata);
    qwen27b::gdn_e2e::Dims dims{};
    if (ctx.in_[0] == nullptr || ctx.in_[1] == nullptr ||
        ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 1u)) return false;
    if (encoded && !qwen27b::gdn_e2e::DecodeParams(
                       ctx.params.extended.metadata, &dims)) return false;

    const uint32_t row_beg = ctx.row_beg, row_end = ctx.row_end;
    const uint32_t col_beg = ctx.col_beg, col_end = ctx.col_end;
    const uint32_t K = ctx.K;  // V_DIM
    const uint32_t N = ctx.N;  // hidden
    if (encoded && (K != dims.nv * dims.dv || N == 0u)) return false;
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput residual(ctx.in_[1], ctx.in_dtype);
    const tapid::RuntimeInput w_out(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);
    const uint32_t residual_stride = encoded ? (uint32_t)TOKEN_COL_CAP : ctx.in_stride;
    const ThreadLayout& t = ctx.tl;
    const uint32_t tile_h = row_end - row_beg, tile_w = col_end - col_beg;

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
                return (m < tile_h && gk < K) ? input[(uint64_t)gr * ctx.in_stride + gk] : 0.f;
            },
            [&](uint32_t i, float v) { sA[(i % BK) * ROW_DIM_PER_BLOCK + i / BK] = v; });
        StageTile(BK * COL_DIM_PER_BLOCK, t,
            [&](uint32_t i) -> float {
                uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                uint32_t gk = k, gc = col_beg + n;
                return (gk < K && n < tile_w) ? w_out[(uint64_t)gk * N + gc] : 0.f;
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
                    return (m < tile_h && gk < K) ? input[(uint64_t)gr * ctx.in_stride + gk] : 0.f;
                },
                [&](uint32_t i, float v) { sA[a_off + (i % BK) * ROW_DIM_PER_BLOCK + i / BK] = v; });
            StageTile(BK * COL_DIM_PER_BLOCK, t,
                [&](uint32_t i) -> float {
                    uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    uint32_t gk = nk + k, gc = col_beg + n;
                    return (gk < K && n < tile_w) ? w_out[(uint64_t)gk * N + gc] : 0.f;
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

    // Write output + residual from in(1) (padded to K columns in golden test)
    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        uint32_t gr = row_beg + t.y * ROW_DIM_PER_THREAD + r;
        if (gr >= row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            uint32_t gc = col_beg + t.x * COL_DIM_PER_THREAD + c;
            if (gc >= col_end) continue;
            output[(uint64_t)gr * ctx.out_stride + gc] =
                acc[r][c] + residual[(uint64_t)gr * residual_stride + gc];
        }
    }
    return true;
}

constexpr tapid::KernelDescriptor GDN_OUT_PROJ_ACCUM_DESC = qwen27b::desc::OutProjAccum;

}  // namespace

REGISTER_WORKER_OP(qwen27b_out_proj_accum,
                   qwen27b::op::OutProjAccum,
                   GdnOutProjAccumBody,
                   GDN_OUT_PROJ_ACCUM_DESC);
