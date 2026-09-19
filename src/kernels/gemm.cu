#include "kernels/op_ids.cuh"
#include "kernels/gemm.cuh"

// K-tile size for shared-memory blocking.
// sA[BK][BM] + sB[BK][BN] = 2 * 16 * 128 * 4 B = 16 KB per block.
static constexpr uint32_t BK = 16;

__device__ void GemmMicroTile(
    const tapid::TileCtx& ctx, const float* in, const float* wt, float* out,
    uint32_t tile_row, uint32_t row_end,
    uint32_t tile_col, uint32_t col_end)
{
    const ThreadLayout& t = ctx.tl;
    const uint32_t tile_height = row_end - tile_row;
    const uint32_t tile_width  = col_end - tile_col;

    // Per-thread output accumulator (8 x 8)
    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    // Shared tiles: sA is transposed for coalesced access during accumulation.
    // sA[k][m]: A sub-tile, indexed as [k-within-BK][row-within-tile]
    // sB[k][n]: B sub-tile, indexed as [k-within-BK][col-within-tile]
    __shared__ float sA[BK][ROW_DIM_PER_BLOCK];
    __shared__ float sB[2][BK][COL_DIM_PER_BLOCK];

    const uint32_t K = ctx.K;

    if (K != 0) {
        StageTile(ROW_DIM_PER_BLOCK * BK, t,
            [&](uint32_t i) -> float {
                uint32_t m = i / BK;   // row within tile (0..BM-1)
                uint32_t k = i % BK;   // k offset within this tile (0..BK-1)
                uint32_t global_row = tile_row + m;
                uint32_t global_k   = k;
                return (global_row < tile_row + tile_height && global_k < K)
                       ? in[(uint64_t)global_row * ctx.in_stride + global_k]
                       : 0.f;
            },
            [&](uint32_t i, float v) { sA[i % BK][i / BK] = v; });
        AsyncStageBTile(BK * COL_DIM_PER_BLOCK, t, &sB[0][0][0],
            [&](uint32_t i) -> const float* {
                const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                return wt + (uint64_t)k * ctx.weight_stride + tile_col + n;
            },
            [&](uint32_t i) -> bool {
                const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                return i < BK * COL_DIM_PER_BLOCK && k < K && n < tile_width;
            });
        WaitAsyncStage();
        __syncthreads();

        uint32_t stage = 0u;
        for (uint32_t k_base = 0; k_base < K; k_base += BK) {
            const uint32_t next_k_base = k_base + BK;
            const bool has_next = next_k_base < K;
            PrefetchedTile<8> next_a;
            if (has_next) {
                PrefetchTile(ROW_DIM_PER_BLOCK * BK, t,
                    [&](uint32_t i) -> float {
                        const uint32_t m = i / BK, k = i % BK;
                        const uint32_t global_row = tile_row + m;
                        const uint32_t global_k = next_k_base + k;
                        return (global_row < tile_row + tile_height && global_k < K)
                            ? in[(uint64_t)global_row * ctx.in_stride + global_k]
                            : 0.f;
                    }, next_a);
                AsyncStageBTile(BK * COL_DIM_PER_BLOCK, t, &sB[stage ^ 1u][0][0],
                    [&](uint32_t i) -> const float* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return wt + (uint64_t)(next_k_base + k) * ctx.weight_stride + tile_col + n;
                    },
                    [&](uint32_t i) -> bool {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return i < BK * COL_DIM_PER_BLOCK && next_k_base + k < K && n < tile_width;
                    });
            }

            #pragma unroll
            for (uint32_t k = 0; k < BK; k++) {
                #pragma unroll
                for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                    const float a = sA[k][(t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r];
                    #pragma unroll
                    for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                        acc[r][c] += a * sB[stage][k][(t.linear_id & 15u) * COL_DIM_PER_THREAD + c];
                    }
                }
            }

            __syncthreads();
            if (has_next) {
                CommitPrefetchedTile(ROW_DIM_PER_BLOCK * BK, t, next_a,
                    [&](uint32_t i, float v) { sA[i % BK][i / BK] = v; });
                WaitAsyncStage();
                __syncthreads();
                stage ^= 1u;
            }
        }
    }

    // --- Write output tile ---
    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r;
        if (global_row >= tile_row + tile_height) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + (t.linear_id & 15u) * COL_DIM_PER_THREAD + c;
            if (global_col >= tile_col + tile_width) continue;
            out[(uint64_t)global_row * ctx.out_stride + global_col] = acc[r][c];
        }
    }

}

__device__ bool GemmBody(tapid::TileCtx& ctx)
{
    // FP32-only: the guarded accessors return nullptr for a non-F32 operand.
    const float* in  = ctx.in(0);
    const float* wt  = ctx.weight(0);
    float*       out = ctx.out();
    if (in == nullptr || out == nullptr || wt == nullptr) return false;

    // The SOP owns the Job rectangle; this WorkerOP owns subdivision into the
    // compile-time shared-memory/SIMT micro-tile.
    for (uint32_t rb = ctx.row_beg; rb < ctx.row_end;
         rb += ROW_DIM_PER_BLOCK) {
        const uint32_t re = min(rb + (uint32_t)ROW_DIM_PER_BLOCK,
                                ctx.row_end);
        for (uint32_t cb = ctx.col_beg; cb < ctx.col_end;
             cb += COL_DIM_PER_BLOCK) {
            const uint32_t ce = min(cb + (uint32_t)COL_DIM_PER_BLOCK,
                                    ctx.col_end);
            GemmMicroTile(ctx, in, wt, out, rb, re, cb, ce);
            __syncthreads();
        }
    }
    return true;
}

namespace {

constexpr tapid::KernelDescriptor EXPERT_GEMM_DESC{
    1u, 1u, StageDependency::TileLocal, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::ExpertMatrix, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u};

}  // namespace

REGISTER_WORKER_OP(gemm, common_op::Gemm, GemmBody, EXPERT_GEMM_DESC);
