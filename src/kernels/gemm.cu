#include "kernels/gemm.cuh"

// K-tile size for shared-memory blocking.
// sA[BK][BM] + sB[BK][BN] = 2 * 16 * 128 * 4 B = 16 KB per block.
static constexpr uint32_t BK = 16;

__device__ void GemmMicroTile(
    Job* job, float* expert_head, const ThreadLayout& t,
    uint32_t tile_row, uint32_t row_end,
    uint32_t tile_col, uint32_t col_end)
{
    const uint32_t tile_height = row_end - tile_row;
    const uint32_t tile_width  = col_end - tile_col;

    // Per-thread output accumulator (8 x 8)
    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    // Shared tiles: sA is transposed for coalesced access during accumulation.
    // sA[k][m]: A sub-tile, indexed as [k-within-BK][row-within-tile]
    // sB[k][n]: B sub-tile, indexed as [k-within-BK][col-within-tile]
    __shared__ float sA[BK][ROW_DIM_PER_BLOCK];
    __shared__ float sB[BK][COL_DIM_PER_BLOCK];

    const uint32_t K = job->inner_dim;

    if (K != 0) {
        // Prologue: make the first tile available in shared memory.
        StageTile(ROW_DIM_PER_BLOCK * BK, t,
            [&](uint32_t i) -> float {
                uint32_t m = i / BK;   // row within tile (0..BM-1)
                uint32_t k = i % BK;   // k offset within this tile (0..BK-1)
                uint32_t global_row = tile_row + m;
                uint32_t global_k   = k;
                return (global_row < tile_row + tile_height && global_k < K)
                       ? JobInF32(job)[(uint64_t)global_row * job->input_stride + global_k]
                       : 0.f;
            },
            [&](uint32_t i, float v) { sA[i % BK][i / BK] = v; });
        StageTile(BK * COL_DIM_PER_BLOCK, t,
            [&](uint32_t i) -> float {
                uint32_t k = i / COL_DIM_PER_BLOCK;   // k offset within this tile (0..BK-1)
                uint32_t n = i % COL_DIM_PER_BLOCK;   // col within tile (0..BN-1)
                uint32_t global_k   = k;
                uint32_t global_col = tile_col + n;
                return (global_k < K && global_col < tile_col + tile_width)
                       ? expert_head[(uint64_t)global_k * job->weight_stride + global_col]
                       : 0.f;
            },
            [&](uint32_t i, float v) { sB[i / COL_DIM_PER_BLOCK][i % COL_DIM_PER_BLOCK] = v; });
        __syncthreads();

        for (uint32_t k_base = 0; k_base < K; k_base += BK) {
            const uint32_t next_k_base = k_base + BK;
            const bool has_next = next_k_base < K;
            PrefetchedTile<8, float> next_a;
            PrefetchedTile<8, float> next_b;

            // Issue every next-tile LDG before consuming the current shared
            // tile. The loaded values remain live in registers during math.
            if (has_next) {
                PrefetchTile(ROW_DIM_PER_BLOCK * BK, t,
                    [&](uint32_t i) -> float {
                        const uint32_t m = i / BK;
                        const uint32_t k = i % BK;
                        const uint32_t global_row = tile_row + m;
                        const uint32_t global_k = next_k_base + k;
                        return (global_row < tile_row + tile_height && global_k < K)
                               ? JobInF32(job)[(uint64_t)global_row * job->input_stride + global_k]
                               : 0.f;
                    }, next_a);
                PrefetchTile(BK * COL_DIM_PER_BLOCK, t,
                    [&](uint32_t i) -> float {
                        const uint32_t k = i / COL_DIM_PER_BLOCK;
                        const uint32_t n = i % COL_DIM_PER_BLOCK;
                        const uint32_t global_k = next_k_base + k;
                        const uint32_t global_col = tile_col + n;
                        return (global_k < K && global_col < tile_col + tile_width)
                               ? expert_head[(uint64_t)global_k * job->weight_stride + global_col]
                               : 0.f;
                    }, next_b);
            }

            #pragma unroll
            for (uint32_t k = 0; k < BK; k++) {
                #pragma unroll
                for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                    const float a = sA[k][t.y * ROW_DIM_PER_THREAD + r];
                    #pragma unroll
                    for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                        acc[r][c] += a * sB[k][t.x * COL_DIM_PER_THREAD + c];
                    }
                }
            }

            // All reads from the current shared tile must finish before it is
            // overwritten with the values already held in registers.
            __syncthreads();
            if (has_next) {
                CommitPrefetchedTile(ROW_DIM_PER_BLOCK * BK, t, next_a,
                    [&](uint32_t i, float v) { sA[i % BK][i / BK] = v; });
                CommitPrefetchedTile(BK * COL_DIM_PER_BLOCK, t, next_b,
                    [&](uint32_t i, float v) { sB[i / COL_DIM_PER_BLOCK][i % COL_DIM_PER_BLOCK] = v; });
                __syncthreads();
            }
        }
    }

    // --- Write output tile ---
    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + t.y * ROW_DIM_PER_THREAD + r;
        if (global_row >= tile_row + tile_height) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + t.x * COL_DIM_PER_THREAD + c;
            if (global_col >= tile_col + tile_width) continue;
            JobOutF32(job)[(uint64_t)global_row * job->output_stride + global_col] = acc[r][c];
        }
    }

}

__device__ bool Gemm(Job* job, float* expert_head, const ThreadLayout& t)
{
    // The SOP owns the Job rectangle; this WorkerOP owns subdivision into the
    // compile-time shared-memory/SIMT micro-tile.
    for (uint32_t rb = job->output_row_beg; rb < job->output_row_end;
         rb += ROW_DIM_PER_BLOCK) {
        const uint32_t re = min(rb + (uint32_t)ROW_DIM_PER_BLOCK,
                                job->output_row_end);
        for (uint32_t cb = job->output_col_beg; cb < job->output_col_end;
             cb += COL_DIM_PER_BLOCK) {
            const uint32_t ce = min(cb + (uint32_t)COL_DIM_PER_BLOCK,
                                    job->output_col_end);
            GemmMicroTile(job, expert_head, t, rb, re, cb, ce);
            __syncthreads();
        }
    }
    return true;
}
