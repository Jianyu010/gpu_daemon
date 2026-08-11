#include "kernels/gemm.cuh"

// K-tile size for shared-memory blocking.
// sA[BK][BM] + sB[BK][BN] = 2 * 16 * 128 * 4 B = 16 KB per block.
static constexpr uint32_t BK = 16;

__device__ bool Gemm(Job* job, float* expert_head, const ThreadLayout& t)
{
    const uint32_t tile_row = job->output_row_beg;
    const uint32_t tile_col = job->output_col_beg;
    const uint32_t tile_height = job->output_row_end - tile_row;
    const uint32_t tile_width  = job->output_col_end - tile_col;

    // Per-thread output accumulator (8 x 8)
    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    // Shared tiles: sA is transposed for coalesced access during accumulation.
    // sA[k][m]: A sub-tile, indexed as [k-within-BK][row-within-tile]
    // sB[k][n]: B sub-tile, indexed as [k-within-BK][col-within-tile]
    __shared__ float sA[BK][ROW_DIM_PER_BLOCK];
    __shared__ float sB[BK][COL_DIM_PER_BLOCK];

    const uint32_t K = EXPERT_DIM_0;
    const uint32_t N = EXPERT_DIM_1;

    for (uint32_t k_base = 0; k_base < K; k_base += BK) {

        // --- Load sA: rows [tile_row, tile_row+BM), cols [k_base, k_base+BK) from input ---
        for (uint32_t i = t.linear_id; i < ROW_DIM_PER_BLOCK * BK; i += t.stride) {
            uint32_t m = i / BK;   // row within tile (0..BM-1)
            uint32_t k = i % BK;   // k offset within this tile (0..BK-1)
            uint32_t global_row = tile_row + m;
            uint32_t global_k   = k_base  + k;
            sA[k][m] = (global_row < tile_row + tile_height && global_k < K)
                       ? JobInF32(job)[global_row * K + global_k]
                       : 0.f;
        }

        // --- Load sB: rows [k_base, k_base+BK), cols [tile_col, tile_col+BN) from expert ---
        for (uint32_t i = t.linear_id; i < BK * COL_DIM_PER_BLOCK; i += t.stride) {
            uint32_t k = i / COL_DIM_PER_BLOCK;   // k offset within this tile (0..BK-1)
            uint32_t n = i % COL_DIM_PER_BLOCK;   // col within tile (0..BN-1)
            uint32_t global_k   = k_base   + k;
            uint32_t global_col = tile_col + n;
            sB[k][n] = (global_k < K && global_col < tile_col + tile_width)
                       ? expert_head[global_k * N + global_col]
                       : 0.f;
        }

        __syncthreads();

        // --- Accumulate this K-tile ---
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

        __syncthreads();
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
            JobOutF32(job)[global_row * N + global_col] = acc[r][c];
        }
    }

    return true;
}
