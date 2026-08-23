#include "kernels/gemm.cuh"

// K-tile size for shared-memory blocking.
// sA[BK][BM] + sB[BK][BN] = 2 * 16 * 128 * 4 B = 16 KB per block.
static constexpr uint32_t BK = 16;

template <bool kFullTile>
__device__ __noinline__ void GemmMicroTileImpl(
    Job* job, float* expert_head, const ThreadLayout& t,
    uint32_t tile_row, uint32_t row_end,
    uint32_t tile_col, uint32_t col_end,
    float* sA, float* sB)
{
    const uint32_t tile_height = row_end - tile_row;
    const uint32_t tile_width  = col_end - tile_col;

    // Per-thread output accumulator (8 x 8)
    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    const uint32_t K = job->inner_dim;
    for (uint32_t k_base = 0; k_base < K; k_base += BK) {

        // --- Load sA: rows [tile_row, tile_row+BM), cols [k_base, k_base+BK) from input ---
        if constexpr (kFullTile) {
            for (uint32_t i = t.linear_id; i < ROW_DIM_PER_BLOCK * BK; i += t.stride) {
                uint32_t m = i / BK;   // row within tile (0..BM-1)
                uint32_t k = i % BK;   // k offset within this tile (0..BK-1)
                uint32_t global_row = tile_row + m;
                uint32_t global_k   = k_base  + k;
                sA[k * ROW_DIM_PER_BLOCK + m] =
                    (global_row < tile_row + tile_height && global_k < K)
                        ? JobInF32(job)[(uint64_t)global_row * job->input_stride + global_k]
                        : 0.f;
            }
        } else {
            for (uint32_t i = t.linear_id; i < tile_height * BK; i += t.stride) {
                uint32_t m = i / BK;   // row within tile (0..BM-1)
                uint32_t k = i % BK;   // k offset within this tile (0..BK-1)
                uint32_t global_row = tile_row + m;
                uint32_t global_k   = k_base  + k;
                sA[k * ROW_DIM_PER_BLOCK + m] =
                    global_k < K
                        ? JobInF32(job)[(uint64_t)global_row * job->input_stride + global_k]
                        : 0.f;
            }
        }

        // --- Load sB: rows [k_base, k_base+BK), cols [tile_col, tile_col+BN) from expert ---
        for (uint32_t i = t.linear_id; i < BK * COL_DIM_PER_BLOCK; i += t.stride) {
            uint32_t k = i / COL_DIM_PER_BLOCK;   // k offset within this tile (0..BK-1)
            uint32_t n = i % COL_DIM_PER_BLOCK;   // col within tile (0..BN-1)
            uint32_t global_k   = k_base   + k;
            uint32_t global_col = tile_col + n;
            sB[k * COL_DIM_PER_BLOCK + n] =
                (global_k < K && global_col < tile_col + tile_width)
                    ? expert_head[(uint64_t)global_k * job->weight_stride + global_col]
                    : 0.f;
        }

        __syncthreads();

        // --- Accumulate this K-tile ---
        if constexpr (kFullTile) {
            #pragma unroll
            for (uint32_t k = 0; k < BK; k++) {
                #pragma unroll
                for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                    const float a = sA[k * ROW_DIM_PER_BLOCK + t.y * ROW_DIM_PER_THREAD + r];
                    #pragma unroll
                    for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                        acc[r][c] += a * sB[k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c];
                    }
                }
            }
        } else {
            const uint32_t thread_row_beg = t.y * ROW_DIM_PER_THREAD;
            #pragma unroll
            for (uint32_t k = 0; k < BK; k++) {
                #pragma unroll
                for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                    if (thread_row_beg + r >= tile_height) continue;
                    const float a = sA[k * ROW_DIM_PER_BLOCK + thread_row_beg + r];
                    #pragma unroll
                    for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                        acc[r][c] += a * sB[k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c];
                    }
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
            JobOutF32(job)[(uint64_t)global_row * job->output_stride + global_col] = acc[r][c];
        }
    }

}

__device__ void GemmMicroTile(
    Job* job, float* expert_head, const ThreadLayout& t,
    uint32_t tile_row, uint32_t row_end,
    uint32_t tile_col, uint32_t col_end)
{
    __shared__ float sA[BK][ROW_DIM_PER_BLOCK];
    __shared__ float sB[BK][COL_DIM_PER_BLOCK];
    if (row_end - tile_row == ROW_DIM_PER_BLOCK) {
        GemmMicroTileImpl<true>(job, expert_head, t, tile_row, row_end,
                                tile_col, col_end, &sA[0][0], &sB[0][0]);
    } else {
        GemmMicroTileImpl<false>(job, expert_head, t, tile_row, row_end,
                                 tile_col, col_end, &sA[0][0], &sB[0][0]);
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
