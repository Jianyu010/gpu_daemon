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

    // Double-buffered shared tiles (issue #142).
    // sA: 2 * BK * ROW_DIM_PER_BLOCK; sB: 2 * BK * COL_DIM_PER_BLOCK.
    extern __shared__ char smem_raw[];
    float* sA = reinterpret_cast<float*>(smem_raw);
    float* sB = sA + 2u * BK * ROW_DIM_PER_BLOCK;

    const uint32_t K = job->inner_dim;
    const uint32_t n_tiles = (K + BK - 1u) / BK;

    // Prologue: stage tile 0 into buffer 0.
    if (n_tiles > 0u) {
        StageTile(ROW_DIM_PER_BLOCK * BK, t,
            [&](uint32_t i) -> float {
                uint32_t m = i / BK, k = i % BK;
                uint32_t gr = tile_row + m, gk = k;
                return (gr < tile_row + tile_height && gk < K)
                    ? JobInF32(job)[(uint64_t)gr * job->input_stride + gk] : 0.f;
            },
            [&](uint32_t i, float v) { sA[i % BK * ROW_DIM_PER_BLOCK + i / BK] = v; });
        StageTile(BK * COL_DIM_PER_BLOCK, t,
            [&](uint32_t i) -> float {
                uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                uint32_t gk = k, gc = tile_col + n;
                return (gk < K && gc < tile_col + tile_width)
                    ? expert_head[(uint64_t)gk * job->weight_stride + gc] : 0.f;
            },
            [&](uint32_t i, float v) { sB[i / COL_DIM_PER_BLOCK * COL_DIM_PER_BLOCK + i % COL_DIM_PER_BLOCK] = v; });
        __syncthreads();
    }

    for (uint32_t ti = 0u; ti < n_tiles; ti++) {
        const uint32_t cur  = ti & 1u;
        const uint32_t next = (ti + 1u) & 1u;
        const uint32_t k_base = ti * BK;
        const float* sA_cur = sA + cur  * BK * ROW_DIM_PER_BLOCK;
        const float* sB_cur = sB + cur  * BK * COL_DIM_PER_BLOCK;

        // Stage next K-tile into the OTHER buffer (loads issued before accumulate).
        if (ti + 1u < n_tiles) {
            const uint32_t nk = (ti + 1u) * BK;
            const uint32_t a_off = next * BK * ROW_DIM_PER_BLOCK;
            const uint32_t b_off = next * BK * COL_DIM_PER_BLOCK;
            StageTile(ROW_DIM_PER_BLOCK * BK, t,
                [&](uint32_t i) -> float {
                    uint32_t m = i / BK, k = i % BK;
                    uint32_t gr = tile_row + m, gk = nk + k;
                    return (gr < tile_row + tile_height && gk < K)
                        ? JobInF32(job)[(uint64_t)gr * job->input_stride + gk] : 0.f;
                },
                [&](uint32_t i, float v) { sA[a_off + i % BK * ROW_DIM_PER_BLOCK + i / BK] = v; });
            StageTile(BK * COL_DIM_PER_BLOCK, t,
                [&](uint32_t i) -> float {
                    uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    uint32_t gk = nk + k, gc = tile_col + n;
                    return (gk < K && gc < tile_col + tile_width)
                        ? expert_head[(uint64_t)gk * job->weight_stride + gc] : 0.f;
                },
                [&](uint32_t i, float v) { sB[b_off + i / COL_DIM_PER_BLOCK * COL_DIM_PER_BLOCK + i % COL_DIM_PER_BLOCK] = v; });
        }

        // Accumulate from the current buffer.
        #pragma unroll
        for (uint32_t k = 0; k < BK; k++) {
            #pragma unroll
            for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                const float a = sA_cur[k * ROW_DIM_PER_BLOCK + t.y * ROW_DIM_PER_THREAD + r];
                #pragma unroll
                for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                    acc[r][c] += a * sB_cur[k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c];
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
