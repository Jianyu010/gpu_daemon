#include "kernels/matrix_sum.cuh"

__device__ bool MatrixSum(Job* job, float* expert_head, const ThreadLayout& t)
{
    const uint32_t thread_row = t.y;
    const uint32_t thread_col = t.x;

    const uint32_t row_beg = thread_row * ROW_DIM_PER_THREAD;
    const uint32_t col_beg = thread_col * COL_DIM_PER_THREAD;

    const uint32_t tile_row_offset = job->output_row_beg;
    const uint32_t tile_col_offset = job->output_col_beg;
    const uint32_t tile_height     = job->output_row_end - job->output_row_beg;
    const uint32_t tile_width      = job->output_col_end - job->output_col_beg;

    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t local_row = row_beg + r;
        if (local_row >= tile_height) continue;
        const uint32_t global_row = tile_row_offset + local_row;

        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t local_col = col_beg + c;
            if (local_col >= tile_width) continue;
            const uint32_t global_col = tile_col_offset + local_col;

            const size_t idx = global_row * EXPERT_DIM_1 + global_col;
            JobOutF32(job)[idx] = JobInF32(job)[idx] + expert_head[idx];
        }
    }

    return true;
}
