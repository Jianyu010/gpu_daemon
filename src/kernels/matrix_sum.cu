#include "kernels/matrix_sum.cuh"

__device__ bool MatrixSum(Job* job, float* expert_head, const ThreadLayout& t)
{
    const uint32_t tile_row_offset = job->output_row_beg;
    const uint32_t tile_col_offset = job->output_col_beg;
    const uint32_t tile_height     = job->output_row_end - job->output_row_beg;
    const uint32_t tile_width      = job->output_col_end - job->output_col_beg;

    const uint64_t tile_elements = (uint64_t)tile_height * tile_width;
    for (uint64_t linear = t.linear_id; linear < tile_elements; linear += t.stride) {
        const uint32_t local_row = (uint32_t)(linear / tile_width);
        const uint32_t local_col = (uint32_t)(linear % tile_width);
        const uint32_t global_row = tile_row_offset + local_row;
        const uint32_t global_col = tile_col_offset + local_col;
        const uint64_t in_idx = (uint64_t)global_row * job->input_stride + global_col;
        const uint64_t out_idx = (uint64_t)global_row * job->output_stride + global_col;
        const uint64_t wt_idx = (uint64_t)global_row * job->weight_stride + global_col;
        JobOutF32(job)[out_idx] = JobInF32(job)[in_idx] + expert_head[wt_idx];
    }

    return true;
}
