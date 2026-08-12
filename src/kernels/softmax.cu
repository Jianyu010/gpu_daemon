#include "kernels/softmax.cuh"
#include <float.h>

// Row-wise softmax.
// Each thread independently processes rows from the tile. The registered
// Standard2D strategy emits one full-width job per row group for this op.
// expert_head is unused.
__device__ bool Softmax(Job* job, float* /*expert_head*/, const ThreadLayout& t)
{
    const uint32_t tile_height = job->output_row_end - job->output_row_beg;

    const uint32_t active_cols = job->active_cols;
    for (uint32_t local_row = t.linear_id; local_row < tile_height;
         local_row += t.stride) {
    const uint32_t global_row = job->output_row_beg + local_row;
    const float* in_row  = JobInF32(job)  + (uint64_t)global_row * job->input_stride;
    float*       out_row = JobOutF32(job) + (uint64_t)global_row * job->output_stride;

    // Pass 1: row maximum for numerical stability
    float max_val = -FLT_MAX;
    for (uint32_t c = 0; c < active_cols; c++) {
        max_val = fmaxf(max_val, in_row[c]);
    }

    // Pass 2: compute exp(x - max) and accumulate sum
    float sum = 0.f;
    for (uint32_t c = 0; c < active_cols; c++) {
        float e = expf(in_row[c] - max_val);
        out_row[c] = e;
        sum += e;
    }

    // Pass 3: normalize
    const float inv_sum = 1.f / sum;
    for (uint32_t c = 0; c < active_cols; c++) {
        out_row[c] *= inv_sum;
    }
    }

    return true;
}
