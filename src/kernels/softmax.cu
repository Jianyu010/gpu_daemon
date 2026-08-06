#include "kernels/softmax.cuh"
#include <float.h>

// Row-wise softmax.
// Each thread independently processes one row of the tile (one thread per row).
// Operates over all EXPERT_DIM_1 columns regardless of tile col bounds.
// expert_head is unused.
__device__ bool Softmax(Job* job, float* /*expert_head*/, const ThreadLayout& t)
{
    const uint32_t tile_height = job->output_row_end - job->output_row_beg;

    // Threads beyond the tile height have no work.
    if (t.linear_id >= tile_height) return true;

    const uint32_t global_row = job->output_row_beg + t.linear_id;
    const float* in_row  = JobInF32(job)  + global_row * EXPERT_DIM_1;
    float*       out_row = JobOutF32(job) + global_row * EXPERT_DIM_1;

    // Pass 1: row maximum for numerical stability
    float max_val = -FLT_MAX;
    for (uint32_t c = 0; c < EXPERT_DIM_1; c++) {
        max_val = fmaxf(max_val, in_row[c]);
    }

    // Pass 2: compute exp(x - max) and accumulate sum
    float sum = 0.f;
    for (uint32_t c = 0; c < EXPERT_DIM_1; c++) {
        float e = expf(in_row[c] - max_val);
        out_row[c] = e;
        sum += e;
    }

    // Pass 3: normalize
    const float inv_sum = 1.f / sum;
    for (uint32_t c = 0; c < EXPERT_DIM_1; c++) {
        out_row[c] *= inv_sum;
    }

    return true;
}
