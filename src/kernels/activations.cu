#include "kernels/activations.cuh"

// Shared tile-iteration macro — identical structure across all element-wise activations.
// Calls APPLY(x) on each element and writes the result to JobOutF32(job).
#define ACTIVATION_TILE_LOOP(APPLY)                                             \
    do {                                                                         \
        const uint32_t tile_row_offset = job->output_row_beg;                   \
        const uint32_t tile_col_offset = job->output_col_beg;                   \
        const uint32_t tile_height = job->output_row_end - job->output_row_beg; \
        const uint32_t tile_width  = job->output_col_end - job->output_col_beg; \
        const uint64_t tile_elements = (uint64_t)tile_height * tile_width;       \
        for (uint64_t linear = t.linear_id; linear < tile_elements;              \
             linear += t.stride) {                                               \
            const uint32_t local_row = (uint32_t)(linear / tile_width);          \
            const uint32_t local_col = (uint32_t)(linear % tile_width);          \
            const uint32_t global_row = tile_row_offset + local_row;            \
            const uint32_t global_col = tile_col_offset + local_col;            \
            const uint64_t in_idx =                                             \
                (uint64_t)global_row * job->input_stride + global_col;           \
            const uint64_t out_idx =                                            \
                (uint64_t)global_row * job->output_stride + global_col;          \
            const float x = JobInF32(job)[in_idx];                               \
            JobOutF32(job)[out_idx] = (APPLY);                                   \
        }                                                                        \
    } while (0)

__device__ bool ReLU(Job* job, float* /*expert_head*/, const ThreadLayout& t)
{
    ACTIVATION_TILE_LOOP(fmaxf(0.f, x));
    return true;
}

__device__ bool GELU(Job* job, float* /*expert_head*/, const ThreadLayout& t)
{
    // Tanh approximation: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    ACTIVATION_TILE_LOOP(
        x * 0.5f * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)))
    );
    return true;
}

__device__ bool SiLU(Job* job, float* /*expert_head*/, const ThreadLayout& t)
{
    // x * sigmoid(x) = x / (1 + exp(-x))
    ACTIVATION_TILE_LOOP(x / (1.f + expf(-x)));
    return true;
}
