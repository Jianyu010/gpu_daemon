#include "kernels/activations.cuh"

// Shared tile-iteration macro — identical structure across all element-wise activations.
// Calls APPLY(x) on each element and writes the result to JobOutF32(job).
#define ACTIVATION_TILE_LOOP(APPLY)                                             \
    do {                                                                         \
        const uint32_t tile_row_offset = job->output_row_beg;                   \
        const uint32_t tile_col_offset = job->output_col_beg;                   \
        const uint32_t tile_height = job->output_row_end - job->output_row_beg; \
        const uint32_t tile_width  = job->output_col_end - job->output_col_beg; \
        _Pragma("unroll")                                                        \
        for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {                     \
            const uint32_t local_row = t.y * ROW_DIM_PER_THREAD + r;            \
            if (local_row >= tile_height) continue;                              \
            const uint32_t global_row = tile_row_offset + local_row;            \
            _Pragma("unroll")                                                    \
            for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {                 \
                const uint32_t local_col = t.x * COL_DIM_PER_THREAD + c;        \
                if (local_col >= tile_width) continue;                           \
                const uint32_t global_col = tile_col_offset + local_col;        \
                const size_t idx = global_row * EXPERT_DIM_1 + global_col;      \
                const float x = JobInF32(job)[idx];                                 \
                JobOutF32(job)[idx] = (APPLY);                                      \
            }                                                                    \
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
