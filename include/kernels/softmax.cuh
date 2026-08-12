#ifndef KERNELS_SOFTMAX_CUH
#define KERNELS_SOFTMAX_CUH

#include "auxiliary.cuh"
#include "buffer_types.cuh"

// Row-wise softmax: output[r][c] = exp(input[r][c] - max_r) / sum_r(exp(input[r][*] - max_r))
// Each thread independently processes one row of the tile (linear_id -> row).
// Operates over job->active_cols. Its SOP tile strategy emits one full-width
// column tile per row group, preventing duplicate whole-row work.
// expert_head is unused.
__device__ bool Softmax(Job* job, float* expert_head, const ThreadLayout& t);

#endif // KERNELS_SOFTMAX_CUH
