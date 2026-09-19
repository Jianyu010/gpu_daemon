#ifndef KERNELS_SOFTMAX_CUH
#define KERNELS_SOFTMAX_CUH

#include "tapid/worker_op.cuh"

// Row-wise softmax: output[r][c] = exp(input[r][c] - max_r) / sum_r(exp(input[r][*] - max_r))
// Each thread independently processes one row of the tile (linear_id -> row).
// Operates over ctx.N (the job's active_cols). Its SOP tile strategy emits one full-width
// column tile per row group, preventing duplicate whole-row work.
// No weight operand. FP32 only.
__device__ bool SoftmaxBody(tapid::TileCtx& ctx);

#endif // KERNELS_SOFTMAX_CUH
