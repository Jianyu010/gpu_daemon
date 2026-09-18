#ifndef KERNELS_ELEM_MUL_CUH
#define KERNELS_ELEM_MUL_CUH

#include "tapid/worker_op.cuh"

// Element-wise matrix multiply: output[i][j] = input[i][j] * weight[i][j]
// With input=1.0f and expert_id=1 (weight=1.0f): output = 1.0f. FP32 only.
__device__ bool ElemMulBody(tapid::TileCtx& ctx);

#endif // KERNELS_ELEM_MUL_CUH
