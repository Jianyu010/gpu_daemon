#ifndef KERNELS_MATRIX_SUM_CUH
#define KERNELS_MATRIX_SUM_CUH

#include "tapid/worker_op.cuh"

// Element-wise matrix addition: output[i][j] = input[i][j] + weight[i][j]
// Operates on the tile region defined by ctx.{row,col}_{beg,end}. FP32 only.
__device__ bool MatrixSumBody(tapid::TileCtx& ctx);

#endif // KERNELS_MATRIX_SUM_CUH
