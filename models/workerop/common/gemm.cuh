#ifndef KERNELS_GEMM_CUH
#define KERNELS_GEMM_CUH

#include "tapid/worker_op.cuh"

// Tiled matrix multiply: output[M,N] = input[M,K] * weight[K,N]
// where K = ctx.K (runtime inner dimension).
// Each worker block computes the output tile defined by ctx.{row,col}_{beg,end}.
// Uses BK=16 K-tiles with asynchronous double-buffering of the B operand. FP32 only.
__device__ bool GemmBody(tapid::TileCtx& ctx);

#endif // KERNELS_GEMM_CUH
