#ifndef KERNELS_ACTIVATIONS_CUH
#define KERNELS_ACTIVATIONS_CUH

#include "tapid/worker_op.cuh"

// Element-wise activations over the tile ctx.{row,col}_{beg,end}. No weight operand.
// FP32 only.

// Element-wise ReLU: output[i][j] = max(0, input[i][j])
__device__ bool ReLUBody(tapid::TileCtx& ctx);

// Element-wise GELU (tanh approximation):
//   output[i][j] = x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
__device__ bool GELUBody(tapid::TileCtx& ctx);

// Element-wise SiLU (Swish): output[i][j] = x / (1 + exp(-x))
__device__ bool SiLUBody(tapid::TileCtx& ctx);

#endif // KERNELS_ACTIVATIONS_CUH
