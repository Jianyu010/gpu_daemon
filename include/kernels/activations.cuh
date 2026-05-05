#ifndef KERNELS_ACTIVATIONS_CUH
#define KERNELS_ACTIVATIONS_CUH

#include "auxiliary.cuh"
#include "buffer_types.cuh"

// Element-wise ReLU: output[i][j] = max(0, input[i][j])
__device__ bool ReLU(Job* job, float* expert_head, const ThreadLayout& t);

// Element-wise GELU (tanh approximation):
//   output[i][j] = x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
__device__ bool GELU(Job* job, float* expert_head, const ThreadLayout& t);

// Element-wise SiLU (Swish): output[i][j] = x / (1 + exp(-x))
__device__ bool SiLU(Job* job, float* expert_head, const ThreadLayout& t);

#endif // KERNELS_ACTIVATIONS_CUH
