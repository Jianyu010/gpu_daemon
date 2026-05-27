#ifndef KERNELS_ELEM_MUL_CUH
#define KERNELS_ELEM_MUL_CUH

#include "auxiliary.cuh"
#include "buffer_types.cuh"

// Element-wise matrix multiply: output[i][j] = input[i][j] * expert[i][j]
// With input=1.0f and expert_id=1 (weight=1.0f): output = 1.0f.
__device__ bool ElemMul(Job* job, float* expert_head, const ThreadLayout& t);

#endif // KERNELS_ELEM_MUL_CUH
