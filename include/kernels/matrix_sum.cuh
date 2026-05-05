#ifndef KERNELS_MATRIX_SUM_CUH
#define KERNELS_MATRIX_SUM_CUH

#include "auxiliary.cuh"
#include "buffer_types.cuh"

// Element-wise matrix addition: output[i][j] = input[i][j] + expert_head[i][j]
// Operates on the tile region defined by job->output_{row,col}_{beg,end}.
__device__ bool MatrixSum(Job* job, float* expert_head, const ThreadLayout& t);

#endif // KERNELS_MATRIX_SUM_CUH
