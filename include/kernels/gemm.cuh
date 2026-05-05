#ifndef KERNELS_GEMM_CUH
#define KERNELS_GEMM_CUH

#include "auxiliary.cuh"
#include "buffer_types.cuh"

// Tiled matrix multiply: output[M,N] += input[M,K] * expert_head[K,N]
// where K = EXPERT_DIM_0 (full inner dimension).
// Each worker block computes the output tile defined by job->output_{row,col}_{beg,end}.
// Uses shared-memory double-buffering with BK=16 K-tiles.
__device__ bool Gemm(Job* job, float* expert_head, const ThreadLayout& t);

#endif // KERNELS_GEMM_CUH
