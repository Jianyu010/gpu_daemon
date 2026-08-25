#ifndef KERNELS_GEMM_CUH
#define KERNELS_GEMM_CUH

#include "auxiliary.cuh"
#include "buffer_types.cuh"

// Tiled matrix multiply: output[M,N] += input[M,K] * expert_head[K,N]
// where K = EXPERT_DIM_0 (full inner dimension).
// Each worker block computes the output tile defined by job->output_{row,col}_{beg,end}.
// Uses shared-memory K-blocking with BK=16 K-tiles and two-stage software pipelining
// (double buffering): the next K-tile is staged while the current one accumulates.
__device__ bool Gemm(Job* job, float* expert_head, const ThreadLayout& t);

#endif // KERNELS_GEMM_CUH
