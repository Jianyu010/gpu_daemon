#ifndef WORKERS_CUH
#define WORKERS_CUH

#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>

#include "buffer_types.cuh"
#include "auxiliary.cuh"

__device__ bool try_dequeue(JobQueue* jq, Job& j, uint64_t retry_limit);

__device__ float* FindExpertById(const uint32_t expert_id, const ExpertMapLocal* em,
                                   uint32_t* out_swap_slot);

// worker_id = blockIdx.x - 4; all other state accessed via d_config
__device__ void PersistentCore(uint32_t worker_id);

__device__ bool compute(Job* job, float* expert_head, const ThreadLayout& t);


#endif
