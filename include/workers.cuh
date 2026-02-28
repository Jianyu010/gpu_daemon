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

__device__ float* FindExpertById(const uint32_t expert_id, const ExpertMapLocal* em);

__device__ void PersistentCore(
    JobQueue* jq, // one jobqueue
    WorkerStatusBoard* wsb, // worker status board
    ExpertMapLocal* eml,
    uint32_t worker_id, // assigned by kernel entry
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag, // now try to stop with explicit CPU flag swapping
    uint64_t retry_limit
);

__device__ bool compute(Job* job, float* expert_head, const ThreadLayout& t);


#endif
