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
#include "func_registry.cuh"

__device__ bool try_dequeue(JobQueue* jq, Job& j, uint64_t retry_limit);
__device__ bool try_dequeue_once(JobQueue* jq, Job& j);

__device__ float* FindExpertById(const uint32_t expert_id, const ExpertMapLocal* em,
                                   uint32_t* out_swap_slot);

// worker_id is supplied by omni_entry after subtracting N_DAEMON_BLOCKS (=7, local to device_agent.cu).
__device__ void PersistentCore(uint32_t worker_id);


#endif
