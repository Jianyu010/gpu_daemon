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

#include "core/shared/buffer_types.cuh"
#include "core/shared/auxiliary.cuh"
#include "core/shared/core_profile.cuh"
#include "func_registry.cuh"
// S5c: the per-worker JobQueue/PromotionQueue dequeue surface is gone. Workers
// take work off the graph's ready frontier (tapid::graph::AcquireJob) and
// rebuild the Job from the node runtime (DeriveJob), so there is no ring to
// poll and no three-way poll outcome to interpret.

// worker_id is supplied by omni_entry after subtracting N_DAEMON_BLOCKS (=6, local to device_agent.cu).
__device__ void PersistentCore(uint32_t worker_id);


#endif
