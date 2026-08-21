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
#include "core_profile.cuh"
#include "func_registry.cuh"

// Issue #130: worker consumption is batched. The batch-claim helpers
// (claim_prefix / release_claimed) and their WorkerBatchMeta are file-local to
// workers.cu (nothing outside workers.cu consumes a queue), so only
// PersistentCore's entry point is exported here.

// worker_id is supplied by omni_entry after subtracting N_DAEMON_BLOCKS (=8, local to device_agent.cu).
__device__ void PersistentCore(uint32_t worker_id);


#endif
