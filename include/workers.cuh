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

__device__ bool try_dequeue(JobQueue* jq, Job& j, uint64_t retry_limit);

// Why try_dequeue_once reports three outcomes rather than a bool (#134).
//
// A failed pop means one of two very different things:
//
//   head >= tail                  -> the queue is genuinely EMPTY
//   head <  tail, but the slot is not published yet, or the head CAS lost to a peer
//                                 -> the queue is LIVE; work is right there
//
// The idle-poll backoff must only grow on the first. Sleeping up to 1 ms on a queue that
// a producer is mid-publish into is exactly the latency regression the backoff exists to
// avoid, so Contended resets the delay just as a successful pop does.
enum class PollOutcome : uint8_t {
    Dequeued  = 0,   // a job was taken; *j is valid
    Empty     = 1,   // head >= tail: nothing pending
    Contended = 2,   // pending, but this CTA did not get it this round
};

#ifdef TAPID_TEST_CORE_PROFILE
__device__ PollOutcome try_dequeue_once(JobQueue* jq, Job& j,
    CoreQueueKind profile_queue_kind, uint32_t profile_worker_id);
#else
__device__ PollOutcome try_dequeue_once(JobQueue* jq, Job& j);
#endif

// worker_id is supplied by omni_entry after subtracting N_DAEMON_BLOCKS (=8, local to device_agent.cu).
__device__ void PersistentCore(uint32_t worker_id);


#endif
