#ifndef COORDINATE_DAEMONS_CUH
#define COORDINATE_DAEMONS_CUH

#include <cstdio>
#include "buffer_types.cuh"
#include "auxiliary.cuh"
#include "device_config.cuh"

// ======================================
// Requester-side device functions
// ======================================

// Detect overloaded expert by summing pending jobs per expert across all scoreboards.
// Writes the hottest expert id through s_hot_expert (caller-owned shared memory pointer).
// Returns true if any expert's pending count >= HOTSPOT_SB_THRESHOLD.
__device__ bool HotSpotIdentifier(uint32_t* s_hot_expert);

// Build a HelpRequest for the hottest expert (identified by HotSpotIdentifier).
// Writes fields into the queue slot directly; does not return by value (atomic member).
__device__ void HelpRequestWrapper();

// CAS-enqueue a HelpRequest onto own HelpRequestQueue (peer_hrq[self]).
__device__ void HelpRequesterPoster(uint32_t hot_expert);

// For each HR_CLAIMED slot in own HRQ: poll provider's HelpGrantList via P2P.
// CAS HG_PENDING -> HG_GRANTED to confirm; or mark HR_STALED if HG_ABORTED.
__device__ void HelpGrantPermitter();

// Zero out a completed/cancelled slot in own HRQ and decrement count.
// slot: the raw queue index (before modulo) of the slot to clean.
__device__ void HelpRequestCleaner(uint32_t slot);

// Full requester-side state machine: advances all active HRQ slots through their lifecycle.
__device__ void TrackHelpRequest();

// ======================================
// Provider-side device functions
// ======================================

// Returns true if all active scoreboards show no pending jobs (device is idle).
__device__ bool SelfIdleChecker();

// All-thread scan: thread (linear_id % N_DEVICES) scans that device's peer_hrq for HR_PENDING.
// Writes result through caller-owned shared memory pointers; ends with __syncthreads().
__device__ void HelpRequestSeeker(uint32_t* s_found_dev, uint32_t* s_found_slot,
                                   bool* s_request_found);

// Thread 0: CAS HR_PENDING->HR_CLAIMED, allocate swap slot and grant slot,
// write back-pointers, post HG_PENDING. Router map updated later by HelpGrantTracker.
__device__ void HelpGrantPoster(uint32_t found_dev, uint32_t found_slot, bool request_found);

// ======================================
// Top-level daemon entry points
// Block 2: HelpRequester        — hotspot detection + request posting
// Block 3: HelpRequestTracker   — request state machine (continuous)
// Block 4: HelpProvider         — idle check + request seeking + grant posting
// Block 5: HelpGrantTracker     — grant confirmation + memcpy + cleanup (continuous)
// Block 6: HostCommandDecoder   — host command queue consumer
// ======================================

__device__ void HelpRequester();
__device__ void HelpRequestTracker();
__device__ void HelpProvider();
__device__ void HelpGrantTracker();
__device__ void HostCommandDecoder();

#endif // COORDINATE_DAEMONS_CUH
