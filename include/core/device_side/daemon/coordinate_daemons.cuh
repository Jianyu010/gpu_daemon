#ifndef COORDINATE_DAEMONS_CUH
#define COORDINATE_DAEMONS_CUH

#include <cstdio>
#include "core/shared/buffer_types.cuh"
#include "core/shared/auxiliary.cuh"
#include "core/shared/device_config.cuh"
#include "core/shared/pipeline_validate.cuh"   // Step 2: ValidateAndUnrollProgram (shared host/device)

extern __device__ CoordTrigger  g_coord_triggers[MAX_CONDITION_TYPE];
extern __device__ RequestOP     g_request_ops[MAX_COORD_TYPE];
extern __device__ GrantOP       g_grant_ops[MAX_COORD_TYPE];
extern __device__ CoordProtocol g_coord_proto[MAX_COORD_TYPE];
extern __device__ uint8_t       g_coord_trigger_available[MAX_CONDITION_TYPE];
extern __device__ uint8_t       g_request_op_available[MAX_COORD_TYPE];
extern __device__ uint8_t       g_grant_op_available[MAX_COORD_TYPE];
extern __device__ uint8_t       g_coord_proto_available[MAX_COORD_TYPE];
extern __device__ CoordTriggerControl g_coord_trigger_control;
extern __device__ uint8_t       g_host_signal_available[MAX_HOST_SIGNAL];

__device__ HostSignalRef EmitHostSignal(uint32_t signal_id, const void* payload, uint32_t words);
__device__ bool HostSignalDone(HostSignalRef ref);
// Mark a drained cell device-consumed (state=3), then advance the FIFO head over contiguous
// consumed cells. Keeps head strictly FIFO even when cells are consumed out of ring order.
__device__ void ReclaimHostSignal(uint16_t cell);
// D5.11 baton (§3): a producer of a request transition arms the requester's CR slot ready for the
// Request daemon; generation-qualified. `rq` is the REQUESTER's ready queue.
__device__ void ArmRequestBaton(CoordReadyQueues* rq, uint32_t layer, uint16_t slot,
                                uint32_t generation);
__device__ void ConsumeRequestBatons(uint8_t* s_need, uint32_t& ready_n);
// D5.11 baton (§3): a producer of a grant transition arms the provider's grant slot ready for the
// Grant daemon on the forward (revoke=false) or retract (revoke=true) channel; generation-qualified.
// `rq` is the PROVIDER's ready queue — local_ready locally, peer_ready[provider] cross-device.
__device__ void ArmGrantBaton(CoordReadyQueues* rq, uint32_t layer, uint16_t slot,
                              uint32_t generation, bool revoke);

// ======================================
// Requester-side device functions
// ======================================

// Detect overloaded expert by summing pending jobs per expert across all scoreboards.
// Writes the hottest expert id through s_hot_expert (caller-owned shared memory pointer).
// Returns true if any expert's pending count >= HOTSPOT_SB_THRESHOLD.
__device__ bool HotSpotIdentifier(uint32_t* s_hot_expert);

// Phase 4B requester-condition seam. CoordRequester owns the __shared__ cooldown state and passes
// it by reference into the condition leaf; ConditionDispatch keys on ConditionType.
// All members must point into __shared__ memory (kernel-lifetime); the struct is built in
// CoordRequester and never escapes the kernel.
struct RequesterCooldownState {
    bool*     s_sb_was_in_use;   // [N_SCORE_BOARD] in_use state from previous iteration
    uint64_t* s_sb_completions;  // monotonically increasing batch-completion counter
    uint64_t* s_fulfilled_at;    // [MAX_EXPERT_ID] completions-count when FULFILLED first seen
    bool*     s_was_fulfilled;   // [MAX_EXPERT_ID] had a FULFILLED slot last iteration
    uint32_t* s_hot_expert;      // shared scalar written by HotSpotIdentifier
};
// Must be called by ALL threads in the block — condition leaves use __syncthreads()
// internally (via HotSpotIdentifier). Calling from inside if(thread_0) will deadlock.
// Both return "this pass saw activity" for the #134 idle-poll backoff.
__device__ bool ExpertShareCondition(const RequesterCooldownState& st);
__device__ bool ConditionDispatch(ConditionType ct, const RequesterCooldownState& st);

// Build a CoordRequest for the hottest expert (identified by HotSpotIdentifier).
// Writes fields into the queue slot directly; does not return by value (atomic member).
__device__ void CoordRequestWrapper();

// CAS-enqueue a CoordRequest onto own CoordRequestQueue (peer_crq[self]).
__device__ void CoordRequesterPoster(uint32_t hot_expert);

// For each CR_CLAIMED slot in own HRQ: poll provider's CoordGrantList via P2P.
// CAS CG_PENDING -> CG_GRANTED to confirm; or mark CR_STALED if CG_ABORTED.
__device__ void CoordGrantPermitter();

// Zero out a completed/cancelled slot in own HRQ and decrement count.
// slot: the raw queue index (before modulo) of the slot to clean.
__device__ void CoordRequestCleaner(uint32_t slot);

// Full requester-side state machine: advances all active HRQ slots through their lifecycle.
__device__ void TrackCoordRequest();

// ======================================
// Provider-side device functions
// ======================================

// Returns true if all active scoreboards show no pending jobs (device is idle).
__device__ bool SelfIdleChecker();

// All-thread scan: thread (linear_id % active_device_count) scans that device's peer_crq for CR_PENDING.
// Writes result through caller-owned shared memory pointers; ends with __syncthreads().
__device__ void CoordRequestSeeker(uint32_t* s_found_dev, uint32_t* s_found_slot,
                                   bool* s_request_found);

// Thread 0: CAS CR_PENDING->CR_CLAIMED, allocate swap slot and grant slot,
// write back-pointers, post CG_PENDING. Router map updated later by CoordGrantTracker.
__device__ void CoordGrantPoster(uint32_t found_dev, uint32_t found_slot, bool request_found);

// Phase 4B provider-initiate seam (CoordType dispatch). Claim stays generic in CoordGrantPoster;
// these two leaves hold the type-specific pre-claim guard and resource allocation.
__device__ bool     FulfillPreClaimCheck(CoordType t, uint32_t expert_id);
__device__ uint32_t FulfillResourceAlloc(CoordType t, CoordRequest& req,
                                         uint32_t req_dev, uint32_t req_slot);

// ======================================
// Top-level daemon entry points
// Block 2: CoordRequester        — hotspot detection + request posting
// Block 3: CoordRequestTracker   — request state machine (continuous)
// Block 4: CoordProvider         — idle check + request seeking + grant posting
// Block 5: CoordGrantTracker     — grant confirmation + memcpy + cleanup (continuous)
// Block 6: HostCommandDecoder   — host command queue consumer
// ======================================

__device__ void CoordRequester();
__device__ void CoordRequestTracker();
__device__ void CoordProvider();
__device__ void CoordGrantTracker();
__device__ void HostCommandDecoder();

#endif // COORDINATE_DAEMONS_CUH
