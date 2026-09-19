// step6p5_coord.cu — Phase 5a · Step 6.5 SDK-only coordination TU
// (DESIGN_step6p5 §2.1 / IMPLEMENT_step6p5 §2 D4).
//
// A developer TU includes ONLY tapid/coordination.cuh (plus the sibling public
// helper step6p5_vocabulary.cuh). It registers two coordination protocols
// beside the Step-6.5 inference pipeline and proves they can be enabled,
// retuned, disabled, and fired through the runtime facade + existing test hooks
// with no daemon edit:
//
//   - Persistent protocol (CondPersistent/CoordPersistent): a synthetic
//     "scale profile" style condition whose GrantOP.propose_transport returns
//     DirectWriteIntent. With xfer.bytes == 0 the daemon's CoordDirectTransport
//     advances the state machine without a peer write (the FencedPeerStore step
//     is skipped), so the direct-transport seam is re-exercised beside inference
//     with zero data-plane risk.
//   - One-shot protocol (CondOneShot/CoordOneShot): a test event that runs the
//     direct path then self-reclaims via the generic OneShot lifecycle reclaim
//     in FulfillFinalizeDispatch.
//
// Bring-up scoping (see README / PROGRESS): the one-shot does NOT drive the
// host-signal DMA path. EmitTransportSignal forces SignalId::ExpertShareDma for
// any non-test CoordType and stamps instr.src = req.payload.expert_share.matrix
// (null for an injected request) + instr.size = MATRIX_BYTES, which would
// hijack the production 256 MiB DMA handler. The registered Immediate
// host-signal handler is instead exercised through HostScheduler::
// TriggerHostSignalProbe (the existing public test hook), which honors an
// arbitrary signal_id and neutralizes the cell's transport fields.

#include <cstdint>

#include <cuda_runtime.h>   // cudaStream_t (host-signal handler signature)

#include "tapid/coordination.cuh"   // the ONLY tapid header this TU's leaves use

#include "step6p5_vocabulary.cuh"

namespace {

// Protocol-private payload carried over the wildcard user[] words — the typed
// view (DESIGN §5B) is the ONLY way this TU reads/writes these fields.
struct Step6p5Event {
    uint32_t magic;
    uint32_t cookie;
    uint32_t finalize_marker;   // witness word stamped by GrantOP.finalize
};

// ---- Persistent protocol (type 21) ----

// CoordTriggerFn. Inert: returns false so the coordinator's periodic condition
// scan never auto-fires (the test drives the lifecycle through
// HostScheduler::InjectTestCoord, which bypasses the trigger). The leaf is
// still registered + callable; a real protocol would detect a condition here.
__device__ bool Step6p5PersistentTriggerFn(void* /*context*/, CoordTriggerEvent* out)
{
    if (out != nullptr) {
        out->condition = step6p5_ids::CondPersistent;
        out->raises    = step6p5_ids::CoordPersistent;
    }
    return false;
}

// RequestBuildFn. Injection does not call this (CoordTestInject constructs the
// request inline), but it is the SDK-correct shape for a trigger-driven event.
__device__ void Step6p5PersistentBuildRequest(CoordRequest* out, const CoordTriggerEvent* ev)
{
    out->type = step6p5_ids::CoordPersistent;
    auto& dst = tapid::CoordUserView<Step6p5Event>(out->user);
    const auto& src = tapid::CoordUserView<const Step6p5Event>(ev->user);
    dst = src;
}

__device__ bool     Step6p5PersistentCanTake(const CoordRequest* /*req*/) { return true; }
__device__ uint32_t Step6p5PersistentClaim(CoordRequest* /*req*/, uint32_t /*req_dev*/,
                                           uint32_t /*req_slot*/) { return 0u; }

// GrantProposeTransportFn — return true => DirectWriteIntent. The Grant daemon
// takes the CoordDirectTransport branch; with xfer.bytes == 0 the FencedPeerStore
// is skipped and the state advances through CompleteDirectTransport. This is
// the Step-5 direct-transport seam (D5.6) re-exercised beside inference.
__device__ bool Step6p5PersistentProposeTransport(CoordGrant* /*grant*/, CoordRequest* /*req*/)
{
    return true;
}

// GrantFinalizeFn — publish the type-specific side effect (a marker into the
// requester's user[2]) and advance the state machine to the persistent end
// state (CR_FULFILLED / CG_ACTIVE). The generic OneShot reclaim is skipped
// (lifecycle == Persistent), so the grant stays CG_ACTIVE until revoked.
__device__ void Step6p5PersistentFinalize(CoordGrant* grant, CoordRequest* req,
                                          uint32_t /*swap_slot*/)
{
    if (req != nullptr) {
        auto& ev = tapid::CoordUserView<Step6p5Event>(req->user);
        ev.finalize_marker = 0x6A65u;   // "6p5" witness the finalize leaf ran
        req->status.store(CR_FULFILLED, cuda::memory_order_release);
    }
    if (grant != nullptr) {
        grant->status.store(CG_ACTIVE, cuda::memory_order_release);
    }
}

// GrantRetractDrainFn — required for Persistent (CoordLifecycleHookOk). A real
// protocol would drain its resource here; this synthetic one has none, so it
// reports drain-complete immediately.
__device__ bool Step6p5PersistentRetractDrain(CoordGrant* /*grant*/) { return true; }

constexpr CoordProtocol STEP6P5_PERSISTENT_PROTO{
    /*lifecycle=*/CoordLifecycle::Persistent,
    /*establish=*/CoordSegmentPolicy{},
    /*steady_or_retract=*/CoordSegmentPolicy{},
};

// ---- One-shot protocol (type 22) ----

__device__ bool Step6p5OneShotTriggerFn(void* /*context*/, CoordTriggerEvent* out)
{
    if (out != nullptr) {
        out->condition = step6p5_ids::CondOneShot;
        out->raises    = step6p5_ids::CoordOneShot;
    }
    return false;   // inert; driven by InjectTestCoord
}

__device__ void Step6p5OneShotBuildRequest(CoordRequest* out, const CoordTriggerEvent* ev)
{
    out->type = step6p5_ids::CoordOneShot;
    auto& dst = tapid::CoordUserView<Step6p5Event>(out->user);
    const auto& src = tapid::CoordUserView<const Step6p5Event>(ev->user);
    dst = src;
}

__device__ bool     Step6p5OneShotCanTake(const CoordRequest* /*req*/) { return true; }
__device__ uint32_t Step6p5OneShotClaim(CoordRequest* /*req*/, uint32_t /*req_dev*/,
                                        uint32_t /*req_slot*/) { return 0u; }

// DirectWriteIntent for the one-shot too: avoids the host-signal DMA hijack
// (see file header). The generic OneShot reclaim in FulfillFinalizeDispatch
// self-reclaims the grant after finalize.
__device__ bool Step6p5OneShotProposeTransport(CoordGrant* /*grant*/, CoordRequest* /*req*/)
{
    return true;
}

__device__ void Step6p5OneShotFinalize(CoordGrant* /*grant*/, CoordRequest* req,
                                       uint32_t /*swap_slot*/)
{
    if (req != nullptr) {
        auto& ev = tapid::CoordUserView<Step6p5Event>(req->user);
        ev.finalize_marker = 0x6A65u;
        req->status.store(CR_FULFILLED, cuda::memory_order_release);
        // The generic OneShot reclaim path (FulfillFinalizeDispatch) sets
        // CR_CANCELED + CG_EMPTY and arms the request baton after this returns.
    }
}

constexpr CoordProtocol STEP6P5_ONESHOT_PROTO{
    /*lifecycle=*/CoordLifecycle::OneShot,
    /*establish=*/CoordSegmentPolicy{},
    /*steady_or_retract=*/CoordSegmentPolicy{},
};

// ---- Host-signal handler (id 11) ----
//
// Immediate completion: the host monitor invokes this handler then sets
// cell.state = 2 (done) itself (device_agent.cu), so this body only needs to
// read the payload. Exercised through HostScheduler::TriggerHostSignalProbe,
// NOT through the Grant daemon's host-signal DMA path (see file header).
void Step6p5HostSignalHandler(const HostSignalCell& cell, cudaStream_t /*stream*/)
{
    uint32_t payload[HOST_SIGNAL_PAYLOAD_WORDS]{};
    for (uint32_t i = 0; i < HOST_SIGNAL_PAYLOAD_WORDS; i++) payload[i] = cell.payload[i];
    const auto& ev = tapid::HostSignalView<Step6p5Event>(payload);
    (void)ev.magic; (void)ev.cookie; (void)ev.finalize_marker;
}

}  // namespace

REGISTER_COORD_TRIGGER(step6p5_persistent_ctrigger, step6p5_ids::CondPersistent,
                       step6p5_ids::CoordPersistent, Step6p5PersistentTriggerFn);
REGISTER_REQUEST_OP(step6p5_persistent_req, step6p5_ids::CoordPersistent,
                     Step6p5PersistentBuildRequest, /*retract=*/nullptr, /*finalize=*/nullptr);
REGISTER_GRANT_OP(step6p5_persistent_grant, step6p5_ids::CoordPersistent,
                  Step6p5PersistentCanTake, Step6p5PersistentClaim,
                  Step6p5PersistentProposeTransport, Step6p5PersistentFinalize,
                  Step6p5PersistentRetractDrain);
REGISTER_COORD_PROTOCOL(step6p5_persistent_proto, step6p5_ids::CoordPersistent,
                        STEP6P5_PERSISTENT_PROTO);

REGISTER_COORD_TRIGGER(step6p5_oneshot_ctrigger, step6p5_ids::CondOneShot,
                       step6p5_ids::CoordOneShot, Step6p5OneShotTriggerFn);
REGISTER_REQUEST_OP(step6p5_oneshot_req, step6p5_ids::CoordOneShot,
                     Step6p5OneShotBuildRequest, /*retract=*/nullptr, /*finalize=*/nullptr);
REGISTER_GRANT_OP(step6p5_oneshot_grant, step6p5_ids::CoordOneShot,
                  Step6p5OneShotCanTake, Step6p5OneShotClaim,
                  Step6p5OneShotProposeTransport, Step6p5OneShotFinalize,
                  /*retract_drain=*/nullptr);
REGISTER_COORD_PROTOCOL(step6p5_oneshot_proto, step6p5_ids::CoordOneShot,
                        STEP6P5_ONESHOT_PROTO);

REGISTER_HOST_SIGNAL(step6p5_hsig, step6p5_ids::SignalStep6p5,
                     Step6p5HostSignalHandler, HostSignalCompletion::Immediate);
