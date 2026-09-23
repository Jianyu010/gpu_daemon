#ifndef GRAPH_INSTANCE_CUH
#define GRAPH_INSTANCE_CUH

// ====================================================================
// graph_instance.cuh — per-ScoreBoard graph state + device-local watchdog.
//
// The retired per-tile CSR instance (DependencyList / GraphFrontier /
// GraphInstance and the SS3–SS5 acquire/retire machinery) lived here through
// the S5 transition and has since been removed. What remains is the mutable,
// ScoreBoard-owned state the dynamic graph path and health sweep still need:
// the batch-gating flags and the wide watchdog record. The dynamic runtime
// (DynamicGraphInstance / DynamicListState / DynamicFrontier) lives in
// graph_orchestration.cuh; ScoreBoard embeds it by pointer.
//
// This header still must not include buffer_types.cuh, tapid/sop.cuh or
// auxiliary.cuh — buffer_types.cuh includes it, and DataBlock is used through
// a pointer only and is forward declared.
// ====================================================================

#include <cstdint>

#include <cuda/atomic>

#include "capacity.cuh"
#include "config.cuh"

struct DataBlock;

namespace tapid::graph {

// DynamicGraphInstance::flags — this batch cannot finish on local work alone:
// it is gathering rows another device (or a later submission) still has to
// deliver. Locally that is indistinguishable from a wedge, so the device-local
// watchdog declines to judge it. The movement gate leans on this: one arm of a
// sequence sleeps 2 s on dev1 while dev0's board sits with its consume list
// owing work and no worker of its own to blame.
inline constexpr uint16_t kInstanceAwaitsArrival = 1u << 0u;

// ---- device-local watchdog (design §9) -----------------------------------
//
// The host used to poll N x 312 KB of ScoreBoard to answer "is this device
// making progress". It cannot answer it correctly: that cudaMemcpy is not a
// consistent snapshot, so it can see a released slab beside a counter that has
// not advanced and report a stall that never happened. A device CTA reads the
// same coherence domain and evaluates the invariant coherently, and the host
// polls one 64-byte record per card instead.
//
// heartbeat, not a status bit: the host must be able to tell "the watchdog says
// everything is fine" from "the watchdog itself died". Only an advancing
// counter separates those.
struct DeviceHealth {
    uint64_t heartbeat;         // +1 per sweep — the host checks it advances
    uint64_t sweep_ns;          // cost of the last sweep
    uint32_t stalled_sb_mask;   // scoreboards with work that stopped advancing
    uint32_t stalled_list_id;   // first stuck list (global template id)
    uint32_t leaked_slab_mask;  // idle scoreboards still holding ledger slabs
    uint32_t worst_stall_ms;
    // §9 sketches reserved[4]. One word is spent on the completion mask, which
    // is what lets the watchdog's classification be compared against the
    // ScoreBoardWatcher's while both are alive (S3-S5); `contradictions` counts
    // any scoreboard classified both complete and stalled, which cannot happen
    // from one consistent read and so is a hard bug signal.
    uint32_t complete_sb_mask;
    uint32_t contradictions;
    uint32_t reserved[6];
};
static_assert(sizeof(DeviceHealth) == 64,
              "DeviceHealth is the 64-byte record the host polls (design 9)");

inline constexpr uint32_t kNoStalledList = 0xFFFFFFFFu;

// Device-private sweep state. Separate from DeviceHealth because that record is
// the host-visible ABI and this is bookkeeping the host never reads.
struct HealthTracker {
    uint64_t last_sweep_ns;
    uint32_t last_finished[N_SCORE_BOARD];
    uint64_t last_change_ns[N_SCORE_BOARD];
    int32_t  last_epoch[N_SCORE_BOARD];
};

}  // namespace tapid::graph

#endif  // GRAPH_INSTANCE_CUH
