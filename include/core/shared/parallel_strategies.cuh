#ifndef PARALLEL_STRATEGIES_CUH
#define PARALLEL_STRATEGIES_CUH

// ====================================================================
// parallel_strategies.cuh — parallel-strategy policy module (issue #187).
//
// The ParallelPlan is the deployment declared AT LOAD TIME (the middle of the
// three compile / launch / load layers in DESIGN §3): it maps ONE batch onto
// the launched device set. It is orthogonal to SchedMode (T/L/P), which
// interleaves MANY batches. Contains:
//   * the 16-byte ParallelPlan carried in the program header;
//   * PLAN_VERIFY_REPLICAS and the compatibility marks;
//   * __host__ __device__ pure policy functions (GatherLanes / FeedTargets /
//     TerminalAction / FanoutMask / EntryAdmit / LowerProgram);
//   * ValidatePlan — host-side load-time cross-checks (I1-I3, §5).
//
// Dependency rule (§4.1): this header depends ONLY on the shared ABI
// (buffer_types / config / capacity / sop_registry). It must never include
// host_scheduler, scheduler_daemons, pipeline_validate, or graph_builder.
// LowerProgram's step-rewrite helpers and the host-side table-driven parts of
// ValidatePlan live in src/core/shared/parallel_strategies.cu.
// ====================================================================

#include <cstdint>

#include "capacity.cuh"
#include "config.cuh"
#include "buffer_types.cuh"
#include "sop_registry.cuh"

namespace tapid::ps {

// PLAN_VERIFY_REPLICAS — when set, every TP rank publishes its terminal output
// and the host bitwise-compares the N replicas before returning the owner's.
inline constexpr uint8_t PLAN_VERIFY_REPLICAS = 0x1u;

// Semantic marks riding the free Step.flags bits (§6.2). EP bits (0x10/0x20)
// are reserved for issue #188 and are NOT defined here.
inline constexpr uint8_t STEP_FLAG_TP_PARTIAL = 0x08u;

// ParallelPlan — 16 bytes, carried in the program header (§4.2). Masks are
// uint8 because MAX_DEVICES <= 8; widened when the node outgrows 8 cards.
//
// Field order and width are ABI: the header walks the plan byte-for-byte.
#pragma pack(push, 1)
struct ParallelPlan {
    uint8_t  tp_degree;        // 1 = off
    uint8_t  tp_group;         // logical-device bitmask of the TP group
    uint8_t  ep_group;         // devices that own routed experts; 0 = no EP
    uint8_t  mixer_group;      // devices that accept host feed (DP set / AFD A set); 0 = legacy
    uint8_t  pp_stages;        // 1 = off; >1 = contiguous layer ranges over pp_group
    uint8_t  pp_group;         // devices of the PP chain, in order of set bits
    uint16_t pp_split[3];      // first layer of stage 1..3 (up to 4 stages at MAX_DEVICES=4)
    uint8_t  inflight_quota;   // per-origin admitted-batch cap C; 0 = unlimited (legacy)
    uint8_t  residual_owner;   // TP rank that adds the residual and owns the terminal
    uint8_t  flags;            // PLAN_VERIFY_REPLICAS
    uint8_t  _pad;
};
#pragma pack(pop)

static_assert(sizeof(ParallelPlan) == 16, "ParallelPlan is the 16-byte program-header ABI");

// The load-time default: single-card, no TP/EP/PP, legacy feed. This is exactly
// today's behaviour — `deployment=None` and tp=1 both produce it, and it must
// not perturb the physical program (G1.0).
inline constexpr ParallelPlan MakeDefaultPlan()
{
    ParallelPlan p{};
    p.tp_degree = 1u;
    p.pp_stages = 1u;
    return p;
}

// ---- pure policy helpers (§4.3) --------------------------------------

// Number of set bits in a device mask (MAX_DEVICES <= 8 fits in uint8).
__host__ __device__ inline uint32_t PopcountDevices(uint8_t mask)
{
    uint32_t n = 0u;
    for (uint32_t b = 0u; b < (uint32_t)MAX_DEVICES; b++) {
        if ((mask >> b) & 1u) n++;
    }
    return n;
}

__host__ __device__ inline bool IsTp(const ParallelPlan& p)
{
    return p.tp_degree > 1u;
}

// Normalize a zero-initialized plan (e.g. a zeroed Placement) to the explicit
// single-card defaults. tp_degree==0 and pp_stages==0 are read as "1".
__host__ __device__ inline ParallelPlan NormalizePlan(const ParallelPlan& p)
{
    ParallelPlan n = p;
    if (n.tp_degree == 0u) n.tp_degree = 1u;
    if (n.pp_stages == 0u) n.pp_stages = 1u;
    return n;
}

// GatherLanes — the device lanes a TP sum node listens on (§4.3/§7.2). The
// static half (written into the graph at install) is the whole TP group.
__host__ __device__ inline uint8_t GatherLanes(const ParallelPlan& p)
{
    return IsTp(p) ? p.tp_group : 0u;
}

// FeedTargets — which devices receive a host-submitted batch (§4.3/§7.3).
// TP feeds the whole group (RouteToAllRanks); everything else falls back to a
// single hint device (legacy RouteToDevice). Returns a device mask.
__host__ __device__ inline uint8_t FeedTargets(const ParallelPlan& p, uint32_t hint)
{
    if (IsTp(p)) return p.tp_group;
    return (uint8_t)(1u << (hint & ((uint32_t)MAX_DEVICES - 1u)));
}

// TerminalAction — TP default publishes only on the residual owner; the other
// ranks release in place. VERIFY_REPLICAS forces every rank to publish.
__host__ __device__ inline bool PublishTerminal(const ParallelPlan& p, uint32_t self_device)
{
    if (IsTp(p)) {
        if ((p.flags & PLAN_VERIFY_REPLICAS) != 0u) return true;
        return self_device == (uint32_t)p.residual_owner;
    }
    return true;
}

// EntryAdmit (§5): under TP a batch is admitted ONLY when its feed_seq equals
// next_seq (strict), not the minimum present. Returns true when the candidate
// is admissible given the plan and the current next sequence.
__host__ __device__ inline bool EntryAdmit(const ParallelPlan& p, uint64_t feed_seq,
                                           uint64_t next_seq)
{
    if (!IsTp(p)) return true;
    return feed_seq == next_seq;
}

// Inflight F for I1 (§5): TP keeps one replica per rank of each admitted
// batch, so F = quota; DP+EP / AFD keep one per origin, so F = Sigma quota.
// A 0 quota means "unlimited" (legacy), which has no I1 constraint.
__host__ __device__ inline uint32_t InflightFactor(const ParallelPlan& p)
{
    return p.inflight_quota;
}

// LaunchCaps — the realized launch-time resources ValidatePlan checks the plan
// against (compiled caps are the table extents; these are the ACTIVE values).
struct LaunchCaps {
    uint32_t active_devices;     // = HostScheduler::active_device_count()
    uint32_t work_slabs;         // = d_config.work_slabs
    uint32_t recv_ring_depth;    // = d_config.recv_ring_depth
};

// Chance the launch pools are large enough for this plan (§5, I1/I2). Pure:
// host and device can both call it. reserve_peak_max is the program's entry
// suffix-max work-slab demand.
struct PoolCheck {
    bool    ok;
    // Which launch knob to raise, and to what minimum (0 = satisfied).
    uint32_t need_work_slabs;
    uint32_t need_recv_ring_depth;
};

__host__ __device__ inline PoolCheck CheckPoolSufficiency(const ParallelPlan& p,
                                                          const LaunchCaps& caps,
                                                          uint32_t reserve_peak_max)
{
    PoolCheck c{true, 0u, 0u};
    if (p.inflight_quota == 0u) return c;   // legacy: unlimited, unconstrained

    // I1: F * reserve_peak_max + MAX_COMBINE_WINDOWS <= work_slabs.
    const uint32_t f = InflightFactor(p);
    uint64_t need = (uint64_t)f * (uint64_t)reserve_peak_max +
                    (uint64_t)MAX_COMBINE_WINDOWS;
    if (need > (uint64_t)caps.work_slabs) {
        c.ok = false;
        c.need_work_slabs = (uint32_t)need;
    }

    // I2 (TP only): recv_ring_depth >= 2 * quota.
    if (IsTp(p)) {
        const uint32_t need_depth = 2u * p.inflight_quota;
        if (need_depth > caps.recv_ring_depth) {
            c.ok = false;
            c.need_recv_ring_depth = need_depth;
        }
    }
    return c;
}

// ValidatePlan — host-side load-time check (DESIGN §5). Verifies group masks
// fit the launched device set, tp_degree/pp_stages agree with their masks, and
// the launch pools satisfy I1 (and I2 for TP, `full` only). Model-specific
// checks (head divisibility, weight shard counts) are layered on by the loader
// (S5) via ValidateModelSharding, NOT here: this module owns deployment shape
// only, the model owns its own arity.
//
// Returns false and fills `err_kind` with a stable code the caller maps to a
// "raise <launch-param>" message.
enum class ValidateErr : uint8_t {
    Ok = 0,
    TpGroupOutOfRange,
    PpGroupOutOfRange,
    EpGroupOutOfRange,
    MixerGroupOutOfRange,
    TpDegreeMismatch,
    PpStagesMismatch,
    PoolInsufficient,
};
struct ValidateResult {
    ValidateErr err;
    PoolCheck   pool;
};

ValidateResult ValidatePlan(const ParallelPlan& p, const LaunchCaps& caps,
                            uint32_t reserve_peak_max);

// ---- LowerProgram (§6.3/§7.1), lowered in ValidateAndUnrollProgram -------
// Pure __host__ __device__: runs on the host (fail-fast) and on the device
// (ApplySetProgram) over the same code. Emits the PHYSICAL step sequence from
// the LOGICAL one: inserts core_tp_bcast/core_tp_sum around TP_PARTIAL steps
// when tp>1, inserts core_pp_route at each plan.pp_split boundary, and switches
// each logical kind to the (logical kind, tp_degree) SOP variant. Bounded
// loops only (MAX_PROGRAM_STEPS).
//
// physical_cap must be MAX_PROGRAM_STEPS; returns the number of physical steps,
// or 0 on overflow/missing-variant (the caller reports InvalidPayload).
uint32_t LowerProgram(const ParallelPlan& p, const Step* logical, uint32_t n_logical,
                      Step* physical, uint32_t physical_cap);

}  // namespace tapid::ps

#endif  // PARALLEL_STRATEGIES_CUH