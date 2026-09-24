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

// Core communication SOP node kinds (issue #187, reserved BlockClass ids
// 64-79). LowerProgram inserts these into the physical program; the SOP
// descriptors + bodies are registered by core (src/core/shared/core_comm_sops.cu).
inline constexpr BlockClass kCoreTpBcastKind = (BlockClass)64;
inline constexpr BlockClass kCoreTpSumKind   = (BlockClass)65;
inline constexpr BlockClass kCorePpRouteKind = (BlockClass)66;

// A core route SOP stores this sentinel in stage[0].params.gemm.split_k instead
// of a literal device mask: the real destinations come from the installed plan
// (FanoutMaskFor). It is nonzero, so the host graph builder and the issuer both
// treat the node as a MASKED (remote, ring-slot) fan-out, never as a local
// multi-sink fan-out; and it has no bit inside [0, MAX_DEVICES), so a stray
// legacy read of it can never name a real device.
inline constexpr uint32_t kFanoutMaskFromPlan = 0x80000000u;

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

// PP split boundary: true when layer_idx opens a new PP stage (the first layer
// of stage s, for s in [1, pp_stages)). Pure, so LowerProgram can use it on
// both host and device.
__host__ __device__ inline bool IsPpSplitLayer(const ParallelPlan& p, uint16_t layer_idx)
{
    if (p.pp_stages <= 1u) return false;
    for (uint32_t s = 1u; s < (uint32_t)p.pp_stages && s <= 3u; s++) {
        if (p.pp_split[s - 1u] != 0u &&
            (uint32_t)layer_idx == (uint32_t)p.pp_split[s - 1u]) {
            return true;
        }
    }
    return false;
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
    TpDegreeUnsupported,   // tp_degree > MAX_JOB_INPUTS until the N-way gather table (S4)
};
struct ValidateResult {
    ValidateErr err;
    PoolCheck   pool;
};

ValidateResult ValidatePlan(const ParallelPlan& p, const LaunchCaps& caps,
                            uint32_t reserve_peak_max);

// ---- PP helpers ---------------------------------------------------------

// PP stage that owns `layer_idx`: the number of split points at or below it.
__host__ __device__ inline uint32_t PpStageOfLayer(const ParallelPlan& p, uint16_t layer_idx)
{
    uint32_t stage = 0u;
    for (uint32_t s = 1u; s < (uint32_t)p.pp_stages && s <= 3u; s++) {
        if (p.pp_split[s - 1u] != 0u && (uint32_t)layer_idx >= (uint32_t)p.pp_split[s - 1u])
            stage = s;
    }
    return stage;
}

// Logical device of PP stage `stage`: the stage-th set bit of pp_group, in
// ascending order. Returns MAX_DEVICES when the group has fewer bits.
__host__ __device__ inline uint32_t PpDeviceOfStage(const ParallelPlan& p, uint32_t stage)
{
    uint32_t seen = 0u;
    for (uint32_t b = 0u; b < (uint32_t)MAX_DEVICES; b++) {
        if (((p.pp_group >> b) & 1u) == 0u) continue;
        if (seen == stage) return b;
        seen++;
    }
    return (uint32_t)MAX_DEVICES;
}

// FanoutMaskFor (§4.3) — the destination device mask of a BulkByDevice node.
// Core route SOPs carry kFanoutMaskFromPlan and are resolved here from the
// installed plan; every other SOP keeps its literal (legacy) split_k mask.
//   * core_tp_bcast: the whole TP group, self included (a rank's own partial
//     lands in its self-lane ring so core_tp_sum sees N uniform arrivals);
//   * core_pp_route: the device of the PP stage that owns `layer_idx` (the
//     route step carries the first layer of the stage it hands off to).
__host__ __device__ inline uint32_t FanoutMaskFor(const ParallelPlan& p, BlockClass kind,
                                                  uint16_t layer_idx, uint32_t legacy_mask)
{
    if (legacy_mask != kFanoutMaskFromPlan) return legacy_mask;
    if (kind == kCoreTpBcastKind) return IsTp(p) ? (uint32_t)p.tp_group : 0u;
    if (kind == kCorePpRouteKind) {
        const uint32_t dev = PpDeviceOfStage(p, PpStageOfLayer(p, layer_idx));
        return dev < (uint32_t)MAX_DEVICES ? (1u << dev) : 0u;
    }
    return 0u;   // an unknown plan-resolved kind has no destination: the claim fails loudly
}

// Gather arity of a node (§7.2): core_tp_sum reduces one partial per TP rank;
// every other gather keeps its static declaration.
__host__ __device__ inline uint32_t GatherArityFor(const ParallelPlan& p, BlockClass kind,
                                                   uint32_t declared)
{
    if (kind == kCoreTpSumKind) return IsTp(p) ? (uint32_t)p.tp_degree : 0u;
    return declared;
}

// ---- LowerProgram (§6.1/§6.2/§7.1) ---------------------------------------
// Rewrites the LOGICAL straight-line program in `steps[0, n)` into the PHYSICAL
// program IN PLACE (the buffer has `cap` slots) and returns the physical length,
// or 0 when the plan cannot be lowered (overflow, a missing (kind, tp) variant,
// or a non-straight-line logical program). `entry_pc` is remapped in place.
//
// Pure and bounded (two passes over at most `cap` steps), so the SAME code runs
// in the host fail-fast validation and in the device install — no second
// MAX_PROGRAM_STEPS buffer on the device decoder thread's stack.
//
// Rules:
//   * a plan with tp==1, pp==1 and no TP_PARTIAL mark is a verbatim no-op
//     (the G1.0 bit-identity path: not even next_pc is touched);
//   * tp>1: every logical kind is switched to its registered (kind, tp) variant,
//     and a TP_PARTIAL step becomes [compute, core_tp_bcast, core_tp_sum] — the
//     compute emits a partial, bcast lands it on every rank, sum reduces the N
//     partials in fixed rank order back into the replicated activation;
//   * tp==1 with TP_PARTIAL marks: marks are cleared, nothing is inserted;
//   * pp>1: one core_pp_route is inserted before the FIRST step of each split
//     layer (so a layer that has several SOPs is not split between devices);
//   * next_pc is rewritten as straight fallthrough; terminal steps self-loop.
__host__ __device__ inline uint32_t LowerProgramInPlace(const ParallelPlan& plan, Step* steps,
                                                        uint32_t n, uint32_t cap,
                                                        uint32_t* entry_pc)
{
    const ParallelPlan p = NormalizePlan(plan);
    if (steps == nullptr || n == 0u || n > cap) return 0u;

    bool any_mark = false;
    for (uint32_t i = 0u; i < n; i++) {
        if ((steps[i].flags & STEP_FLAG_TP_PARTIAL) != 0u) { any_mark = true; break; }
    }
    if (!IsTp(p) && p.pp_stages <= 1u && !any_mark) return n;   // verbatim

    // Lowering assumes the folded straight-line program the unroll produces.
    for (uint32_t i = 0u; i < n; i++) {
        const bool terminal = (steps[i].flags & STEP_FLAG_TERMINAL) != 0u;
        if (terminal ? steps[i].next_pc != i : steps[i].next_pc != i + 1u) return 0u;
    }

    // Pass 1: physical length, variant availability, entry remap.
    uint32_t out = 0u;
    uint32_t new_entry = 0u;
    bool pp_split_seen[3] = {false, false, false};
    for (uint32_t i = 0u; i < n; i++) {
        const Step& L = steps[i];
        const bool route_here = p.pp_stages > 1u && IsPpSplitLayer(p, L.layer_idx) &&
                                (i == 0u || steps[i - 1u].layer_idx != L.layer_idx);
        if (route_here) {
            for (uint32_t s = 0u; s + 1u < (uint32_t)p.pp_stages; s++)
                if ((uint32_t)L.layer_idx == (uint32_t)p.pp_split[s])
                    pp_split_seen[s] = true;
        }
        if (entry_pc != nullptr && i == *entry_pc) new_entry = out;
        if (route_here) out++;
        if (IsTp(p) && SopVariantForKind(L.node_kind, p.tp_degree) == 0u) return 0u;
        out += (IsTp(p) && (L.flags & STEP_FLAG_TP_PARTIAL) != 0u) ? 3u : 1u;
        if (out > cap) return 0u;
    }
    for (uint32_t s = 0u; s + 1u < (uint32_t)p.pp_stages; s++)
        if (!pp_split_seen[s]) return 0u;
    const uint32_t n_phys = out;

    // Pass 2: fill backwards. Every logical step moves to an index >= its own,
    // so walking from the end never overwrites a step that is still unread.
    uint32_t w = n_phys;
    for (uint32_t k = n; k > 0u; k--) {
        const uint32_t i = k - 1u;
        const Step L = steps[i];
        const bool route_here = p.pp_stages > 1u && IsPpSplitLayer(p, L.layer_idx) &&
                                (i == 0u || steps[i - 1u].layer_idx != L.layer_idx);
        const bool partial = (L.flags & STEP_FLAG_TP_PARTIAL) != 0u;
        Step compute = L;
        compute.flags = (uint8_t)(L.flags & ~STEP_FLAG_TP_PARTIAL);
        if (IsTp(p)) compute.node_kind = (BlockClass)SopVariantForKind(L.node_kind, p.tp_degree);
        if (IsTp(p) && partial) {
            Step sum{};
            sum.node_kind = kCoreTpSumKind;
            sum.layer_idx = L.layer_idx;
            sum.flags = (uint8_t)(compute.flags & (STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META));
            Step bcast{};
            bcast.node_kind = kCoreTpBcastKind;
            bcast.layer_idx = L.layer_idx;
            compute.flags = (uint8_t)(compute.flags & ~(STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META));
            steps[--w] = sum;
            steps[--w] = bcast;
            steps[--w] = compute;
        } else {
            steps[--w] = compute;
        }
        if (route_here) {
            Step route{};
            route.node_kind = kCorePpRouteKind;
            route.layer_idx = L.layer_idx;
            steps[--w] = route;
        }
    }

    for (uint32_t i = 0u; i < n_phys; i++) {
        steps[i].next_pc = ((steps[i].flags & STEP_FLAG_TERMINAL) != 0u || i + 1u >= n_phys)
                               ? i : i + 1u;
    }
    if (entry_pc != nullptr) *entry_pc = new_entry;
    return n_phys;
}

// ---- plan transport (host -> device) ---------------------------------------
// The SetProgram command payload is pinned at CMD_PAYLOAD_BYTES, so the plan
// travels separately: the host writes the per-device MAILBOX (after the old
// program has drained, before the SetProgram command), ApplySetProgram reads it
// to lower the program, and copies it into the INSTALLED slot inside the same
// seqlock write window that publishes the steps. Readers (JobIssuer) use the
// installed slot only. Both are plain device globals written between quiesced
// installs; LoadPlan reads through volatile words so no stale L1 line survives
// an install.
#ifdef __CUDACC__
extern __device__ ParallelPlan g_plan_mailbox;
extern __device__ ParallelPlan g_plan_installed;

__device__ inline ParallelPlan LoadPlan(const ParallelPlan* src)
{
    // Byte-wise: ParallelPlan is packed (alignment 1), so word loads could be
    // misaligned. Sixteen volatile byte loads per read is negligible.
    ParallelPlan out{};
    const volatile uint8_t* b = reinterpret_cast<const volatile uint8_t*>(src);
    uint8_t* o = reinterpret_cast<uint8_t*>(&out);
    for (uint32_t i = 0u; i < (uint32_t)sizeof(ParallelPlan); i++) o[i] = b[i];
    return out;
}
#endif

// Host: publish `plan` into the CURRENT device's mailbox (caller did
// cudaSetDevice). Returns false on a CUDA error.
bool PublishPlanMailbox(const ParallelPlan& plan);

}  // namespace tapid::ps

#endif  // PARALLEL_STRATEGIES_CUH
