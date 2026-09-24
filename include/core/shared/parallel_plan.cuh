#ifndef PARALLEL_PLAN_CUH
#define PARALLEL_PLAN_CUH

// ====================================================================
// parallel_plan.cuh — the ParallelPlan POD and the installed-plan loader
// (issue #187). A LEAF header: it depends only on config.cuh, so low-level
// SDK headers (tapid/worker_op.cuh) can read the installed plan without
// pulling in the policy module (parallel_strategies.cuh), which itself
// depends on the SOP registry and would form an include cycle.
// ====================================================================

#include <cstdint>

#include "config.cuh"

namespace tapid::ps {

// PLAN_VERIFY_REPLICAS — when set, every TP rank publishes its terminal output
// and the host bitwise-compares the N replicas before returning the owner's.
inline constexpr uint8_t PLAN_VERIFY_REPLICAS = 0x1u;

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
    uint8_t  residual_owner;   // logical device id in tp_group; adds residual and owns terminal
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

}  // namespace tapid::ps

#endif  // PARALLEL_PLAN_CUH
