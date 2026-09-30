#ifndef SOP_REGISTRY_CUH
#define SOP_REGISTRY_CUH

// ====================================================================
// Phase 5a · Step 3 — SOP registry device lookup (PRIVATE core header).
//
// Deliberately separate from func_registry.cuh (WorkerDispatch): SopFor
// keys the per-node-kind ISSUING recipe; WorkerDispatch keys the per-op
// COMPUTE body. JobIssuer is a thin dispatcher over this registry exactly
// as PersistentCore is over the worker registry (DESIGN_step3 §2, D1).
//
// Tables are defined in src/core/shared/registries.cu and filled per device by
// tapid::InitRegistries() (host upload of REGISTER_SOP / REGISTER_WORKER_OP
// registrations). Developer TUs never include this header — they author
// against tapid/sop.cuh + tapid/worker_op.cuh only.
// ====================================================================

#include "config.cuh"
#include "buffer_types.cuh"
#include "tapid/sop.cuh"
#include "tapid/worker_op.cuh"

// Worker-descriptor table cap (FuncType id space). Distinct from
// MAX_BLOCK_CLASS (node-kind space) — SOP and WorkerOP are related
// registries, not the same keyspace (D1). Step 4.5 raised 16 -> 32:
// the movement vocabulary (RouteByMask, id 16) overflowed the old cap.
//
// Now the WHOLE uint8_t id space, because that is what FuncType is. Raising it
// by another notch would just move the next collision: models/model_assembly/qwen3_6_27b_dense/model_spec.cuh
// documents "client range starts at 64" and allocates 64..75 plus 127, so a cap of
// 32 contradicted the contract outright (`REGISTER_WORKER_OP qwen27b_example_scale:
// id 127 >= MAX_WORKER_OP 32`). The tables are indexed by id, so covering the full
// range is what makes a plain-cast id allocation safe -- which is the property that
// lets a new kernel register without a core edit.
//
// Cost is 3.3 KB of __device__ globals (4B descriptor + 1B available + 8B fn per
// id) against 416 B before. Lookups are indexed, not scanned, so nothing gets
// slower; only the cold init loops grow.
static const size_t MAX_WORKER_OP = 256;   // FuncType is uint8_t: the entire keyspace

extern __device__ SOP     g_sop_table[MAX_BLOCK_CLASS];
extern __device__ uint8_t g_sop_available[MAX_BLOCK_CLASS];

// Issue #187 variant table: g_sop_variant[logical_kind][degree_idx] is the
// BlockClass of the registered TP-variant SOP (0 = none). degree_idx maps
// tp_degree {1,2,4,8} -> {0,1,2,3}. Filled by REGISTER_SOP_VARIANT and uploaded
// by InitRegistries; read by LowerProgram on the host (fail-fast mirror) and
// device (ApplySetProgram) through SopVariantFor.
extern __device__ uint16_t g_sop_variant[MAX_BLOCK_CLASS][4];

__host__ __device__ inline int SoptpDegreeIndex(uint8_t tp_degree)
{
    if (tp_degree == 2u) return 1;
    if (tp_degree == 4u) return 2;
    if (tp_degree == 8u) return 3;
    return 0;
}

// 0 = no variant registered for (kind, tp_degree). Host mirror, defined with the
// other registry mirrors in src/core/shared/registries.cu (namespace tapid).
namespace tapid { uint16_t HostSopVariantFor(BlockClass logical_kind, uint8_t tp_degree); }
__device__ inline uint16_t SopVariantFor(BlockClass logical_kind, uint8_t tp_degree)
{
    const uint16_t id = (uint16_t)logical_kind;
    if (id >= (uint16_t)MAX_BLOCK_CLASS) return 0u;
    return g_sop_variant[id][SoptpDegreeIndex(tp_degree)];
}
// Unified host/device entry used by LowerProgram (same code both sides).
__host__ __device__ inline uint16_t SopVariantForKind(BlockClass k, uint8_t tp_degree)
{
#ifdef __CUDA_ARCH__
    return SopVariantFor(k, tp_degree);
#else
    return tapid::HostSopVariantFor(k, tp_degree);
#endif
}

extern __device__ tapid::KernelDescriptor g_worker_desc_table[MAX_WORKER_OP];
extern __device__ uint8_t                 g_worker_desc_available[MAX_WORKER_OP];
// Registered body table: WorkerDispatch runs EVERY op through here, the in-tree
// builtins included (drop-in WorkerOP without a core edit). A null entry is an
// op with no body in this binary; dispatching it fails the job explicitly.
extern __device__ tapid::WorkerBodyFn     g_worker_fn_table[MAX_WORKER_OP];
extern __device__ tapid::SopTiling        g_sop_tiling_table[MAX_BLOCK_CLASS];
extern __device__ uint8_t                 g_sop_tiling_available[MAX_BLOCK_CLASS];

// Table lookup, not switch(FuncType). A missing entry is an explicit
// unavailable result — never a fallback to some default kind's SOP (DESIGN_step3
// failure boundary).
__device__ inline SopLookup SopFor(BlockClass c)
{
    const uint16_t id = (uint16_t)c;
    if (id >= (uint16_t)MAX_BLOCK_CLASS || g_sop_available[id] == 0u) {
        return SopLookup{nullptr, false};
    }
    return SopLookup{&g_sop_table[id], true};
}

struct WorkerDescLookup {
    const tapid::KernelDescriptor* desc;
    bool available;
};

__device__ inline WorkerDescLookup WorkerDescFor(FuncType ft)
{
    const uint16_t id = (uint16_t)ft;
    if (id >= (uint16_t)MAX_WORKER_OP || g_worker_desc_available[id] == 0u) {
        return WorkerDescLookup{nullptr, false};
    }
    return WorkerDescLookup{&g_worker_desc_table[id], true};
}

__device__ inline tapid::WorkerBodyFn WorkerBodyFor(FuncType ft)
{
    const uint16_t id = (uint16_t)ft;
    if (id >= (uint16_t)MAX_WORKER_OP) return nullptr;
    return g_worker_fn_table[id];
}

struct SopTilingLookup {
    tapid::SopTiling tiling;
    bool available;
};

__device__ inline SopTilingLookup SopTilingFor(BlockClass c)
{
    const uint16_t id = (uint16_t)c;
    if (id >= (uint16_t)MAX_BLOCK_CLASS ||
        g_sop_tiling_available[id] == 0u) {
        return SopTilingLookup{tapid::SopTiling{}, false};
    }
    return SopTilingLookup{g_sop_tiling_table[id], true};
}

// Topology support is independent of tiling. Fetch/fanout controls block
// movement; the node's SopTiling entry selects each stage's TileChoice.
__host__ __device__ inline bool SopTopologySupported(FetchRule fetch, FanoutRule fanout)
{
    if (fetch == FetchRule::Single && fanout == FanoutRule::SingleSink) {
        return true;
    }
    if (fetch == FetchRule::Single && fanout == FanoutRule::BulkByDevice) {
        return true;
    }
    if (fetch == FetchRule::GatherByKeyWindow && fanout == FanoutRule::SingleSink) {
        return true;
    }
    // 5a substrate pull-forward (2026-07-07): Single + LocalScatter is the local per-key
    // scatter path (receiver-side regroup into a local slab; FencedPeerStore store+fence
    // pattern). Cross-device BulkByDevice dispatch + GatherByKeyWindow+LocalScatter (mixed)
    // remain explicit unavailable until their 5b clients land.
    if (fetch == FetchRule::Single && fanout == FanoutRule::LocalScatter) {
        return true;
    }
    return false;
}

// Load-time work-slab demand of one program step, from the node kind's DECLARED
// block-set (DESIGN_step3 §9A: block-set feeds the admission-budget invariant;
// reserve_peak suffix-max is computed at load over these values — D6.10 assigns
// the whole-program computation to the host loader). Defined in src/core/shared/registries.cu:
// host side reads the static-init mirror, device side reads g_sop_table. Falls
// back to the Step-2 stub demand (1 source + 1 sink) when no SOP is registered
// for the kind in this binary. Program load never reaches that fallback — it
// rejects an unregistered kind first (SopRegistered) — so it only answers
// direct callers.
__host__ __device__ uint32_t SopWorkDemand(BlockClass kind, uint8_t step_flags);

// Interior buffers a node's stage chain needs, which is what the load-time
// interval colouring assigns and what SopWorkDemand charges. A stage's output
// lives from the stage that writes it to the stage that reads it, so consecutive
// interior intervals overlap PAIRWISE and never more: two colours suffice for
// any chain length, one for a two-stage SOP, none for a single stage. That is
// the design's "a chain's M is always 4, independent of stage count" (source +
// sink + two scratch).
//
// This is deliberately descriptor-free. AssignStaticSlabs can do better -- when
// no later stage reads the SOP source, the source colour is reusable and the
// node needs one fewer slab -- but that depends on KernelDescriptor::n_inputs,
// which is not reachable from every caller of SopWorkDemand. Charging the
// chain bound is correct and conservative: it never under-reserves.
__host__ __device__ inline uint32_t SopChainScratchSlabs(const SOP& sop)
{
    if (sop.n_stages <= 1u) return 0u;
    return sop.n_stages == 2u ? 1u : 2u;
}

// Interior (scratch) buffers the interval colouring will actually assign, including
// the extra retention a merged mixer+MLP SOP needs: when a stage's residual comes
// from an EARLIER interior output (SOP::residual_src_stage[s] = r, 0 < r < s) that
// buffer is held past its chain lifetime and the colouring needs one more slab
// beyond the 2-slot chain ping-pong. Descriptor-only (no KernelDescriptor), so it
// is callable from the device-side demand path where n_inputs is not reachable.
// Source-residual stages and no-residual stages both contribute 0 extra, which is
// why residual_src_stage==0 (source) and "no residual" can share a default.
__host__ __device__ inline uint32_t SopScratchSlabs(const SOP& sop)
{
    uint32_t scratch = SopChainScratchSlabs(sop);
    for (uint32_t s = 0u; s < sop.n_stages; s++) {
        const uint8_t r = sop.residual_src_stage[s];
        if (r != 0u && r < s) scratch += 1u;
    }
    return scratch;
}

// Load-time vocabulary check: a node kind is program-loadable exactly when it has
// a registered SOP in this binary (the "real SOP registry" replacement
// IMPLEMENT_step3 §"Existing Code Facts" calls for). Core keeps no hard-coded
// list of always-loadable kinds.
__host__ __device__ bool SopRegistered(BlockClass kind);

#endif  // SOP_REGISTRY_CUH
