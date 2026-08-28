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
// Tables are defined in src/registries.cu and filled per device by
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
// by another notch would just move the next collision: models/qwen27b_contract.cuh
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
// V2 dependency graph sidecar (design_V2_depgraph.md): the static topology
// (L4/n_levels) born with the SOP at registration, uploaded by InitRegistries
// next to g_sop_table. Token-independent; JobIssuer memcpys it into
// ScoreBoard.graph at batch load (only L1 is token-dependent).
extern __device__ SopLevelGraph g_sop_graph[MAX_BLOCK_CLASS];

extern __device__ tapid::KernelDescriptor g_worker_desc_table[MAX_WORKER_OP];
extern __device__ uint8_t                 g_worker_desc_available[MAX_WORKER_OP];
// Tier-2 fallback body table: ops not in the Tier-1 WorkerDispatch switch run
// through here (drop-in WorkerOP without a core edit). Tier-1 ops keep the
// switch — no indirect call on the existing hot path (D4.1).
extern __device__ tapid::WorkerBodyFn     g_worker_fn_table[MAX_WORKER_OP];
extern __device__ tapid::TileStrategy     g_tile_strategy_table[MAX_TILE_STRATEGY];
extern __device__ uint8_t                 g_tile_strategy_available[MAX_TILE_STRATEGY];

// Table lookup, not switch(FuncType). A missing entry is an explicit
// unavailable result — never a Legacy fallback (DESIGN_step3 failure boundary).
__device__ inline SopLookup SopFor(BlockClass c)
{
    const uint16_t id = (uint16_t)c;
    if (id >= (uint16_t)MAX_BLOCK_CLASS || g_sop_available[id] == 0u) {
        return SopLookup{nullptr, false};
    }
    return SopLookup{&g_sop_table[id], true};
}

struct SopLevelGraphLookup {
    const SopLevelGraph* graph;
    bool available;
};

// V2 dependency graph (design_V2_depgraph.md): static-half lookup, paired with
// SopFor by node_kind. The graph rides alongside the SOP so JobIssuer can memcpy
// it into ScoreBoard.graph at batch load without re-deriving topology.
__device__ inline SopLevelGraphLookup SopLevelGraphFor(BlockClass c)
{
    const uint16_t id = (uint16_t)c;
    if (id >= (uint16_t)MAX_BLOCK_CLASS || g_sop_available[id] == 0u) {
        return SopLevelGraphLookup{nullptr, false};
    }
    return SopLevelGraphLookup{&g_sop_graph[id], true};
}

// V2: build the static graph (n_levels + L4) from a stage list. Host calls this
// at REGISTER_SOP validation (born with the SOP, token-independent) and uploads
// the result as the g_sop_graph sidecar; device uses it as the InitScoreboard
// fallback when no sidecar matches (Legacy path / EmitPerSequence firing).
// Coarse-linear for now: one stage = one level, L's parent = {L-1}. The
// DAG-capable form (multi-parent L4 derived from stage[].dep semantics, e.g.
// QK consuming both Q and K) drops in here when a DAG SOP format lands.
__host__ __device__ inline void BuildDependencyGraph(
    uint32_t n_stages, const StageDirective* stages, SopLevelGraph& out)
{
    (void)stages;   // linear derivation ignores dep semantics; DAG form consumes them
    out.n_levels = (uint16_t)n_stages;
    for (uint32_t L = 0u; L < MAX_PIPELINE_STAGES; L++) {
        for (uint32_t p = 0u; p < MAX_GRAPH_PARENTS; p++) {
            out.l4[L][p] = INVALID_LEVEL;
        }
        if (L < n_stages && L > 0u) {
            out.l4[L][0] = L - 1u;   // linear: parent = previous level
        }
    }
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

struct TileStrategyLookup {
    tapid::TileStrategy strategy;
    bool available;
};

__device__ inline TileStrategyLookup TileStrategyFor(DirectiveType directive)
{
    const uint16_t id = (uint16_t)directive;
    if (id >= (uint16_t)MAX_TILE_STRATEGY ||
        g_tile_strategy_available[id] == 0u) {
        return TileStrategyLookup{tapid::TileStrategy{}, false};
    }
    return TileStrategyLookup{g_tile_strategy_table[id], true};
}

// Topology support is independent of tiling. Fetch/fanout controls block
// movement; StageDirective.directive selects the registered tiling strategy.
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
// the whole-program computation to the host loader). Defined in src/registries.cu:
// host side reads the static-init mirror, device side reads g_sop_table. Falls
// back to the Step-2 stub demand (1 source + 1 sink) when no SOP is registered
// for the kind in this binary — load stays permissive; runtime SopFor is the
// availability authority (Gate D needs load-accepted-but-SOP-absent programs).
__host__ __device__ uint32_t SopWorkDemand(BlockClass kind, uint8_t step_flags);

// Load-time vocabulary check: a node kind is program-loadable when it is either
// in the Step-2 bring-up vocabulary (Legacy/TestA/TestB) or has a registered SOP
// in this binary (the "real SOP registry" replacement IMPLEMENT_step3 §"Existing
// Code Facts" calls for). Deliberately WEAKER than runtime SopFor availability:
// Gate D loads vocabulary-valid programs whose SOP is absent on purpose.
__host__ __device__ bool SopRegistered(BlockClass kind);

#endif  // SOP_REGISTRY_CUH
