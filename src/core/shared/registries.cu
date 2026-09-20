// registries.cu — Phase 5a Step 3: registry storage + host upload.
//
// Device tables for SopFor / WorkerDescFor / the unified registered body table, the
// process-wide host registration list behind REGISTER_SOP / REGISTER_WORKER_OP,
// the host SOP mirror for load-time budget derivation, and tapid::InitRegistries()
// (the Step-6 §2.1 shared registrar upload, pulled forward by Step 3).

#include <cstdio>
#include <cstring>

#include <cuda_runtime.h>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/shared/sop_registry.cuh"
#include "tapid/registry.cuh"
#include "tapid/coordination.cuh"
#include "tapid/worker_op.cuh"

// ---- device registry tables (declared extern in sop_registry.cuh) ----

__device__ SOP     g_sop_table[MAX_BLOCK_CLASS];
__device__ uint8_t g_sop_available[MAX_BLOCK_CLASS];

__device__ tapid::KernelDescriptor g_worker_desc_table[MAX_WORKER_OP];
__device__ uint8_t                 g_worker_desc_available[MAX_WORKER_OP];
__device__ tapid::WorkerBodyFn     g_worker_fn_table[MAX_WORKER_OP];
__device__ tapid::TileStrategy     g_tile_strategy_table[MAX_TILE_STRATEGY];
__device__ uint8_t                 g_tile_strategy_available[MAX_TILE_STRATEGY];
__device__ tapid::SopTiling        g_sop_tiling_table[MAX_BLOCK_CLASS];
__device__ uint8_t                 g_sop_tiling_available[MAX_BLOCK_CLASS];
__device__ tapid::StageTilingFn    g_default_stage_tiling_fn =
    tapid::DefaultStageTiling;

__device__ CoordTrigger  g_coord_triggers[MAX_CONDITION_TYPE];
__device__ RequestOP     g_request_ops[MAX_COORD_TYPE];
__device__ GrantOP       g_grant_ops[MAX_COORD_TYPE];
__device__ CoordProtocol g_coord_proto[MAX_COORD_TYPE];
__device__ uint8_t       g_coord_trigger_available[MAX_CONDITION_TYPE];
__device__ uint8_t       g_request_op_available[MAX_COORD_TYPE];
__device__ uint8_t       g_grant_op_available[MAX_COORD_TYPE];
__device__ uint8_t       g_coord_proto_available[MAX_COORD_TYPE];
__device__ CoordTriggerControl g_coord_trigger_control;
// Device-visible host-signal availability (the host handler table g_host_signal_handlers lives on
// the host, driving ActionMonitor; the device needs its own availability mirror so EmitHostSignal
// can reject an unregistered signal id explicitly instead of publishing a cell nobody handles).
__device__ uint8_t       g_host_signal_available[MAX_HOST_SIGNAL];

namespace {

__host__ __device__ bool UniformPlan(const tapid::TileStrategyInput& input,
                                     tapid::StageTilePlan& out)
{
    const tapid::KernelDescriptor* desc = nullptr;
    if (input.stage != nullptr) {
#if defined(__CUDA_ARCH__)
        const WorkerDescLookup lookup = WorkerDescFor(input.stage->func);
        if (lookup.available) desc = lookup.desc;
#else
        desc = tapid::HostWorkerDescriptorFor(input.stage->func);
#endif
    }
    const uint32_t tile_cols =
        (desc != nullptr && desc->shape == StageShape::RowReduce)
            ? input.cols : (uint32_t)COL_DIM_PER_BLOCK;
    out = tapid::PlanRect2D(input.rows, input.cols,
                            (uint32_t)ROW_DIM_PER_BLOCK,
                            tile_cols);
    return out.job_count != 0u;
}

__host__ __device__ bool UniformDecode(const tapid::TileStrategyInput& input,
                                          const tapid::StageTilePlan& plan,
                                          uint32_t tile_idx,
                                          tapid::DecodedTile& out)
{
    return tapid::DecodeRect2D(input.rows, input.cols,
                               plan.tile_rows, plan.tile_cols,
                               plan, tile_idx, &out) &&
           tapid::ResolveRectDependencies(input.previous_plan,
                                           input.previous_stage, &out);
}

__host__ __device__ bool RowReducePlan(const tapid::TileStrategyInput& input,
                                       tapid::StageTilePlan& out)
{
    out = tapid::PlanRect2D(input.rows, input.cols,
                            (uint32_t)ROW_DIM_PER_BLOCK, input.cols);
    return out.job_count != 0u;
}

__host__ __device__ bool SequencePlan(const tapid::TileStrategyInput& input,
                                      tapid::StageTilePlan& out)
{
    out = tapid::PlanRect2D(input.rows, input.cols, input.rows,
                            (uint32_t)COL_DIM_PER_BLOCK);
    return out.job_count != 0u;
}

}  // namespace

REGISTER_TILE_STRATEGY(standard_2d, StageShape::Uniform,
                       UniformPlan, UniformDecode);
REGISTER_TILE_STRATEGY(row_reduce, StageShape::RowReduce,
                       RowReducePlan, UniformDecode);
REGISTER_TILE_STRATEGY(sequence, StageShape::Sequence,
                       SequencePlan, UniformDecode);

namespace tapid {

// ---- process-wide host registration list + SOP mirror ----

RegistrationList& RegistryList()
{
    static RegistrationList list{};   // zero-init: n = 0, overflow = false
    return list;
}

namespace {
struct HostSopMirror {
    const SOP* sop[MAX_BLOCK_CLASS];
};

struct HostTileStrategyMirror {
    TileStrategy strategy[MAX_TILE_STRATEGY];
    uint8_t available[MAX_TILE_STRATEGY];
    uint8_t duplicate[MAX_TILE_STRATEGY];
};
HostTileStrategyMirror& TileStrategyMirror()
{
    static HostTileStrategyMirror m{};
    return m;
}

struct HostWorkerDescriptorMirror {
    KernelDescriptor descriptor[MAX_WORKER_OP];
    uint8_t available[MAX_WORKER_OP];
    uint8_t duplicate[MAX_WORKER_OP];
};

struct HostSopTilingMirror {
    SopTiling tiling[MAX_BLOCK_CLASS];
    uint8_t available[MAX_BLOCK_CLASS];
    uint8_t duplicate[MAX_BLOCK_CLASS];
};
HostSopTilingMirror& SopTilingMirror()
{
    static HostSopTilingMirror m{};
    return m;
}
HostWorkerDescriptorMirror& WorkerDescriptorMirror()
{
    static HostWorkerDescriptorMirror m{};
    return m;
}
HostSopMirror& SopMirror()
{
    static HostSopMirror m{};
    return m;
}

struct HostSignalMirror {
    HostSignalEntry entry[MAX_HOST_SIGNAL];
    uint8_t available[MAX_HOST_SIGNAL];
};

HostSignalMirror& HostSignals()
{
    static HostSignalMirror h{};
    return h;
}
}  // namespace

HostSignalEntry g_host_signal_handlers[MAX_HOST_SIGNAL];

const SOP* HostSopFor(uint16_t node_kind)
{
    if (node_kind >= (uint16_t)MAX_BLOCK_CLASS) return nullptr;
    return SopMirror().sop[node_kind];
}

const TileStrategy* HostTileStrategyFor(StageShape directive)
{
    const uint16_t id = (uint16_t)directive;
    if (id >= (uint16_t)MAX_TILE_STRATEGY) return nullptr;
    const HostTileStrategyMirror& m = TileStrategyMirror();
    if (m.available[id] == 0u || m.duplicate[id] != 0u) return nullptr;
    return &m.strategy[id];
}

const KernelDescriptor* HostWorkerDescriptorFor(FuncType func)
{
    const uint16_t id = (uint16_t)func;
    if (id >= (uint16_t)MAX_WORKER_OP) return nullptr;
    const HostWorkerDescriptorMirror& m = WorkerDescriptorMirror();
    if (m.available[id] == 0u || m.duplicate[id] != 0u) return nullptr;
    return &m.descriptor[id];
}

const SopTiling* HostSopTilingFor(uint16_t node_kind)
{
    if (node_kind >= (uint16_t)MAX_BLOCK_CLASS) return nullptr;
    const HostSopTilingMirror& m = SopTilingMirror();
    if (m.available[node_kind] == 0u || m.duplicate[node_kind] != 0u)
        return nullptr;
    return &m.tiling[node_kind];
}

bool HostSopTilingDuplicate(uint16_t node_kind)
{
    return node_kind < (uint16_t)MAX_BLOCK_CLASS &&
           SopTilingMirror().duplicate[node_kind] != 0u;
}

Registrar::Registrar(Plane plane, uint16_t id, const void* payload, size_t payload_bytes,
                     bool (*fetch_dev_fn)(void* out, size_t bytes), const char* name)
{
    RegistrationList& l = RegistryList();
    if (l.n >= RegistrationList::CAP) {
        l.overflow = true;   // reported by InitRegistries (no printf ordering at static-init)
        return;
    }
    l.items[l.n++] = Registration{plane, id, payload, payload_bytes, fetch_dev_fn, name};
    // Host mirror fills at static-init so load-time validation (reserve_peak
    // demand) needs no InitRegistries ordering. Duplicates are rejected later.
    if (plane == Plane::Sop && id < (uint16_t)MAX_BLOCK_CLASS &&
        SopMirror().sop[id] == nullptr) {
        SopMirror().sop[id] = (const SOP*)payload;
    }
    if (plane == Plane::TileStrategy && id < (uint16_t)MAX_TILE_STRATEGY &&
        payload_bytes == sizeof(TileStrategy)) {
        HostTileStrategyMirror& m = TileStrategyMirror();
        if (m.available[id] != 0u) {
            m.duplicate[id] = 1u;
        } else {
            m.strategy[id] = *(const TileStrategy*)payload;
            m.available[id] = 1u;
        }
    }
    if (plane == Plane::WorkerOp && id < (uint16_t)MAX_WORKER_OP &&
        payload_bytes == sizeof(KernelDescriptor)) {
        HostWorkerDescriptorMirror& m = WorkerDescriptorMirror();
        if (m.available[id] != 0u) {
            m.duplicate[id] = 1u;
        } else {
            m.descriptor[id] = *(const KernelDescriptor*)payload;
            m.available[id] = 1u;
        }
    }
    if (plane == Plane::SopTiling && id < (uint16_t)MAX_BLOCK_CLASS &&
        payload_bytes == sizeof(SopTiling)) {
        HostSopTilingMirror& m = SopTilingMirror();
        if (m.available[id] != 0u) {
            m.duplicate[id] = 1u;
        } else {
            m.tiling[id] = *(const SopTiling*)payload;
            m.available[id] = 1u;
        }
    }
    if (plane == Plane::HostSignal && id < (uint16_t)MAX_HOST_SIGNAL &&
        payload_bytes == sizeof(HostSignalEntry)) {
        HostSignals().entry[id] = *(const HostSignalEntry*)payload;
        HostSignals().available[id] = 1u;
        g_host_signal_handlers[id] = *(const HostSignalEntry*)payload;
    }
}

// 5a-slice envelope validation for one SOP descriptor. Rejecting here keeps
// "reserved capability" explicit at load instead of a silent runtime surprise.
// Public (declared in tapid/registry.cuh) so the Step-3 gate can unit-test each
// rejection rule without polluting the process registration list.
bool ValidateSopEnvelope(const SOP& s, const char* name, bool verbose)
{
    if (s.n_stages == 0u || s.n_stages > (uint16_t)MAX_PIPELINE_STAGES) {
        if (verbose) printf("[tapid] REGISTER_SOP %s: n_stages %u out of [1,%zu]\n", name, s.n_stages, MAX_PIPELINE_STAGES);
        return false;
    }
    if (s.handler != JobHandlerMode::WORKER) {
        if (verbose) printf("[tapid] REGISTER_SOP %s: JobHandlerMode::HOST is reserved (D3.7; 5a runs WORKER only)\n", name);
        return false;
    }
    // n_pinned: was reserved (rejected) in the 5a slice before the PINNED held-source
    // lease substrate landed (2026-07-07). The substrate primitive
    // (SubstrateClaimPinned/SubstrateReleasePinned in data_substrate.cuh) + the per-pc
    // registry (OpenPinnedSource/ClosePinnedSource in scheduler_daemons.cu) now support
    // it; n_pinned>0 is accepted here and counted in the block-set cap below. Runtime
    // JobIssuer open/reuse is wired; the explicit close is the client's contract.
    // n_pingpong is a declaration, not an input: the interval colouring decides
    // how many interior buffers the chain gets and the issuer binds by colour.
    // It stays in the ABI as a documented redundancy, so it has to be RIGHT --
    // a SOP whose declaration disagrees with its own stage chain is telling the
    // reader something false about the node, and would have been a real bug
    // back when the number was load-bearing.
    if ((uint32_t)s.n_pingpong != SopChainScratchSlabs(s)) {
        if (verbose) {
            printf("[tapid] REGISTER_SOP %s: n_pingpong=%u contradicts its %u-stage "
                   "chain (the interval colouring assigns %u interior buffer(s))\n",
                   name, (uint32_t)s.n_pingpong, (uint32_t)s.n_stages,
                   SopChainScratchSlabs(s));
        }
        return false;
    }
    // #34: an EmitPerSequence combine's consume firings run with an EMPTY ledger (the
    // retained window sink is off-ledger and the arrival is ring capacity), so ping-pong
    // scratch has nowhere to come from — a declared n_pingpong would retry forever at
    // ClaimScratchFromReserved. Reject at registration, never at runtime.
    if (s.has_combine != 0u && s.combine_rule.emit == EmitRule::EmitPerSequence &&
        SopChainScratchSlabs(s) != 0u) {
        if (verbose) printf("[tapid] REGISTER_SOP %s: EmitPerSequence combine must be single-stage per firing (a retained window owns no ledger scratch)\n", name);
        return false;
    }
    const uint32_t fanout_sinks =
        (s.fanout == FanoutRule::BulkByDevice)
            ? ((s.combine_rule.expected_static != 0u)
                   ? (uint32_t)s.combine_rule.expected_static
                   : (uint32_t)MAX_DEVICES)   // #63: capacity-conservative demand check
            : 1u;
    const uint32_t fetch_sources =
        (s.fetch == FetchRule::GatherByKeyWindow && s.combine_rule.expected_static != 0u)
            ? (uint32_t)s.combine_rule.expected_static
            : 1u;
    // Source + sink + the colouring's interior buffers must fit the ledger cap.
    if (fetch_sources + fanout_sinks + SopChainScratchSlabs(s) +
            (uint32_t)s.n_pinned > (uint32_t)M_MAX) {
        if (verbose) printf("[tapid] REGISTER_SOP %s: block-set exceeds M_MAX=%zu\n", name, M_MAX);
        return false;
    }
    return true;
}

bool ValidateSopWeightContract(const SOP& s,
                               const KernelDescriptor* worker_descs,
                               const uint8_t* worker_available,
                               const char* name, bool verbose)
{
    if (worker_descs == nullptr || worker_available == nullptr) return false;
    for (uint32_t stage = 0u; stage < s.n_stages; stage++) {
        const uint32_t id = (uint32_t)s.stage[stage].func;
        if (id >= (uint32_t)MAX_WORKER_OP || worker_available[id] == 0u) continue;
        const KernelDescriptor& desc = worker_descs[id];
        if (desc.n_weights > MAX_JOB_WEIGHTS) {
            if (verbose) printf("[tapid] REGISTER_SOP %s: stage %u requests %u weights > cap %zu\n",
                                name, stage, desc.n_weights, MAX_JOB_WEIGHTS);
            return false;
        }
        // expert_matrix_base only has meaning for a routed expert's uniformly-
        // strided packed matrices ([gate | up | down | ...]): JobIssuer offsets
        // wi by it only on the WeightSource::RoutedExpert stamping path. A
        // nonzero base on any other weight source would silently address
        // nothing (DenseWeight resolves per-role through ResolveWeight, and
        // WeightSource::None binds no weights at all), so reject it here
        // rather than let it mis-stamp at runtime.
        if (desc.expert_matrix_base != 0u && s.weight_src != WeightSource::RoutedExpert) {
            if (verbose) printf("[tapid] REGISTER_SOP %s: stage %u expert_matrix_base %u requires WeightSource::RoutedExpert\n",
                                name, stage, (uint32_t)desc.expert_matrix_base);
            return false;
        }
        // No bound check on (expert_matrix_base + n_weights) against "packed
        // matrices per expert": the codebase has no constant for that count
        // (the [gate | up | down] = 3 layout is implicit in the expert weight
        // producer, not named anywhere JobIssuer or the registry can see).
        // Skipped rather than invented here.
        if (desc.n_weights != 0u && s.weight_src == WeightSource::None) {
            if (verbose) printf("[tapid] REGISTER_SOP %s: stage %u WorkerOP requires weights but WeightSource::None\n",
                                name, stage);
            return false;
        }
        if (desc.n_weights != 0u && s.weight_src == WeightSource::DenseWeight) {
            for (uint32_t wi = 0u; wi < desc.n_weights; wi++) {
                const uint32_t role =
                    (s.stage[stage].params.weights.weight_roles >> (8u * wi)) & 0xffu;
                if (role == 0xffu || role >= (uint32_t)MAX_DENSE_WEIGHT_ROLES) {
                    if (verbose) printf("[tapid] REGISTER_SOP %s: stage %u weight %u role %u is outside cap %zu\n",
                                        name, stage, wi, role, MAX_DENSE_WEIGHT_ROLES);
                    return false;
                }
            }
        }
    }
    return true;
}

static bool ValidateSopDescriptor(const Registration& r)
{
    if (r.payload_bytes != sizeof(SOP)) {
        printf("[tapid] REGISTER_SOP %s: payload size %zu != sizeof(SOP)\n", r.name, r.payload_bytes);
        return false;
    }
    return ValidateSopEnvelope(*(const SOP*)r.payload, r.name, /*verbose=*/true);
}

bool InitRegistries()
{
    RegistrationList& l = RegistryList();
    if (l.overflow) {
        printf("[tapid] InitRegistries: registration list overflow (cap %u)\n", RegistrationList::CAP);
        return false;
    }

    // Host-side staging so each plane uploads in one memcpy per entry.
    static bool seen_sop[MAX_BLOCK_CLASS];
    static bool seen_wop[MAX_WORKER_OP];
    static KernelDescriptor host_wop[MAX_WORKER_OP];
    static uint8_t host_wop_available[MAX_WORKER_OP];
    static bool seen_tile[MAX_TILE_STRATEGY];
    static bool seen_sop_tiling[MAX_BLOCK_CLASS];
    static SopTiling device_sop_tiling[MAX_BLOCK_CLASS];
    static bool seen_ctrigger[MAX_CONDITION_TYPE];
    static bool seen_req[MAX_COORD_TYPE];
    static bool seen_grant[MAX_COORD_TYPE];
    static bool seen_proto[MAX_COORD_TYPE];
    // Captured for the cross-plane lifecycle-hook validation after all planes upload: a Persistent
    // CoordProtocol requires a GrantOP with a non-null retract_drain (see CoordLifecycleHookOk).
    static const void*   grant_retract[MAX_COORD_TYPE];
    static CoordLifecycle proto_lifecycle[MAX_COORD_TYPE];
    memset(seen_sop, 0, sizeof(seen_sop));
    memset(seen_wop, 0, sizeof(seen_wop));
    memset(host_wop, 0, sizeof(host_wop));
    memset(host_wop_available, 0, sizeof(host_wop_available));
    memset(seen_tile, 0, sizeof(seen_tile));
    memset(seen_sop_tiling, 0, sizeof(seen_sop_tiling));
    memset(device_sop_tiling, 0, sizeof(device_sop_tiling));
    memset(seen_ctrigger, 0, sizeof(seen_ctrigger));
    memset(seen_req, 0, sizeof(seen_req));
    memset(seen_grant, 0, sizeof(seen_grant));
    memset(seen_proto, 0, sizeof(seen_proto));
    memset(grant_retract, 0, sizeof(grant_retract));
    memset(proto_lifecycle, 0, sizeof(proto_lifecycle));

    for (uint32_t i = 0; i < l.n; i++) {
        const Registration& r = l.items[i];
        if (r.plane == Plane::Sop) {
            if (r.id >= (uint16_t)MAX_BLOCK_CLASS) {
                printf("[tapid] REGISTER_SOP %s: id %u >= MAX_BLOCK_CLASS %zu\n", r.name, r.id, MAX_BLOCK_CLASS);
                return false;
            }
            if (seen_sop[r.id]) {
                printf("[tapid] REGISTER_SOP %s: duplicate node_kind id %u\n", r.name, r.id);
                return false;
            }
            if (!ValidateSopDescriptor(r)) return false;
            seen_sop[r.id] = true;

            cudaError_t e = cudaMemcpyToSymbol(g_sop_table, r.payload, sizeof(SOP),
                                               (size_t)r.id * sizeof(SOP));
            uint8_t one = 1u;
            cudaError_t e2 = cudaMemcpyToSymbol(g_sop_available, &one, sizeof(uint8_t),
                                                (size_t)r.id * sizeof(uint8_t));
            if (e != cudaSuccess || e2 != cudaSuccess) {
                printf("[tapid] REGISTER_SOP %s: device upload failed (%s)\n",
                       r.name, cudaGetErrorString(e != cudaSuccess ? e : e2));
                return false;
            }
        } else if (r.plane == Plane::WorkerOp) {
            if (r.id >= (uint16_t)MAX_WORKER_OP) {
                printf("[tapid] REGISTER_WORKER_OP %s: id %u >= MAX_WORKER_OP %zu\n", r.name, r.id, MAX_WORKER_OP);
                return false;
            }
            if (seen_wop[r.id]) {
                printf("[tapid] REGISTER_WORKER_OP %s: duplicate op id %u\n", r.name, r.id);
                return false;
            }
            if (r.payload_bytes != sizeof(KernelDescriptor)) {
                printf("[tapid] REGISTER_WORKER_OP %s: payload size mismatch\n", r.name);
                return false;
            }
            const KernelDescriptor& descriptor =
                *(const KernelDescriptor*)r.payload;
            if (!WorkerDescriptorFitsModel(descriptor)) {
                printf("[tapid] REGISTER_WORKER_OP %s: descriptor exceeds model capacity\n",
                       r.name);
                return false;
            }
            seen_wop[r.id] = true;
            host_wop[r.id] = descriptor;
            host_wop_available[r.id] = 1u;

            cudaError_t e = cudaMemcpyToSymbol(g_worker_desc_table, r.payload,
                                               sizeof(KernelDescriptor),
                                               (size_t)r.id * sizeof(KernelDescriptor));
            uint8_t one = 1u;
            cudaError_t e2 = cudaMemcpyToSymbol(g_worker_desc_available, &one, sizeof(uint8_t),
                                                (size_t)r.id * sizeof(uint8_t));
            if (e != cudaSuccess || e2 != cudaSuccess) {
                printf("[tapid] REGISTER_WORKER_OP %s: descriptor upload failed\n", r.name);
                return false;
            }

            if (r.fetch_dev_fn != nullptr) {
                void* dev_fn = nullptr;
                if (!r.fetch_dev_fn(&dev_fn, sizeof(void*))) {
                    printf("[tapid] REGISTER_WORKER_OP %s: device body symbol resolve failed\n", r.name);
                    return false;
                }
                // dev_fn == nullptr is a descriptor-only registration (e.g. a host-side
                // test fixture that only needs the descriptor) — skip the fn table. Such an
                // op has no body, so WorkerDispatch fails any job that reaches it.
                if (dev_fn != nullptr) {
                    cudaError_t e3 = cudaMemcpyToSymbol(g_worker_fn_table, &dev_fn, sizeof(void*),
                                                        (size_t)r.id * sizeof(void*));
                    if (e3 != cudaSuccess) {
                        printf("[tapid] REGISTER_WORKER_OP %s: body table upload failed\n", r.name);
                        return false;
                    }
                }
            }
        } else if (r.plane == Plane::SopTiling) {
            if (r.id >= (uint16_t)MAX_BLOCK_CLASS ||
                seen_sop_tiling[r.id] ||
                r.payload_bytes != sizeof(SopTiling) ||
                r.fetch_dev_fn == nullptr) {
                printf("[tapid] REGISTER_SOP_TILING %s: invalid id/duplicate/payload\n",
                       r.name);
                return false;
            }
            const SopTiling& host_entry = *(const SopTiling*)r.payload;
            SopTiling device_entry{};
            if (!r.fetch_dev_fn(&device_entry, sizeof(device_entry)) ||
                host_entry.n_stages == 0u ||
                host_entry.n_stages > MAX_PIPELINE_STAGES ||
                device_entry.n_stages != host_entry.n_stages) {
                printf("[tapid] REGISTER_SOP_TILING %s: hooks unavailable\n",
                       r.name);
                return false;
            }
            for (uint32_t stage = 0u; stage < host_entry.n_stages; ++stage) {
                if (host_entry.stage[stage] == nullptr ||
                    device_entry.stage[stage] == nullptr) {
                    printf("[tapid] REGISTER_SOP_TILING %s: null stage %u\n",
                           r.name, stage);
                    return false;
                }
            }
            seen_sop_tiling[r.id] = true;
            device_sop_tiling[r.id] = device_entry;
        } else if (r.plane == Plane::TileStrategy) {
            if (r.id >= (uint16_t)MAX_TILE_STRATEGY || seen_tile[r.id] ||
                r.payload_bytes != sizeof(TileStrategy) ||
                r.fetch_dev_fn == nullptr) {
                printf("[tapid] REGISTER_TILE_STRATEGY %s: invalid id/duplicate/payload\n",
                       r.name);
                return false;
            }
            TileStrategy entry{};
            if (!r.fetch_dev_fn(&entry, sizeof(entry)) ||
                entry.plan == nullptr || entry.decode == nullptr) {
                printf("[tapid] REGISTER_TILE_STRATEGY %s: device hooks unavailable\n",
                       r.name);
                return false;
            }
            uint8_t one = 1u;
            cudaError_t e = cudaMemcpyToSymbol(
                g_tile_strategy_table, &entry, sizeof(entry),
                (size_t)r.id * sizeof(entry));
            cudaError_t e2 = cudaMemcpyToSymbol(
                g_tile_strategy_available, &one, sizeof(one),
                (size_t)r.id * sizeof(one));
            if (e != cudaSuccess || e2 != cudaSuccess) {
                printf("[tapid] REGISTER_TILE_STRATEGY %s: device upload failed\n",
                       r.name);
                return false;
            }
            seen_tile[r.id] = true;
        } else if (r.plane == Plane::CoordTrigger) {
            if (r.id >= (uint16_t)MAX_CONDITION_TYPE || seen_ctrigger[r.id] ||
                r.payload_bytes != sizeof(CoordTrigger)) {
                printf("[tapid] REGISTER_COORD_TRIGGER %s: invalid id/duplicate/payload\n", r.name);
                return false;
            }
            CoordTrigger entry = *(const CoordTrigger*)r.payload;
            if (r.fetch_dev_fn != nullptr) {
                // Whole-struct fetch: device fn pointers come from the __device__ descriptor.
                if (!r.fetch_dev_fn(&entry, sizeof(entry))) return false;
            }
            uint8_t one = 1u;
            cudaError_t e = cudaMemcpyToSymbol(g_coord_triggers, &entry, sizeof(entry),
                                               (size_t)r.id * sizeof(entry));
            cudaError_t e2 = cudaMemcpyToSymbol(g_coord_trigger_available, &one, sizeof(one),
                                                (size_t)r.id * sizeof(one));
            if (e != cudaSuccess || e2 != cudaSuccess) return false;
            seen_ctrigger[r.id] = true;
        } else if (r.plane == Plane::RequestOp) {
            if (r.id >= (uint16_t)MAX_COORD_TYPE || seen_req[r.id] ||
                r.payload_bytes != sizeof(RequestOP)) {
                printf("[tapid] REGISTER_REQUEST_OP %s: invalid id/duplicate/payload\n", r.name);
                return false;
            }
            RequestOP entry = *(const RequestOP*)r.payload;
            if (r.fetch_dev_fn != nullptr) {
                if (!r.fetch_dev_fn(&entry, sizeof(entry))) return false;
            }
            uint8_t one = 1u;
            cudaError_t e = cudaMemcpyToSymbol(g_request_ops, &entry, sizeof(entry),
                                               (size_t)r.id * sizeof(entry));
            cudaError_t e2 = cudaMemcpyToSymbol(g_request_op_available, &one, sizeof(one),
                                                (size_t)r.id * sizeof(one));
            if (e != cudaSuccess || e2 != cudaSuccess) return false;
            seen_req[r.id] = true;
        } else if (r.plane == Plane::GrantOp) {
            if (r.id >= (uint16_t)MAX_COORD_TYPE || seen_grant[r.id] ||
                r.payload_bytes != sizeof(GrantOP)) {
                printf("[tapid] REGISTER_GRANT_OP %s: invalid id/duplicate/payload\n", r.name);
                return false;
            }
            GrantOP entry = *(const GrantOP*)r.payload;
            if (r.fetch_dev_fn != nullptr) {
                if (!r.fetch_dev_fn(&entry, sizeof(entry))) return false;
            }
            uint8_t one = 1u;
            cudaError_t e = cudaMemcpyToSymbol(g_grant_ops, &entry, sizeof(entry),
                                               (size_t)r.id * sizeof(entry));
            cudaError_t e2 = cudaMemcpyToSymbol(g_grant_op_available, &one, sizeof(one),
                                                (size_t)r.id * sizeof(one));
            if (e != cudaSuccess || e2 != cudaSuccess) return false;
            seen_grant[r.id] = true;
            grant_retract[r.id] = (const void*)entry.retract_drain;
        } else if (r.plane == Plane::CoordProtocol) {
            if (r.id >= (uint16_t)MAX_COORD_TYPE || seen_proto[r.id] ||
                r.payload_bytes != sizeof(CoordProtocol)) {
                printf("[tapid] REGISTER_COORD_PROTOCOL %s: invalid id/duplicate/payload\n", r.name);
                return false;
            }
            uint8_t one = 1u;
            cudaError_t e = cudaMemcpyToSymbol(g_coord_proto, r.payload, sizeof(CoordProtocol),
                                               (size_t)r.id * sizeof(CoordProtocol));
            cudaError_t e2 = cudaMemcpyToSymbol(g_coord_proto_available, &one, sizeof(one),
                                                (size_t)r.id * sizeof(one));
            if (e != cudaSuccess || e2 != cudaSuccess) return false;
            seen_proto[r.id] = true;
            proto_lifecycle[r.id] = ((const CoordProtocol*)r.payload)->lifecycle;
        } else if (r.plane == Plane::HostSignal) {
            if (r.id >= (uint16_t)MAX_HOST_SIGNAL || r.payload_bytes != sizeof(HostSignalEntry)) {
                printf("[tapid] REGISTER_HOST_SIGNAL %s: invalid id/payload\n", r.name);
                return false;
            }
            uint8_t one = 1u;
            cudaError_t e = cudaMemcpyToSymbol(g_host_signal_available, &one, sizeof(one),
                                               (size_t)r.id * sizeof(one));
            if (e != cudaSuccess) {
                printf("[tapid] REGISTER_HOST_SIGNAL %s: device availability upload failed\n", r.name);
                return false;
            }
        }
    }

    // Bind the SDK default only after every static registration is known.
    // That avoids cross-TU static-init ordering and gives every registered SOP
    // exactly one device-callable policy descriptor.
    StageTilingFn default_device_fn = nullptr;
    if (cudaMemcpyFromSymbol(&default_device_fn, g_default_stage_tiling_fn,
                             sizeof(default_device_fn)) != cudaSuccess ||
        default_device_fn == nullptr) {
        printf("[tapid] default SOP tiling hook unavailable\n");
        return false;
    }
    for (uint32_t id = 0u; id < (uint32_t)MAX_BLOCK_CLASS; ++id) {
        if (!seen_sop[id]) {
            if (seen_sop_tiling[id]) {
                printf("[tapid] REGISTER_SOP_TILING id %u: no SOP registered for this node_kind\n",
                       id);
                return false;
            }
            continue;
        }
        const SOP* sop = HostSopFor((uint16_t)id);
        if (sop == nullptr) return false;
        SopTiling device_entry{};
        if (seen_sop_tiling[id]) {
            const SopTiling* host_entry = HostSopTilingFor((uint16_t)id);
            if (host_entry == nullptr ||
                host_entry->n_stages != sop->n_stages) {
                printf("[tapid] REGISTER_SOP_TILING id %u: strategy count does not match SOP\n",
                       id);
                return false;
            }
            device_entry = device_sop_tiling[id];
        } else {
            SopTiling host_default = DefaultSopTiling(sop->n_stages);
            HostSopTilingMirror& mirror = SopTilingMirror();
            mirror.tiling[id] = host_default;
            mirror.available[id] = 1u;
            device_entry.n_stages = sop->n_stages;
            for (uint32_t stage = 0u; stage < sop->n_stages; ++stage)
                device_entry.stage[stage] = default_device_fn;
        }
        uint8_t one = 1u;
        cudaError_t e = cudaMemcpyToSymbol(
            g_sop_tiling_table, &device_entry, sizeof(device_entry),
            (size_t)id * sizeof(device_entry));
        cudaError_t e2 = cudaMemcpyToSymbol(
            g_sop_tiling_available, &one, sizeof(one),
            (size_t)id * sizeof(one));
        if (e != cudaSuccess || e2 != cudaSuccess) {
            printf("[tapid] SOP tiling id %u: device upload failed\n", id);
            return false;
        }
    }

    // Cross-plane SOP/WorkerOP validation runs after registration order is
    // irrelevant. Runtime keeps a defensive refusal, but malformed registered
    // vocabulary is rejected here before daemons launch.
    for (uint32_t i = 0u; i < l.n; i++) {
        const Registration& r = l.items[i];
        if (r.plane == Plane::Sop &&
            !ValidateSopWeightContract(*(const SOP*)r.payload, host_wop,
                                       host_wop_available,
                                       r.name, true)) {
            return false;
        }
    }

    // Registration-time lifecycle-hook validation (D5.7/D5.11): a Persistent coordination type can be
    // revoked and must drain before reclaim, so it must register a GrantOP with a retract_drain hook.
    // Cross-plane, so it runs after all planes have uploaded. OneShot types may omit the hook.
    for (uint32_t id = 0; id < (uint32_t)MAX_COORD_TYPE; id++) {
        if (!seen_proto[id]) continue;
        if (!CoordLifecycleHookOk(proto_lifecycle[id], seen_grant[id], grant_retract[id])) {
            printf("[tapid] InitRegistries: coord type %u is Persistent but registers no "
                   "GrantOP.retract_drain hook (required to drain before reclaim)\n", id);
            return false;
        }
    }

    // The RequestOP / GrantOP / CoordProtocol planes are now SDK-registered through the
    // REGISTER_COORD_* macros (see src/core/device_side/daemon/coordinate_daemons.cu) and uploaded by the list loop above.
    // Here we only seed the requester-condition triggers, whose ExpertHotspot leaf is the special
    // all-thread condition kept in ConditionDispatch (condition fn stays null; raises + availability
    // are what the daemon reads).
    {
        uint8_t one = 1u;
        CoordTrigger trigger{};
        trigger.raises = CoordType::ExpertShare;
        cudaError_t e1 = cudaMemcpyToSymbol(g_coord_triggers, &trigger, sizeof(trigger),
                                            (size_t)ConditionType::ExpertHotspot * sizeof(trigger));
        cudaError_t e2 = cudaMemcpyToSymbol(g_coord_trigger_available, &one, sizeof(one),
                                            (size_t)ConditionType::ExpertHotspot * sizeof(one));
        if (e1 != cudaSuccess || e2 != cudaSuccess) return false;
    }
#ifdef TAPID_TEST_COORD
    {
        uint8_t one = 1u;
        cudaError_t e = cudaMemcpyToSymbol(g_coord_trigger_available, &one, sizeof(one),
                                           (size_t)ConditionType::TestInject * sizeof(one));
        cudaError_t e2 = cudaMemcpyToSymbol(g_coord_trigger_available, &one, sizeof(one),
                                            (size_t)ConditionType::LayerInject * sizeof(one));
        if (e != cudaSuccess || e2 != cudaSuccess) return false;
    }
#endif
    return true;
}

}  // namespace tapid

// ---- load-time demand (declared in sop_registry.cuh; host/device split) ----

__host__ __device__ bool SopRegistered(BlockClass kind)
{
    const uint16_t id = (uint16_t)kind;
    if (id >= (uint16_t)MAX_BLOCK_CLASS) return false;
#ifdef __CUDA_ARCH__
    return g_sop_available[id] != 0u;
#else
    return tapid::HostSopFor(id) != nullptr;
#endif
}

__host__ __device__ uint32_t SopWorkDemand(BlockClass kind, uint8_t step_flags)
{
    const SOP* s = nullptr;
#ifdef __CUDA_ARCH__
    const uint16_t id = (uint16_t)kind;
    if (id < (uint16_t)MAX_BLOCK_CLASS && g_sop_available[id] != 0u) {
        s = &g_sop_table[id];
    }
#else
    s = tapid::HostSopFor((uint16_t)kind);
#endif
    const bool terminal_meta = (step_flags & STEP_FLAG_TERMINAL_META) != 0u;
    if (s == nullptr) {
        // Step-2 stub fallback: 1 source + 1 sink (terminal-meta sink lives in the
        // terminal pool → 1). Keeps load permissive when a kind has no SOP in this
        // binary; runtime SopFor stays the availability authority.
        return terminal_meta ? 1u : 2u;
    }
    const uint32_t fanout_sinks =
        (s->fanout == FanoutRule::BulkByDevice)
            ? ((s->combine_rule.expected_static != 0u)
                   ? (uint32_t)s->combine_rule.expected_static
                   : (uint32_t)MAX_DEVICES)   // #63: capacity-conservative demand check
            : 1u;
    const uint32_t fetch_sources =
        (s->fetch == FetchRule::GatherByKeyWindow && s->combine_rule.expected_static != 0u)
            ? (uint32_t)s->combine_rule.expected_static
            : 1u;
    // Block-set: source set + sink set (unless terminal-meta) + the interior
    // buffers the colouring will assign + n_pinned held. The scratch term is
    // DERIVED from the stage chain, not read from n_pingpong -- the colouring
    // is what actually binds those buffers at issue time, so it is what the
    // admission budget has to be sized against. Registration checks that a
    // SOP's n_pingpong agrees with this.
    uint32_t d = fetch_sources + (terminal_meta ? 0u : fanout_sinks) +
                 SopChainScratchSlabs(*s) + (uint32_t)s->n_pinned;
    return (d == 0u) ? 1u : d;
}
