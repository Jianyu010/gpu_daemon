// registries.cu — Phase 5a Step 3: registry storage + host upload.
//
// Device tables for SopFor / WorkerDescFor / the Tier-2 body fallback, the
// process-wide host registration list behind REGISTER_SOP / REGISTER_WORKER_OP,
// the host SOP mirror for load-time budget derivation, and tapid::InitRegistries()
// (the Step-6 §2.1 shared registrar upload, pulled forward by Step 3).

#include <cstdio>
#include <cstring>

#include <cuda_runtime.h>

#include "config.cuh"
#include "buffer_types.cuh"
#include "sop_registry.cuh"
#include "tapid/registry.cuh"
#include "tapid/worker_op.cuh"

// ---- device registry tables (declared extern in sop_registry.cuh) ----

__device__ SOP     g_sop_table[MAX_BLOCK_CLASS];
__device__ uint8_t g_sop_available[MAX_BLOCK_CLASS];

__device__ tapid::KernelDescriptor g_worker_desc_table[MAX_WORKER_OP];
__device__ uint8_t                 g_worker_desc_available[MAX_WORKER_OP];
__device__ tapid::WorkerBodyFn     g_worker_fn_table[MAX_WORKER_OP];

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
HostSopMirror& SopMirror()
{
    static HostSopMirror m{};
    return m;
}
}  // namespace

const SOP* HostSopFor(uint16_t node_kind)
{
    if (node_kind >= (uint16_t)MAX_BLOCK_CLASS) return nullptr;
    return SopMirror().sop[node_kind];
}

Registrar::Registrar(Plane plane, uint16_t id, const void* payload, size_t payload_bytes,
                     bool (*fetch_dev_fn)(void**), const char* name)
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
    if (s.n_pinned != 0u) {
        if (verbose) printf("[tapid] REGISTER_SOP %s: n_pinned>0 is reserved in the 5a slice (held-source lifetime lands with the residual client)\n", name);
        return false;
    }
    if (s.n_stages > 1u && s.n_pingpong == 0u) {
        if (verbose) printf("[tapid] REGISTER_SOP %s: multi-stage SOP needs n_pingpong >= 1 scratch\n", name);
        return false;
    }
    // #34: an EmitPerSequence combine's consume firings run with an EMPTY ledger (the
    // retained window sink is off-ledger and the arrival is ring capacity), so ping-pong
    // scratch has nowhere to come from — a declared n_pingpong would retry forever at
    // ClaimScratchFromReserved. Reject at registration, never at runtime.
    if (s.has_combine != 0u && s.combine_rule.emit == EmitRule::EmitPerSequence &&
        s.n_pingpong != 0u) {
        if (verbose) printf("[tapid] REGISTER_SOP %s: EmitPerSequence combine must declare n_pingpong == 0 (consume firings own no ledger scratch)\n", name);
        return false;
    }
    const uint32_t fanout_sinks =
        (s.fanout == FanoutRule::BulkByDevice)
            ? ((s.combine_rule.expected_static != 0u)
                   ? (uint32_t)s.combine_rule.expected_static
                   : (uint32_t)N_DEVICES)
            : 1u;
    const uint32_t fetch_sources =
        (s.fetch == FetchRule::GatherByKeyWindow && s.combine_rule.expected_static != 0u)
            ? (uint32_t)s.combine_rule.expected_static
            : 1u;
    // Declared source + sink + scratch must fit the linear ledger cap.
    if (fetch_sources + fanout_sinks + (uint32_t)s.n_pingpong +
            (uint32_t)s.n_pinned > (uint32_t)M_MAX) {
        if (verbose) printf("[tapid] REGISTER_SOP %s: block-set exceeds M_MAX=%zu\n", name, M_MAX);
        return false;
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
    memset(seen_sop, 0, sizeof(seen_sop));
    memset(seen_wop, 0, sizeof(seen_wop));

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
            seen_wop[r.id] = true;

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
                if (!r.fetch_dev_fn(&dev_fn)) {
                    printf("[tapid] REGISTER_WORKER_OP %s: device body symbol resolve failed\n", r.name);
                    return false;
                }
                // dev_fn == nullptr is a descriptor-only registration (Tier-1 op whose
                // body stays in the WorkerDispatch switch, D4.1) — skip the fn table.
                if (dev_fn != nullptr) {
                    cudaError_t e3 = cudaMemcpyToSymbol(g_worker_fn_table, &dev_fn, sizeof(void*),
                                                        (size_t)r.id * sizeof(void*));
                    if (e3 != cudaSuccess) {
                        printf("[tapid] REGISTER_WORKER_OP %s: body table upload failed\n", r.name);
                        return false;
                    }
                }
            }
        }
    }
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
                   : (uint32_t)N_DEVICES)
            : 1u;
    const uint32_t fetch_sources =
        (s->fetch == FetchRule::GatherByKeyWindow && s->combine_rule.expected_static != 0u)
            ? (uint32_t)s->combine_rule.expected_static
            : 1u;
    // Declared block-set: source set + sink set (unless terminal-meta) +
    // n_pingpong scratch + n_pinned held.
    uint32_t d = fetch_sources + (terminal_meta ? 0u : fanout_sinks) +
                 (uint32_t)s->n_pingpong + (uint32_t)s->n_pinned;
    return (d == 0u) ? 1u : d;
}
