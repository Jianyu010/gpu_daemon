#ifndef TAPID_KV_CACHE_TYPES_CUH
#define TAPID_KV_CACHE_TYPES_CUH

// Core kv_cache_mgr (issue #190 decode design §3.1): the state-semantic home for
// per-sequence model state that does not belong in the DenseWeight weight
// channel. One descriptor per (slot, layer) is published to the device through
// the same control-plane shape as the DenseWeight table: a stable DeviceConfig
// pointer to an HBM table whose contents the host (re)publishes by DMA.
//
// Two access modes share one table:
//   FaKv     — append-only KV, [cap, stride_elems] per region, dtype BF16 for
//              the Qwen FA layers; reads are pos-masked and never depend on len
//              (len is host-maintained bookkeeping for audit/evolution).
//   GdnState — one fixed-size overwrite block per region (SSM state + conv
//              window, F32); zeroed at AllocSequence because GDN has no pos
//              mask to hide stale elements.
//
// The generation word (gen) invalidates stale descriptors across
// alloc→release→realloc reuse of a slot.

#include <cstdint>
#include <cuda/atomic>

#include "core/shared/buffer_types.cuh"   // DType, MAX_LAYERS, N_TERMINAL

namespace tapid {

// Max concurrent sequences == terminal-input pool depth: a decode slot feeds at
// most one terminal block per step, so more slots than N_TERMINAL could never
// usefully run concurrently (design §1.3 item 6).
inline constexpr uint32_t MAX_DECODE_SLOTS = (uint32_t)N_TERMINAL;

// ---------------------------------------------------------------------------
// Paged FA KV (issue #190 §3.1 evolution): the FA pool is a page pool, one
// page = KV_PAGE_SIZE tokens x ALL FA layers (wide page). One page-id list is
// shared per slot (a sequence is one sequence across layers); GDN regions stay
// contiguous overwrite blocks. The page table is the TAPID-owned device
// contract: the host fills fa_pages[slot] — from the built-in allocator
// (standalone mode) or from vLLM's block table (filler mode) — through the
// same publish-per-row DMA path as the region descriptors.
// ---------------------------------------------------------------------------
inline constexpr uint32_t KV_PAGE_SIZE  = 16u;   // matches vLLM block_size
inline constexpr uint32_t MAX_FA_PAGES  = 512u;  // per slot: 8192 tokens @16

// Storage width of a region's dtype (BF16 = vLLM KV semantics, F32 = GDN).
__host__ __device__ inline constexpr uint32_t elem_size_bytes(DType dt) {
    return (dt == DType::BF16) ? 2u : 4u;
}

// Layer-kind codes passed host→host through the pyshim (core stays
// model-agnostic; the model adapter computes the per-layer kind).
inline constexpr uint32_t KV_LAYER_KIND_FA  = 0u;
inline constexpr uint32_t KV_LAYER_KIND_GDN = 1u;

enum class KvRegionKind : uint32_t { FaKv = 0, GdnState = 1 };

struct KvRegionDesc {
    void*    base;          // FA: FA page-pool base (shared by all FA rows);
                            // GDN: region base (HBM)
    uint32_t len;           // FA: committed tokens (bookkeeping); GDN: 1
    uint32_t cap;           // FA: max_len (tokens; device reads only pages
                            //     < ceil(pos/16) published in fa_pages);
                            // GDN: 1
    uint32_t in_use;        // AllocSequence sets, ReleaseSequence clears
    uint32_t fa_row;        // FA: this layer's ordinal among FA layers (the
                            //     per-layer offset inside a wide page);
                            //     GDN: 0
    uint64_t stride_elems;  // FA: elems per token; GDN: whole-block elems
    DType    dtype;         // FA: BF16 (vLLM KV semantics); GDN: F32
    uint32_t kind;          // KvRegionKind
    uint32_t gen;           // bumped on Alloc and on Release (stale-desc guard)
};

// Device-visible descriptor table. The pointer lives in DeviceConfig (uploaded
// at launch, stable for the daemon lifetime); the CONTENTS are republished by
// the host on Configure/Alloc/Release — readers always go through the pointer,
// never a constant-memory snapshot.
struct KvCacheState {
    uint32_t max_slots;
    uint32_t max_layers;
    uint32_t max_len;
    uint32_t configured;
    uint32_t page_size;     // tokens per page (KV_PAGE_SIZE at Configure)
    uint32_t n_fa_layers;   // FA-layer count (wide-page layer span)
    uint32_t pad0;
    uint32_t pad1;
    KvRegionDesc regions[MAX_DECODE_SLOTS][MAX_LAYERS];
    // Per-slot page-id lists, shared by all FA layers of the slot. Entries
    // beyond a slot's committed page count are 0 — a position maps through
    // fa_pages[slot][pos / page_size] only for pos < cap, and the host
    // publishes the page row BEFORE the region row that extends cap over it.
    uint32_t fa_pages[MAX_DECODE_SLOTS][MAX_FA_PAGES];
};

// ---------------------------------------------------------------------------
// Device API (workerop bodies). Every accessor tolerates an unconfigured/null
// table by returning null so old registrations keep their exact pre-mgr
// behavior (design §3.3 guard rule).
// ---------------------------------------------------------------------------

// (device API lives in kv_cache_mgr.cuh, which includes device_config.cuh)


// ---------------------------------------------------------------------------
// Decode-loop daemon control plane (design §3.2). One HBM struct per device;
// the SBW terminal-publish seam and the daemon CTA coordinate through it.
// The host arms/cancels slots by DMA over the whole struct.
// ---------------------------------------------------------------------------

struct DecodeSlotState {
    cuda::atomic<uint32_t, cuda::thread_scope_device> active;     // host arms/cancels
    cuda::atomic<uint32_t, cuda::thread_scope_device> remaining;  // feed budget (host sets, daemon decrements)
    cuda::atomic<uint32_t, cuda::thread_scope_device> done;       // terminal reached (EOS / budget / cancel)
    cuda::atomic<uint32_t, cuda::thread_scope_device> done_gen;   // SBW mailbox seq — monotonic, never reset
    uint32_t pos;            // committed tokens = next feed position (daemon-owned)
    uint32_t done_token;     // last head output col1 ([T,2] contract, SBW writes)
    uint32_t fed_steps;      // daemon bookkeeping: steps fed this generation
    uint32_t pad0;
};

struct DecodeLoopCtl {
    uint32_t enabled;        // 0 = daemon exits immediately (bench/N=0 unchanged)
    uint32_t eos_id;         // early-stop token id
    uint32_t embed_layer;    // DenseWeight layer_idx carrying the EmbedTable binding
    uint32_t embed_role;     // DenseWeight role of the embed table (model vocabulary)
    uint32_t hidden;         // embed row width = model hidden size
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    DecodeSlotState slot[MAX_DECODE_SLOTS];
};

}  // namespace tapid

// ---------------------------------------------------------------------------
// Host side (src/core/host_side/kv_cache_mgr.cu): per-device manager owned by
// DeviceAgent; HostScheduler fans the pyshim calls out to every active device.
// ---------------------------------------------------------------------------
class DeviceAgent;

namespace tapid {

// Build the [slot][layer] descriptor table into `staging` (host-side), given
// the model-agnostic layout scalars. Pool placement is a bump layout:
// FA regions first, then GDN regions, both slot-major then layer-major.
// `pool_base` may be null for a sizing-only pass (bases stay null and
// `configured` is left 0); with a base, descriptors are placed and
// `configured` is set. Returns the total pool byte count; false on a bad
// layout.
bool BuildKvCacheState(KvCacheState* staging, uint32_t max_slots,
                       uint32_t max_len, const uint32_t* layer_kinds,
                       uint32_t n_layers, uint32_t fa_stride_elems,
                       uint64_t gdn_region_elems, DType fa_dtype,
                       DType gdn_dtype, void* pool_base,
                       uint64_t& pool_bytes_out);

}  // namespace tapid

#endif  // TAPID_KV_CACHE_TYPES_CUH
