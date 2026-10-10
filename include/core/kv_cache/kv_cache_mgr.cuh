#ifndef TAPID_KV_CACHE_MGR_CUH
#define TAPID_KV_CACHE_MGR_CUH

// Device API over the kv_cache_mgr descriptor table (see kv_cache_types.cuh for
// the data model and design rationale). Split from the types header because the
// accessors read DeviceConfig, whose struct embeds the types — including this
// header from device_config.cuh would cycle.

#include <cuda_bf16.h>

#include "core/shared/device_config.cuh"
#include "core/kv_cache/kv_cache_types.cuh"

#ifdef __CUDACC__

namespace tapid {

__device__ inline const KvRegionDesc* KvLookup(uint32_t slot, uint32_t layer)
{
    const KvCacheState* st = d_config.kv_cache;
    if (st == nullptr || st->configured == 0u) return nullptr;
    if (slot >= st->max_slots || layer >= st->max_layers) return nullptr;
    const KvRegionDesc& d = st->regions[slot][layer];
    if (d.base == nullptr || d.in_use == 0u) return nullptr;
    return &d;
}

// Identity words are HOST-DMA-updated (KvAlloc/KvReleaseSequence memcpy the
// slot_id/regions rows while the persistent kernel keeps running). A polling
// CTA that keeps such a line resident in its L1 (the idle JobIssuer's sweep
// working set is a handful of lines — exactly the pinned-L1 case) would read
// a STALE value forever: the host write lands in L2 and invalidates nothing
// device-side. Every read of a host-updated identity word is therefore a
// VOLATILE load —
// ld.volatile is system-scope relaxed under the PTX memory model: it never
// hits L1 and always observes the coherence point (L2). (__ldcg was tried
// first and did NOT change behavior — .cg bypasses L1 allocation but its
// hit semantics on an already-resident line are not the guarantee we need.)
// Plain reads stay correct only for device-private or configure-time words.
__device__ inline uint32_t KvL2ReadU32(const uint32_t* p)
{
    return *(const volatile uint32_t*)p;
}
__device__ inline uint64_t KvL2ReadU64(const uint64_t* p)
{
    return *(const volatile unsigned long long*)p;
}

// Liveness probe for the daemon's cancel path: is this slot still allocated?
// Volatile read (see the KvL2Read* note above): the quiesce sweep polls this
// from a CTA whose L1 may hold the busy-phase line forever.
__device__ inline bool KvSlotInUse(uint32_t slot)
{
    const KvCacheState* st = d_config.kv_cache;
    if (st == nullptr || st->configured == 0u || slot >= st->max_slots) return false;
    return KvL2ReadU32(&st->regions[slot][0].in_use) != 0u;
}

// The slot's published paged token capacity: the cap of the slot's first
// PagedAppend region row. Volatile read on the cap — the host
// republishes the row mid-generation (external filler appends page rows and
// extends the cap with them), and a CTA's L1 may hold the busy-phase line
// forever (see the KvL2Read* note above). 0 when unconfigured or when the
// slot carries no paged row (FixedState-only slots never back-press; the
// built-in allocator's cap covers the whole budget from alloc, so standalone
// callers never observe the wait either).
__device__ inline uint32_t KvSlotPagedCap(uint32_t slot)
{
    const KvCacheState* st = d_config.kv_cache;
    if (st == nullptr || st->configured == 0u || slot >= st->max_slots) return 0u;
    for (uint32_t l = 0u; l < st->max_layers; l++) {
        // kind is a configure-time word — a plain read is correct (see note
        // above); only the host-updated cap needs the volatile path.
        if (st->regions[slot][l].kind == (uint32_t)KvRegionKind::PagedAppend)
            return KvL2ReadU32(&st->regions[slot][l].cap);
    }
    return 0u;
}

// NOTE on direct row addressing: the token-row base formula (page-table
// indirection, wide-page layout, pos >= cap -> nullptr) lives ONLY in the
// public binding, tapid::KvStateView::token_row (include/tapid/kv_state.cuh).
// WorkerOP bodies take the resolved view from TileCtx::state(); core exposes
// no raw-pointer row API over these regions (issue #190 review 1.1/1.2 — the
// early draft helpers were removed along with the model-layer vocabulary
// they carried).

// Sequence identity resolution (issue #190 review 1.4): the 64-bit
// host-assigned seq_id riding TokenId maps to (slot, gen) through the
// device-visible SlotIdentity table. Device code routes by RESOLUTION, never
// by inspecting the id's value — a non-decode sequence simply resolves to
// nothing.
__device__ inline int KvResolveSlot(uint64_t seq_id)
{
    const KvCacheState* st = d_config.kv_cache;
    if (st == nullptr || st->configured == 0u) return -1;
    for (uint32_t s = 0; s < st->max_slots; s++) {
        if (st->slot_id[s].in_use != 0u && st->slot_id[s].seq_id == seq_id)
            return (int)s;
    }
    return -1;
}

// Review 1.4 Part 2: like KvResolveSlot but ignores in_use. The terminal
// publish of a step that was in flight when the host released its slot must
// still land (the daemon's quiesce accounting counts that turn — it is the
// proof the step's kernel is done touching the slot's pages). Binding paths
// must keep using KvResolveSlot: a released identity binds to nothing. The
// row keeps seq_id until the slot's next alloc overwrites it, so this
// resolves exactly in the release→realloc window; after a rebind the old
// identity is gone and the late publish (correctly) resolves to nothing.
__device__ inline int KvResolveSlotLoose(uint64_t seq_id)
{
    const KvCacheState* st = d_config.kv_cache;
    if (st == nullptr || st->configured == 0u) return -1;
    // 0 is the unbound sentinel (SlotIdentity::seq_id) — the host-side demux
    // (DeviceAgent::SlotForSeqId) already rejects it. Matching it here would
    // bind a corrupt/foreign row to the FIRST unbound slot: a ghost turn
    // credit on a slot nobody armed while the row's real chain starves
    // (cloud repro 2026-10-10: the host drain's async sidecar clear raced
    // the back edge's post-publish read, a row arrived as seq 0, and a
    // slot's chain died permanently through exactly this hole).
    if (seq_id == 0u) return -1;
    for (uint32_t s = 0; s < st->max_slots; s++) {
        if (KvL2ReadU64(&st->slot_id[s].seq_id) == seq_id) return (int)s;
    }
    return -1;
}

// The seq_id a slot's live generation owns (0 = no binding — unconfigured
// table, or the daemon polled a slot between release and realloc).
__device__ inline uint64_t KvSlotSeqId(uint32_t slot)
{
    const KvCacheState* st = d_config.kv_cache;
    if (st == nullptr || st->configured == 0u || slot >= st->max_slots)
        return 0u;
    if (KvL2ReadU32(&st->slot_id[slot].in_use) == 0u) return 0u;
    return KvL2ReadU64(&st->slot_id[slot].seq_id);
}

// Bind by sequence identity: resolve seq → slot, then take the region only
// when the slot's identity gen still matches the region's gen. The gen
// match is what drops a binding that raced a release/realloc instead of
// silently handing a dead sequence's row identity the new generation's
// region.
__device__ inline const KvRegionDesc* KvLookupSeq(uint64_t seq_id,
                                                  uint32_t layer)
{
    const int slot = KvResolveSlot(seq_id);
    if (slot < 0) return nullptr;
    const KvRegionDesc* d = KvLookup((uint32_t)slot, layer);
    if (d == nullptr) return nullptr;
    const KvCacheState* st = d_config.kv_cache;
    if (st->slot_id[slot].gen != d->gen) return nullptr;
    return d;
}

}  // namespace tapid

#endif  // __CUDACC__

#endif  // TAPID_KV_CACHE_MGR_CUH
