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

// The slot's published FA token capacity (paged KV): the cap of the slot's
// first PagedAppend region row. Volatile read on the cap — the host
// republishes the row mid-generation (external filler appends page rows and
// extends the cap with them), and a CTA's L1 may hold the busy-phase line
// forever (see the KvL2Read* note above). 0 when unconfigured or when the
// slot carries no paged row (FixedState-only slots never back-press; the
// built-in allocator's cap covers the whole budget from alloc, so standalone
// callers never observe the wait either).
__device__ inline uint32_t KvSlotFaCap(uint32_t slot)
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

// Wide-page paged-append token-row base (paged KV, issue #190 §3.1). Maps
// absolute token position pos_abs through the slot's page list:
//   page = slot_pages[slot][pos_abs / page_size]
//   row  = page * (page_size * n_paged_layers) + page_row * page_size + pos_abs % page_size
// and returns the storage-typed pointer to the token's row start (col 0) in
// the region's pool. Returns nullptr when unconfigured / out of range —
// callers keep the pre-paging nullptr semantics (skip the write; read 0.0,
// which is the pos-mask's arithmetic identity).
//
// The paged layout is a WIDE page: one page holds KV_PAGE_SIZE tokens of ALL
// paged layers (the page table is per slot, shared by every paged layer of
// the sequence). FixedState regions are NOT paged — callers keep using
// d.base for them.
__device__ inline void* KvFaTokenPtr(const KvRegionDesc& d, uint32_t slot,
                                     uint32_t pos_abs)
{
    const KvCacheState* st = d_config.kv_cache;
    if (st == nullptr || st->configured == 0u) return nullptr;
    if (slot >= st->max_slots || d.kind != (uint32_t)KvRegionKind::PagedAppend)
        return nullptr;
    if (pos_abs >= d.cap) return nullptr;   // same drop/clamp as contiguous cap
    const uint32_t page = st->slot_pages[slot][pos_abs / st->page_size];
    const uint64_t row =
        (uint64_t)page * ((uint64_t)st->page_size * st->n_paged_layers) +
        (uint64_t)d.page_row * st->page_size + (pos_abs % st->page_size);
    return (char*)d.base + row * d.stride_elems * elem_size_bytes(d.dtype);
}

// Append/overwrite n_elems F32 values at absolute position pos_abs of the
// region, converting to the region's storage dtype. Bounds-checked: a write
// past the region is dropped (audit surfaces it) rather than corrupting a
// neighbor. Callers guarantee single-writer per (slot, layer) via the
// program-chain serialization (design §3.1).
__device__ inline void KvWriteRange(uint32_t slot, const KvRegionDesc& d,
                                    uint32_t pos_abs, const float* src,
                                    uint32_t n_elems)
{
    if (d.base == nullptr || src == nullptr || n_elems == 0u) return;
    if (d.dtype != DType::BF16 && d.dtype != DType::F32) return;
    char* base;
    if (d.kind == (uint32_t)KvRegionKind::PagedAppend) {
        // PagedAppend: one call writes one token row (n_elems ≤ stride_elems).
        void* row = KvFaTokenPtr(d, slot, pos_abs);
        if (row == nullptr || n_elems > d.stride_elems) return;
        base = (char*)row;
    } else {
        // FixedState overwrite block: the whole region is the "row" (pos ignored,
        // matching the pre-paging layout).
        if (n_elems > d.stride_elems) return;
        base = (char*)d.base;
    }
    if (d.dtype == DType::BF16) {
        __nv_bfloat16* dst = (__nv_bfloat16*)base;
        for (uint32_t i = 0; i < n_elems; i++) dst[i] = __float2bfloat16(src[i]);
    } else {
        float* dst = (float*)base;
        for (uint32_t i = 0; i < n_elems; i++) dst[i] = src[i];
    }
}

// Read n_elems elements at absolute position pos_abs, widening to F32. Reads
// past the region clamp to zero-fill (the paged read path is pos-masked by the
// caller anyway; zero is the mask's arithmetic identity, not a data source).
__device__ inline void KvReadRange(uint32_t slot, const KvRegionDesc& d,
                                   uint32_t pos_abs, float* dst,
                                   uint32_t n_elems)
{
    if (d.base == nullptr || dst == nullptr || n_elems == 0u) return;
    char* base = nullptr;
    if (d.kind == (uint32_t)KvRegionKind::PagedAppend) {
        void* row = KvFaTokenPtr(d, slot, pos_abs);
        if (row != nullptr && n_elems <= d.stride_elems) base = (char*)row;
    } else if (n_elems <= d.stride_elems) {
        base = (char*)d.base;
    }
    if (base == nullptr) {
        for (uint32_t i = 0; i < n_elems; i++) dst[i] = 0.0f;
        return;
    }
    if (d.dtype == DType::BF16) {
        const __nv_bfloat16* src = (const __nv_bfloat16*)base;
        for (uint32_t i = 0; i < n_elems; i++) dst[i] = __bfloat162float(src[i]);
    } else if (d.dtype == DType::F32) {
        const float* src = (const float*)base;
        for (uint32_t i = 0; i < n_elems; i++) dst[i] = src[i];
    } else {
        for (uint32_t i = 0; i < n_elems; i++) dst[i] = 0.0f;
    }
}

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
