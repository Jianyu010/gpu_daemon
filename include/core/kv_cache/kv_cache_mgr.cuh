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

// Liveness probe for the daemon's cancel path: is this slot still allocated?
__device__ inline bool KvSlotInUse(uint32_t slot)
{
    const KvCacheState* st = d_config.kv_cache;
    if (st == nullptr || st->configured == 0u || slot >= st->max_slots) return false;
    return st->regions[slot][0].in_use != 0u;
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

// Advance the committed-token head pointer by n (PagedAppend bookkeeping
// only — reads
// are pos-masked and do not consult len; design §3.1 append semantics).
__device__ inline void KvAdvance(const KvRegionDesc& d, uint32_t n)
{
    if (d.kind != (uint32_t)KvRegionKind::PagedAppend) return;
    KvRegionDesc* mutable_d = const_cast<KvRegionDesc*>(&d);
    const uint32_t next = mutable_d->len + n;
    mutable_d->len = (next <= d.cap) ? next : d.cap;
}

}  // namespace tapid

#endif  // __CUDACC__

#endif  // TAPID_KV_CACHE_MGR_CUH
