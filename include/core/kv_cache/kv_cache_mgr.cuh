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

// Append/overwrite n_elems F32 values at absolute position pos_abs of the
// region, converting to the region's storage dtype. Bounds-checked: a write
// past the region is dropped (audit surfaces it) rather than corrupting a
// neighbor. Callers guarantee single-writer per (slot, layer) via the
// program-chain serialization (design §3.1).
__device__ inline void KvWriteRange(const KvRegionDesc& d, uint32_t pos_abs,
                                    const float* src, uint32_t n_elems)
{
    if (d.base == nullptr || src == nullptr || n_elems == 0u) return;
    const uint64_t region_elems =
        (d.kind == (uint32_t)KvRegionKind::FaKv)
            ? (uint64_t)d.cap * d.stride_elems
            : (uint64_t)d.stride_elems;
    const uint64_t off =
        (d.kind == (uint32_t)KvRegionKind::FaKv)
            ? (uint64_t)pos_abs * d.stride_elems
            : 0ull;
    if (off + (uint64_t)n_elems > region_elems) return;   // bounds: drop, don't corrupt
    if (d.dtype == DType::BF16) {
        __nv_bfloat16* dst = (__nv_bfloat16*)d.base + off;
        for (uint32_t i = 0; i < n_elems; i++) dst[i] = __float2bfloat16(src[i]);
    } else if (d.dtype == DType::F32) {
        float* dst = (float*)d.base + off;
        for (uint32_t i = 0; i < n_elems; i++) dst[i] = src[i];
    }
    // Other dtypes: region stays untouched (Configure only publishes BF16/F32).
}

// Read n_elems elements at absolute position pos_abs, widening to F32. Reads
// past the region clamp to zero-fill (the FA read path is pos-masked by the
// caller anyway; zero is the mask's arithmetic identity, not a data source).
__device__ inline void KvReadRange(const KvRegionDesc& d, uint32_t pos_abs,
                                   float* dst, uint32_t n_elems)
{
    if (d.base == nullptr || dst == nullptr || n_elems == 0u) return;
    const uint64_t region_elems =
        (d.kind == (uint32_t)KvRegionKind::FaKv)
            ? (uint64_t)d.cap * d.stride_elems
            : (uint64_t)d.stride_elems;
    const uint64_t off =
        (d.kind == (uint32_t)KvRegionKind::FaKv)
            ? (uint64_t)pos_abs * d.stride_elems
            : 0ull;
    if (d.dtype == DType::BF16) {
        const __nv_bfloat16* src = (const __nv_bfloat16*)d.base + off;
        for (uint32_t i = 0; i < n_elems; i++) {
            dst[i] = (off + i < region_elems) ? __bfloat162float(src[i]) : 0.0f;
        }
    } else if (d.dtype == DType::F32) {
        const float* src = (const float*)d.base + off;
        for (uint32_t i = 0; i < n_elems; i++) {
            dst[i] = (off + i < region_elems) ? src[i] : 0.0f;
        }
    }
}

// Advance the committed-token head pointer by n (FA bookkeeping only — reads
// are pos-masked and do not consult len; design §3.1 append semantics).
__device__ inline void KvAdvance(const KvRegionDesc& d, uint32_t n)
{
    if (d.kind != (uint32_t)KvRegionKind::FaKv) return;
    KvRegionDesc* mutable_d = const_cast<KvRegionDesc*>(&d);
    const uint32_t next = mutable_d->len + n;
    mutable_d->len = (next <= d.cap) ? next : d.cap;
}

}  // namespace tapid

#endif  // __CUDACC__

#endif  // TAPID_KV_CACHE_MGR_CUH
