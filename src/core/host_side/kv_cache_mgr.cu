// src/core/host_side/kv_cache_mgr.cu — host half of the kv_cache_mgr
// (issue #190 decode design §3.1/§3.2). DeviceAgent owns the HBM pool and the
// descriptor/decode-ctl tables; this TU holds the manager logic: layout build,
// publish, per-slot alloc/release, audit, and the decode-arm bookkeeping.
//
// Publication pattern is the DenseWeight one: pinned host staging → cudaMemcpy
// into an HBM table the device reads through a stable DeviceConfig pointer.

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "core/kv_cache/kv_cache_mgr.cuh"
#include "core/host_side/device_agent.cuh"

namespace {

#define KV_CUDA_CHECK(call, err_out)                                  \
    do {                                                              \
        cudaError_t e_ = (call);                                      \
        if (e_ != cudaSuccess) {                                      \
            (err_out) = std::string("CUDA error: ") +                 \
                        cudaGetErrorString(e_);                       \
            return false;                                             \
        }                                                             \
    } while (0)

constexpr uint64_t kKvRegionAlign = 256;   // matches DENSE_WEIGHT_ALIGNMENT

}  // namespace

namespace tapid {

// Build the [slot][layer] descriptor table. `pool_base` may be null for a
// sizing-only pass (bases stay null); with a base, FA regions cluster at the
// pool start, GDN regions after, both slot-major then layer-order.
bool BuildKvCacheState(KvCacheState* staging, uint32_t max_slots,
                       uint32_t max_len, const uint32_t* layer_kinds,
                       uint32_t n_layers, uint32_t fa_stride_elems,
                       uint64_t gdn_region_elems, DType fa_dtype,
                       DType gdn_dtype, void* pool_base,
                       uint64_t& pool_bytes_out)
{
    if (staging == nullptr || layer_kinds == nullptr) return false;
    if (max_slots == 0u || max_slots > MAX_DECODE_SLOTS || max_len == 0u ||
        n_layers == 0u || n_layers > (uint32_t)MAX_LAYERS ||
        fa_stride_elems == 0u || gdn_region_elems == 0u) {
        return false;
    }

    memset(staging, 0, sizeof(KvCacheState));
    staging->max_slots  = max_slots;
    staging->max_layers = n_layers;
    staging->max_len    = max_len;

    const uint64_t fa_elem_bytes  = (fa_dtype  == DType::BF16) ? 2u : 4u;
    const uint64_t gdn_elem_bytes = (gdn_dtype == DType::BF16) ? 2u : 4u;
    const uint64_t fa_region_bytes =
        (uint64_t)max_len * fa_stride_elems * fa_elem_bytes;
    const uint64_t gdn_region_bytes = gdn_region_elems * gdn_elem_bytes;

    char* fa_cursor  = (char*)pool_base;
    char* gdn_cursor = (char*)pool_base;
    if (pool_base != nullptr) {
        // GDN cluster starts after the (aligned) FA cluster so the two bump
        // cursors never overlap.
        uint64_t fa_total = 0u;
        for (uint32_t s = 0; s < max_slots; s++)
            for (uint32_t l = 0; l < n_layers; l++)
                if (layer_kinds[l] == KV_LAYER_KIND_FA) fa_total += fa_region_bytes;
        gdn_cursor = fa_cursor + ((fa_total + kKvRegionAlign - 1) /
                                  kKvRegionAlign) * kKvRegionAlign;
    }

    for (uint32_t s = 0; s < max_slots; s++) {
        for (uint32_t l = 0; l < n_layers; l++) {
            KvRegionDesc& d = staging->regions[s][l];
            if (layer_kinds[l] == KV_LAYER_KIND_FA) {
                d.base         = fa_cursor;
                d.len          = 0u;
                d.cap          = max_len;
                d.in_use       = 0u;
                d.stride_elems = fa_stride_elems;
                d.dtype        = fa_dtype;
                d.kind         = (uint32_t)KvRegionKind::FaKv;
                d.gen          = 0u;
                if (pool_base != nullptr) {
                    fa_cursor += (fa_region_bytes + kKvRegionAlign - 1) /
                                 kKvRegionAlign * kKvRegionAlign;
                }
            } else {
                d.base         = gdn_cursor;
                d.len          = 1u;
                d.cap          = 1u;
                d.in_use       = 0u;
                d.stride_elems = gdn_region_elems;
                d.dtype        = gdn_dtype;
                d.kind         = (uint32_t)KvRegionKind::GdnState;
                d.gen          = 0u;
                if (pool_base != nullptr) {
                    gdn_cursor += (gdn_region_bytes + kKvRegionAlign - 1) /
                                  kKvRegionAlign * kKvRegionAlign;
                }
            }
        }
    }

    char* end_cursor = (fa_cursor > gdn_cursor) ? fa_cursor : gdn_cursor;
    if (pool_base != nullptr) {
        staging->configured = 1u;
        pool_bytes_out = (uint64_t)(end_cursor - (char*)pool_base);
    } else {
        // Sizing pass: sum region bytes with alignment.
        uint64_t total = 0u;
        for (uint32_t s = 0; s < max_slots; s++) {
            for (uint32_t l = 0; l < n_layers; l++) {
                const uint64_t rb = (layer_kinds[l] == KV_LAYER_KIND_FA)
                                        ? fa_region_bytes : gdn_region_bytes;
                total += (rb + kKvRegionAlign - 1) / kKvRegionAlign * kKvRegionAlign;
            }
        }
        pool_bytes_out = total;
    }
    return true;
}

}  // namespace tapid

// ---------------------------------------------------------------------------
// DeviceAgent manager methods
// ---------------------------------------------------------------------------

bool DeviceAgent::KvConfigure(uint32_t max_slots, uint32_t max_len,
                              const uint32_t* layer_kinds, uint32_t n_layers,
                              uint32_t fa_stride_elems, uint64_t gdn_region_elems,
                              DType fa_dtype, DType gdn_dtype,
                              const tapid::DecodeLoopCtl& decode_cfg,
                              std::string& error)
{
    if (h_kv_cache_staging_ == nullptr || d_kv_cache_ == nullptr ||
        h_decode_ctl_staging_ == nullptr || d_decode_ctl_ == nullptr) {
        error = "kv cache tables not allocated (DeviceMemAlloc missing?)";
        return false;
    }
    cudaSetDevice(gpu_);

    // Sizing pass (pool_base == nullptr).
    uint64_t pool_bytes = 0u;
    if (!tapid::BuildKvCacheState(h_kv_cache_staging_, max_slots, max_len,
                                  layer_kinds, n_layers, fa_stride_elems,
                                  gdn_region_elems, fa_dtype, gdn_dtype,
                                  nullptr, pool_bytes)) {
        error = "kv configure: invalid layout arguments";
        return false;
    }

    // (Re)allocate the TAPID-owned pool. Grow-only: reconfigure with a smaller
    // layout keeps the old (larger) allocation — simpler than retirement.
    if (pool_bytes > d_kv_pool_bytes_) {
        if (d_kv_pool_ != nullptr) cudaFree(d_kv_pool_);
        KV_CUDA_CHECK(cudaMalloc(&d_kv_pool_, pool_bytes), error);
        d_kv_pool_bytes_ = pool_bytes;
    }
    KV_CUDA_CHECK(cudaMemset(d_kv_pool_, 0, pool_bytes), error);

    // Placement pass with the real base.
    uint64_t placed = 0u;
    if (!tapid::BuildKvCacheState(h_kv_cache_staging_, max_slots, max_len,
                                  layer_kinds, n_layers, fa_stride_elems,
                                  gdn_region_elems, fa_dtype, gdn_dtype,
                                  d_kv_pool_, placed)) {
        error = "kv configure: placement pass failed";
        return false;
    }
    KV_CUDA_CHECK(cudaMemcpy(d_kv_cache_, h_kv_cache_staging_,
                             sizeof(tapid::KvCacheState),
                             cudaMemcpyHostToDevice), error);

    // Decode daemon generation config. `enabled` always follows a successful
    // configure — the daemon exists only when the mgr does. DecodeSlotState
    // embeds cuda::atomic (copy ctor deleted), so the struct travels by
    // memcpy, matching how it crosses PCIe below.
    memcpy(h_decode_ctl_staging_, &decode_cfg, sizeof(tapid::DecodeLoopCtl));
    h_decode_ctl_staging_->enabled = 1u;
    memset(h_decode_ctl_staging_->slot, 0, sizeof(h_decode_ctl_staging_->slot));
    KV_CUDA_CHECK(cudaMemcpy(d_decode_ctl_, h_decode_ctl_staging_,
                             sizeof(tapid::DecodeLoopCtl),
                             cudaMemcpyHostToDevice), error);

    printf("[gpu%u] kv_cache configured: slots=%u layers=%u max_len=%u pool=%.2f GiB\n",
           gpu_, max_slots, n_layers, max_len,
           (double)pool_bytes / (1024.0 * 1024.0 * 1024.0));
    return true;
}

bool DeviceAgent::KvAllocSequence(uint32_t slot, uint32_t prompt_len,
                                  uint32_t max_new_tokens, std::string& error)
{
    if (h_kv_cache_staging_ == nullptr || d_kv_cache_ == nullptr ||
        h_decode_ctl_staging_ == nullptr || d_decode_ctl_ == nullptr) {
        error = "kv cache not configured";
        return false;
    }
    if (h_kv_cache_staging_->configured == 0u) {
        error = "kv alloc: not configured";
        return false;
    }
    if (slot >= h_kv_cache_staging_->max_slots) {
        error = "kv alloc: slot out of range";
        return false;
    }
    cudaSetDevice(gpu_);

    // Zero the slot's regions (design §1.3 item 5: GDN has no pos mask to hide
    // stale elements from a previous generation). Regions are idle here: the
    // slot is not in use and the daemon has not fed this generation.
    for (uint32_t l = 0; l < h_kv_cache_staging_->max_layers; l++) {
        const tapid::KvRegionDesc& d = h_kv_cache_staging_->regions[slot][l];
        if (d.base == nullptr) continue;
        const uint64_t bytes =
            (d.kind == (uint32_t)tapid::KvRegionKind::FaKv)
                ? (uint64_t)d.cap * d.stride_elems *
                      ((d.dtype == DType::BF16) ? 2u : 4u)
                : d.stride_elems * ((d.dtype == DType::BF16) ? 2u : 4u);
        KV_CUDA_CHECK(cudaMemset(d.base, 0, bytes), error);
    }

    // gen++ on both paths: alloc and release each invalidate stale descriptors.
    for (uint32_t l = 0; l < h_kv_cache_staging_->max_layers; l++) {
        tapid::KvRegionDesc& d = h_kv_cache_staging_->regions[slot][l];
        d.in_use = 1u;
        d.gen   += 1u;
        d.len    = (d.kind == (uint32_t)tapid::KvRegionKind::FaKv) ? 0u : 1u;
    }
    // Republish ONLY this slot's row: readers of other slots keep streaming the
    // live table, and this slot had in_use=0 (no device reader can hold a torn
    // descriptor for a region it never saw published).
    KV_CUDA_CHECK(cudaMemcpy(d_kv_cache_->regions[slot],
                             h_kv_cache_staging_->regions[slot],
                             sizeof(tapid::KvRegionDesc) *
                                 h_kv_cache_staging_->max_layers,
                             cudaMemcpyHostToDevice), error);

    // Arm the decode loop. The FIRST generated token arrives through the
    // prefill's own terminal [T,2] (SBW mailbox), so the feed budget is
    // max_new_tokens - 1; the daemon stops on EOS or when the budget is spent.
    tapid::DecodeSlotState& st = h_decode_ctl_staging_->slot[slot];
    st.active    = 1u;
    st.remaining = (max_new_tokens > 0u) ? max_new_tokens - 1u : 0u;
    st.done      = 0u;
    st.pos       = prompt_len;    // next feed position = prompt length
    st.done_token = 0u;
    st.fed_steps  = 0u;
    // done_gen is deliberately NOT reset: it is a monotonic mailbox sequence;
    // the daemon syncs its local cursor for inactive slots.
    KV_CUDA_CHECK(cudaMemcpy(&d_decode_ctl_->slot[slot], &st,
                             sizeof(tapid::DecodeSlotState),
                             cudaMemcpyHostToDevice), error);
    return true;
}

bool DeviceAgent::KvReleaseSequence(uint32_t slot, std::string& error)
{
    if (h_kv_cache_staging_ == nullptr || d_kv_cache_ == nullptr ||
        h_decode_ctl_staging_ == nullptr || d_decode_ctl_ == nullptr) {
        error = "kv cache not configured";
        return false;
    }
    if (slot >= h_kv_cache_staging_->max_slots) {
        error = "kv release: slot out of range";
        return false;
    }
    cudaSetDevice(gpu_);

    for (uint32_t l = 0; l < h_kv_cache_staging_->max_layers; l++) {
        tapid::KvRegionDesc& d = h_kv_cache_staging_->regions[slot][l];
        d.in_use = 0u;   // daemon's cancel probe sees this at the step boundary
        d.gen   += 1u;
    }
    // Row-copy (not whole-table): concurrent readers of other slots must not
    // observe a torn table. The in_use=0 word within the row is 4-byte aligned
    // — the store the daemon polls is atomic in practice even mid-copy.
    KV_CUDA_CHECK(cudaMemcpy(d_kv_cache_->regions[slot],
                             h_kv_cache_staging_->regions[slot],
                             sizeof(tapid::KvRegionDesc) *
                                 h_kv_cache_staging_->max_layers,
                             cudaMemcpyHostToDevice), error);

    h_decode_ctl_staging_->slot[slot].active = 0u;
    h_decode_ctl_staging_->slot[slot].done   = 1u;
    KV_CUDA_CHECK(cudaMemcpy(&d_decode_ctl_->slot[slot],
                             &h_decode_ctl_staging_->slot[slot],
                             sizeof(tapid::DecodeSlotState),
                             cudaMemcpyHostToDevice), error);
    return true;
}

bool DeviceAgent::KvDumpAudit(std::string& out)
{
    if (d_kv_cache_ == nullptr || h_kv_cache_staging_ == nullptr) {
        out = "kv cache not allocated\n";
        return false;
    }
    cudaSetDevice(gpu_);
    // Read the LIVE device table, not the host mirror — len/gen drift is
    // exactly what an audit is for (design §1.3 item 1).
    std::string err;
    KV_CUDA_CHECK(cudaMemcpy(h_kv_cache_staging_, d_kv_cache_,
                             sizeof(tapid::KvCacheState),
                             cudaMemcpyDeviceToHost), err);
    if (!err.empty()) {
        out = "kv audit: " + err + "\n";
        return false;
    }
    const tapid::KvCacheState& st = *h_kv_cache_staging_;
    char line[192];
    snprintf(line, sizeof(line),
             "[gpu%u] kv audit: configured=%u slots=%u layers=%u max_len=%u\n",
             gpu_, st.configured, st.max_slots, st.max_layers, st.max_len);
    out += line;
    if (st.configured == 0u) return true;
    for (uint32_t s = 0; s < st.max_slots; s++) {
        for (uint32_t l = 0; l < st.max_layers; l++) {
            const tapid::KvRegionDesc& d = st.regions[s][l];
            snprintf(line, sizeof(line),
                     "  slot=%u layer=%2u kind=%s len=%u cap=%u in_use=%u gen=%u base=%p\n",
                     s, l,
                     (d.kind == (uint32_t)tapid::KvRegionKind::FaKv) ? "FA" : "GDN",
                     d.len, d.cap, d.in_use, d.gen, d.base);
            out += line;
        }
    }
    return true;
}
