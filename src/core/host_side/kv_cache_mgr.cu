// src/core/host_side/kv_cache_mgr.cu — host half of the kv_cache_mgr
// (issue #190 decode design §3.1/§3.2). DeviceAgent owns the HBM pool and the
// descriptor/decode-ctl tables; this TU holds the manager logic: layout build,
// publish, per-slot alloc/release, audit, and the decode-arm bookkeeping.
//
// Publication pattern is the DenseWeight one: pinned host staging → cudaMemcpy
// into an HBM table the device reads through a stable DeviceConfig pointer.

#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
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
                        cudaGetErrorString(e_) + " (kv_cache_mgr.cu:" \
                        + std::to_string(__LINE__) + ")";             \
            return false;                                             \
        }                                                             \
    } while (0)

constexpr uint64_t kKvRegionAlign = 256;   // matches DENSE_WEIGHT_ALIGNMENT

}  // namespace

namespace tapid {

// Build the [slot][layer] descriptor table. `pool_base` may be null for a
// sizing-only pass (bases stay null); with a base, the paged page pool sits
// at the pool start and fixed-state regions bump after it, slot-major then
// layer-order.
//
// Paged layout (issue #190 §3.1 evolution): the paged segment is ONE pool of
// wide pages — a page holds KV_PAGE_SIZE tokens of every paged layer — addressed
// through the per-slot slot_pages table in the device-visible KvCacheState. The
// v0 pool still covers the worst case (max_slots * ceil(max_len/16) pages),
// the same order of magnitude as the pre-paging contiguous pool; the on-demand
// win arrives with the filler modes, not with the layout itself.
bool BuildKvCacheState(KvCacheState* staging, uint32_t max_slots,
                       uint32_t max_len, const uint32_t* layer_kinds,
                       uint32_t n_layers, uint32_t paged_stride_elems,
                       uint64_t fixed_state_elems, DType paged_dtype,
                       DType fixed_dtype, void* pool_base,
                       uint64_t& pool_bytes_out)
{
    if (staging == nullptr || layer_kinds == nullptr) return false;
    if (max_slots == 0u || max_slots > MAX_DECODE_SLOTS || max_len == 0u ||
        n_layers == 0u || n_layers > (uint32_t)MAX_LAYERS ||
        paged_stride_elems == 0u || fixed_state_elems == 0u) {
        return false;
    }
    if (max_len > MAX_SLOT_PAGES * KV_PAGE_SIZE) return false;   // page-table cap

    memset(staging, 0, sizeof(KvCacheState));
    staging->max_slots  = max_slots;
    staging->max_layers = n_layers;
    staging->max_len    = max_len;
    staging->page_size  = KV_PAGE_SIZE;

    const uint64_t paged_elem_bytes  = elem_size_bytes(paged_dtype);
    const uint64_t fixed_elem_bytes = elem_size_bytes(fixed_dtype);

    uint32_t n_paged_layers = 0u;
    for (uint32_t l = 0; l < n_layers; l++)
        if (layer_kinds[l] == KV_KIND_PAGED_APPEND) n_paged_layers++;
    staging->n_paged_layers = n_paged_layers;

    const uint32_t pages_per_slot =
        (max_len + KV_PAGE_SIZE - 1u) / KV_PAGE_SIZE;
    const uint64_t page_bytes =
        (uint64_t)KV_PAGE_SIZE * n_paged_layers * paged_stride_elems * paged_elem_bytes;
    const uint64_t fixed_region_bytes = fixed_state_elems * fixed_elem_bytes;
    const uint64_t paged_pool_bytes =
        (uint64_t)max_slots * pages_per_slot * page_bytes;

    char* paged_cursor  = (char*)pool_base;
    char* fixed_cursor = (char*)pool_base;
    if (pool_base != nullptr) {
        // Fixed-state cluster starts after the (aligned) page pool so the two bump
        // cursors never overlap.
        fixed_cursor = paged_cursor + ((paged_pool_bytes + kKvRegionAlign - 1) /
                                  kKvRegionAlign) * kKvRegionAlign;
    }

    for (uint32_t s = 0; s < max_slots; s++) {
        uint32_t page_row = 0u;
        for (uint32_t l = 0; l < n_layers; l++) {
            KvRegionDesc& d = staging->regions[s][l];
            if (layer_kinds[l] == KV_KIND_PAGED_APPEND) {
                // All paged rows share the page-pool base; the per-layer offset
                // inside a wide page comes from page_row (the formula lives in
                // tapid::KvStateView::token_row, include/tapid/kv_state.cuh).
                d.base         = paged_cursor;
                d.len          = 0u;
                d.cap          = pages_per_slot * KV_PAGE_SIZE;  // narrowed at Alloc
                d.in_use       = 0u;
                d.page_row       = page_row++;
                d.stride_elems = paged_stride_elems;
                d.dtype        = paged_dtype;
                d.kind         = (uint32_t)KvRegionKind::PagedAppend;
                d.gen          = 0u;
            } else {
                d.base         = fixed_cursor;
                d.len          = 1u;
                d.cap          = 1u;
                d.in_use       = 0u;
                d.page_row       = 0u;
                d.stride_elems = fixed_state_elems;
                d.dtype        = fixed_dtype;
                d.kind         = (uint32_t)KvRegionKind::FixedState;
                d.gen          = 0u;
                if (pool_base != nullptr) {
                    fixed_cursor += (fixed_region_bytes + kKvRegionAlign - 1) /
                                  kKvRegionAlign * kKvRegionAlign;
                }
            }
        }
    }

    char* end_cursor = (paged_cursor > fixed_cursor) ? paged_cursor : fixed_cursor;
    if (pool_base != nullptr) {
        staging->configured = 1u;
        pool_bytes_out = (uint64_t)(end_cursor - (char*)pool_base);
    } else {
        // Sizing pass: page pool + per-region fixed-state bytes, both aligned.
        uint64_t total = ((paged_pool_bytes + kKvRegionAlign - 1) /
                          kKvRegionAlign) * kKvRegionAlign;
        for (uint32_t s = 0; s < max_slots; s++) {
            for (uint32_t l = 0; l < n_layers; l++) {
                if (layer_kinds[l] != KV_KIND_PAGED_APPEND) {
                    total += (fixed_region_bytes + kKvRegionAlign - 1) /
                             kKvRegionAlign * kKvRegionAlign;
                }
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
                              uint32_t paged_stride_elems, uint64_t fixed_state_elems,
                              DType paged_dtype, DType fixed_dtype,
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
                                  layer_kinds, n_layers, paged_stride_elems,
                                  fixed_state_elems, paged_dtype, fixed_dtype,
                                  nullptr, pool_bytes)) {
        error = "kv configure: invalid layout arguments";
        return false;
    }

    // (Re)allocate the TAPID-owned pool. Grow-only: reconfigure with a smaller
    // layout keeps the old (larger) allocation — simpler than retirement.
    // Stream-ordered (PR#201 review finding 2): the shim requires
    // tapid_launch() before tapid_kv_configure(), so the omni_entry kernel is
    // already resident here — plain cudaMalloc/cudaFree synchronize across
    // executing streams and can hang waiting for a kernel that never exits.
    // The dedicated nonblocking upload stream (the DenseWeight install's)
    // carries no resident work, so its ordered allocator is persistent-kernel
    // safe.
    if (pool_bytes > d_kv_pool_bytes_) {
        if (d_kv_pool_ != nullptr) {
            KV_CUDA_CHECK(cudaFreeAsync(d_kv_pool_,
                                        dense_weight_upload_stream_), error);
            // Freed asynchronously: a failed re-alloc below must not leave a
            // dangling pointer for the destructor, and a stale byte count
            // must not let a later configure skip the allocation.
            d_kv_pool_       = nullptr;
            d_kv_pool_bytes_ = 0u;
        }
        KV_CUDA_CHECK(cudaMallocAsync(&d_kv_pool_, pool_bytes,
                                      dense_weight_upload_stream_), error);
        d_kv_pool_bytes_ = pool_bytes;
    }
    KV_CUDA_CHECK(cudaMemsetAsync(d_kv_pool_, 0, pool_bytes,
                                  dense_weight_upload_stream_), error);
    // Hand the pool back to the null-stream chain: the device learns the new
    // table only through the publish DMAs below (null stream) and starts
    // touching pages after that — the publish must wait for the pool zero so
    // "kernel sees the new table" still implies "pool already zeroed".
    {
        cudaEvent_t kv_pool_zeroed = nullptr;
        KV_CUDA_CHECK(cudaEventCreateWithFlags(&kv_pool_zeroed,
                                               cudaEventDisableTiming), error);
        KV_CUDA_CHECK(cudaEventRecord(kv_pool_zeroed,
                                      dense_weight_upload_stream_), error);
        KV_CUDA_CHECK(cudaStreamWaitEvent(0, kv_pool_zeroed, 0), error);
        cudaEventDestroy(kv_pool_zeroed);
    }

    // Placement pass with the real base.
    uint64_t placed = 0u;
    if (!tapid::BuildKvCacheState(h_kv_cache_staging_, max_slots, max_len,
                                  layer_kinds, n_layers, paged_stride_elems,
                                  fixed_state_elems, paged_dtype, fixed_dtype,
                                  d_kv_pool_, placed)) {
        error = "kv configure: placement pass failed";
        return false;
    }
    KV_CUDA_CHECK(cudaMemcpy(d_kv_cache_, h_kv_cache_staging_,
                             sizeof(tapid::KvCacheState),
                             cudaMemcpyHostToDevice), error);

    // Page free list (paged mode). Identity order, or a fixed-seed
    // Fisher-Yates permutation under TAPID_KV_SCRAMBLE=1: allocations then
    // hand out scattered pages, exercising the device's paged gather
    // end-to-end (decode_smoke output must be identical either way).
    {
        uint32_t n_paged_layers = 0u;
        for (uint32_t l = 0; l < n_layers; l++)
            if (layer_kinds[l] == tapid::KV_KIND_PAGED_APPEND) n_paged_layers++;
        kv_page_bytes_ = (uint64_t)tapid::KV_PAGE_SIZE * n_paged_layers *
                         paged_stride_elems * tapid::elem_size_bytes(paged_dtype);
        const uint32_t total_pages =
            max_slots * ((max_len + tapid::KV_PAGE_SIZE - 1u) /
                         tapid::KV_PAGE_SIZE);
        kv_total_pages_ = total_pages;
        for (uint32_t s = 0; s < tapid::MAX_DECODE_SLOTS; s++) {
            kv_slot_internal_pages_[s].clear();
            // A reconfigure re-zeroes the device mailbox (below), so any
            // stale quiesce-pending gate from the previous table can
            // never be acked — clear it with the rest of the
            // per-slot state.
            kv_slot_quiesce_awaiting_[s] = false;
            kv_slot_quiesce_baseline_[s] = 0u;
        }
        kv_free_pages_.resize(total_pages);
        std::iota(kv_free_pages_.begin(), kv_free_pages_.end(), 0u);
        const char* scramble = std::getenv("TAPID_KV_SCRAMBLE");
        if (scramble != nullptr && scramble[0] == '1') {
            std::mt19937 rng(0x5EED1234u ^ total_pages);
            for (uint32_t i = total_pages - 1u; i > 0u; i--) {
                std::uniform_int_distribution<uint32_t> pick(0u, i);
                std::swap(kv_free_pages_[i], kv_free_pages_[pick(rng)]);
            }
        }
    }

    // Decode back-edge generation config. `enabled` always follows a
    // successful configure — the loop exists only when the mgr does.
    // DecodeSlotState embeds cuda::atomic (copy ctor deleted), so the struct
    // travels by memcpy, matching how it crosses PCIe below.
    memcpy(h_decode_ctl_staging_, &decode_cfg, sizeof(tapid::DecodeLoopCtl));
    h_decode_ctl_staging_->enabled = 1u;
    memset(h_decode_ctl_staging_->slot, 0, sizeof(h_decode_ctl_staging_->slot));
    // Quiesce mailbox (review 1.4 Part 2) is DEVICE-OWNED: never host-written
    // after this zero.
    memset(h_decode_ctl_staging_->slot_quiesced_gen, 0,
           sizeof(h_decode_ctl_staging_->slot_quiesced_gen));
    // Review 1.5: batch-namespace correlation counter and the quiesce-report
    // dedup generations are DEVICE-owned from here on — zeroed once now.
    h_decode_ctl_staging_->batch_seq.store(0ull);
    memset(h_decode_ctl_staging_->reported_gen, 0,
           sizeof(h_decode_ctl_staging_->reported_gen));
    KV_CUDA_CHECK(cudaMemcpy(d_decode_ctl_, h_decode_ctl_staging_,
                             sizeof(tapid::DecodeLoopCtl),
                             cudaMemcpyHostToDevice), error);

    printf("[gpu%u] kv_cache configured: slots=%u layers=%u max_len=%u "
           "page=%u tok (%zu pages, %.2f MiB/page) pool=%.2f GiB\n",
           gpu_, max_slots, n_layers, max_len, tapid::KV_PAGE_SIZE,
           kv_free_pages_.size(), (double)kv_page_bytes_ / (1024.0 * 1024.0),
           (double)pool_bytes / (1024.0 * 1024.0 * 1024.0));
    return true;
}

// External filler (vLLM mode) opts in right after KvConfigure, before any
// alloc: the built-in allocator stands down for the whole session — kv_alloc
// stops popping/zeroing/tracking pages and kv_set_pages owns the page row
// end to end. Standalone callers (decode_smoke) never call this and keep the
// built-in allocator unchanged.
void DeviceAgent::KvSetFiller(bool filler)
{
    kv_filler_mode_ = filler;
    fprintf(stderr,
            "[gpu%u] kv filler mode %s — internal allocator stands down, "
            "page rows come from kv_set_pages\n",
            gpu_, filler ? "ON" : "OFF");
}

// Filler-mode tripwire: with the allocator standing down, nothing should
// ever mutate the free list after configure. This run was hit by the free
// list growing past its pool (garbage page ids at memset); if that stomper
// is still around, name it loud and early here instead of three steps later.
// Non-fatal: the list takes no part in filler allocations.
void DeviceAgent::KvFillerTripwire()
{
    const size_t size = kv_free_pages_.size();
    uint32_t bad = 0u, dup = 0u, sample[4] = {0u, 0u, 0u, 0u};
    std::vector<bool> seen(kv_total_pages_, false);
    for (uint32_t v : kv_free_pages_) {
        if (v >= kv_total_pages_) {
            if (bad < 4u) sample[bad++] = v;
            continue;
        }
        if (seen[v]) dup++;
        else seen[v] = true;
    }
    if (size != kv_total_pages_ || bad != 0u || dup != 0u) {
        fprintf(stderr,
                "[gpu%u] KV FILLER TRIPWIRE: free list invariant violated — "
                "size=%zu (total=%u) bad=%u dup=%u sample=%u,%u,%u,%u "
                "(the internal allocator is standing down; pages are NOT "
                "affected, but something is writing outside its objects)\n",
                gpu_, size, kv_total_pages_, bad, dup,
                sample[0], sample[1], sample[2], sample[3]);
    }
}

bool DeviceAgent::KvAllocSequence(uint32_t slot, uint32_t prompt_len,
                                  uint32_t max_new_tokens, uint64_t seq,
                                  std::string& error)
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
    // A previous release on this slot timed out waiting for the quiesce
    // handshake: the dead generation's kernels may still hold region/page
    // pointers, so the slot must not re-arm until the device acknowledges.
    // The pending FLAG — not a nonzero baseline; 0 is a valid baseline —
    // gates this. Give the ack the same grace the release did — a healthy
    // drain lands in milliseconds — then refuse rather than reuse. Acked
    // here means the release completes now: KvQuiesceFinish clears the gate
    // and returns the held pages before this alloc proceeds.
    if (kv_slot_quiesce_awaiting_[slot]) {
        cudaSetDevice(gpu_);
        if (!KvQuiesceFinish(slot, kv_slot_quiesce_baseline_[slot], error)) {
            error = "kv alloc: slot " + std::to_string(slot) +
                    " quiesce ack still outstanding from a timed-out "
                    "release — refusing to re-arm";
            return false;
        }
    }
    cudaSetDevice(gpu_);

    // Sticky-error probe: a CUDA error from an earlier async op surfaces on
    // the next synchronizing call and would blame an innocent memset. Read,
    // report and clear whatever is pending BEFORE touching anything.
    {
        const cudaError_t pending = cudaGetLastError();
        if (pending != cudaSuccess) {
            error = std::string("kv alloc: sticky CUDA error on entry: ") +
                    cudaGetErrorString(pending);
            return false;
        }
    }

    // Paged mode: allocate ceil((prompt_len + max_new_tokens) / page) pages.
    // The region cap narrows to the allocated token capacity, so the device's
    // pos < cap guard can never index a page the slot's row does not publish.
    const uint32_t pages_per_slot =
        (h_kv_cache_staging_->max_len + tapid::KV_PAGE_SIZE - 1u) /
        tapid::KV_PAGE_SIZE;
    const uint32_t tokens_needed = prompt_len + max_new_tokens;
    if (tokens_needed > h_kv_cache_staging_->max_len) {
        error = "kv alloc: prompt_len + max_new_tokens exceeds max_len";
        return false;
    }
    const uint32_t pages_needed =
        (tokens_needed + tapid::KV_PAGE_SIZE - 1u) / tapid::KV_PAGE_SIZE;
    // Review 1.4 lifecycle: the slot's HELD pages (its previous generation,
    // never returned at release — see KvReleaseSequence) are reused first;
    // only the shortfall comes off the free list. A surplus stays held and
    // stays tracked, so the next release returns it (see the capture before
    // the tracking-vector assign below).
    const uint32_t held = (uint32_t)kv_slot_internal_pages_[slot].size();
    const uint32_t from_free =
        (pages_needed > held) ? pages_needed - held : 0u;
    if (pages_needed > pages_per_slot || from_free > kv_free_pages_.size()) {
        error = "kv alloc: no free pages (a release path missed its pages — "
                "leak; check kv_audit())";
        return false;
    }
    uint32_t pages[tapid::MAX_SLOT_PAGES];
    uint32_t n_pages = 0u;
    if (kv_filler_mode_) {
        // External filler: the page table belongs to the caller. No internal
        // pop, no slot tracking, no page memset here — KvSetPages publishes the
        // page row and the cap it covers (zero-on-first-sight zeroes pages
        // new to the slot). The region rows below publish cap=0, so the
        // device maps no token rows until the filler's row lands.
        KvFillerTripwire();
    } else {
        for (uint32_t i = 0; i < held && n_pages < pages_needed; i++) {
            pages[n_pages++] = kv_slot_internal_pages_[slot][i];
        }
        // Fill the shortfall from the free list. This must be a while on
        // n_pages: a `for (i = 0; i < pages_needed - n_pages; i++)` bound
        // shrinks by one every iteration (both counters step together), so
        // only ceil(half the shortfall) was filled and the rest of pages[]
        // stayed uninitialized stack — garbage page ids at the memset
        // below, machine-dependent (whatever the dead frame left behind).
        while (n_pages < pages_needed) {
            pages[n_pages++] = kv_free_pages_.back();
            kv_free_pages_.pop_back();
        }
        // Surplus held pages stay held (this generation needed fewer pages
        // than the slot was keeping, e.g. a smaller budget reusing a slot
        // whose pages outlived a quiesce timeout). Capture them BEFORE the
        // assign below replaces the tracking vector: dropped here, they sit
        // on neither the free list nor any slot's tracking and leak from the
        // pool one shrunken generation at a time.
        std::vector<uint32_t> surplus;
        if (n_pages < held) {
            surplus.assign(kv_slot_internal_pages_[slot].begin() + n_pages,
                           kv_slot_internal_pages_[slot].end());
        }
        kv_slot_internal_pages_[slot].assign(pages, pages + n_pages);
        kv_slot_internal_pages_[slot].insert(
            kv_slot_internal_pages_[slot].end(), surplus.begin(), surplus.end());
    }

    // Zero ONLY what this generation will touch (design §1.3 item 5: fixed
    // state has
    // no pos mask to hide stale elements). Regions/pages are idle here: the
    // slot is not in use and the decode back edge has not fed this generation.
    // The
    // pre-paging code zeroed every slot's full max_len span (~hundreds of MiB
    // per admission); pages bring this down to the allocated span. Filler mode
    // skips this entirely: its pages arrive (zeroed) through KvSetPages.
    for (uint32_t i = 0; !kv_filler_mode_ && i < pages_needed; i++) {
        cudaError_t me_ = cudaMemset((char*)d_kv_pool_ +
                                         (size_t)pages[i] * kv_page_bytes_,
                                     0, kv_page_bytes_);
        if (me_ != cudaSuccess) {
            char ctx_[256];
            snprintf(ctx_, sizeof(ctx_),
                     "CUDA error: %s (kv_cache_mgr.cu:%d page memset: "
                     "slot=%u page_id=%u page_bytes=%llu pool=%p)",
                     cudaGetErrorString(me_), __LINE__, slot, pages[i],
                     (unsigned long long)kv_page_bytes_, d_kv_pool_);
            error = ctx_;
            return false;
        }
    }
    for (uint32_t l = 0; l < h_kv_cache_staging_->max_layers; l++) {
        const tapid::KvRegionDesc& d = h_kv_cache_staging_->regions[slot][l];
        if (d.base == nullptr ||
            d.kind != (uint32_t)tapid::KvRegionKind::FixedState) continue;
        KV_CUDA_CHECK(cudaMemset(d.base, 0,
                                 d.stride_elems *
                                     ((d.dtype == DType::BF16) ? 2u : 4u)),
                     error);
    }

    // gen++ on both paths: alloc and release each invalidate stale descriptors.
    // Filler mode publishes cap=0: the filler's KvSetPages owns the page row
    // and the cap it covers, and a zero cap guarantees the device maps no
    // token row through the (still unpublished) page table.
    const uint32_t paged_cap = kv_filler_mode_
        ? 0u
        : pages_needed * tapid::KV_PAGE_SIZE;
    uint32_t gen = 0u;
    for (uint32_t l = 0; l < h_kv_cache_staging_->max_layers; l++) {
        tapid::KvRegionDesc& d = h_kv_cache_staging_->regions[slot][l];
        d.in_use = 1u;
        d.gen   += 1u;
        gen = d.gen;
        if (d.kind == (uint32_t)tapid::KvRegionKind::PagedAppend) {
            d.len = 0u;
            d.cap = paged_cap;
        } else {
            d.len = 1u;
        }
    }
    // Sequence identity (review 1.4): bind the scheduler-issued 64-bit id and
    // publish the identity row FIRST — a row identity that raced the previous
    // release must resolve to nothing, never to the new regions.
    kv_slot_seq_[slot] = seq;
    h_kv_cache_staging_->slot_id[slot] = tapid::SlotIdentity{seq, gen, 1u};
    KV_CUDA_CHECK(cudaMemcpy(&d_kv_cache_->slot_id[slot],
                             &h_kv_cache_staging_->slot_id[slot],
                             sizeof(tapid::SlotIdentity),
                             cudaMemcpyHostToDevice), error);
    // Publish ORDER: page row BEFORE region row — the device must never see a
    // region (cap/in_use) covering page ids that are not yet published.
    // Filler mode publishes an all-zero row (cap=0 above maps none of it).
    memset(h_kv_cache_staging_->slot_pages[slot], 0,
           sizeof(h_kv_cache_staging_->slot_pages[slot]));
    if (!kv_filler_mode_) {
        memcpy(h_kv_cache_staging_->slot_pages[slot], pages,
               pages_needed * sizeof(uint32_t));
    }
    KV_CUDA_CHECK(cudaMemcpy(d_kv_cache_->slot_pages[slot],
                             h_kv_cache_staging_->slot_pages[slot],
                             sizeof(h_kv_cache_staging_->slot_pages[slot]),
                             cudaMemcpyHostToDevice), error);
    // Republish ONLY this slot's row: readers of other slots keep streaming the
    // live table, and this slot had in_use=0 (no device reader can hold a torn
    // descriptor for a region it never saw published).
    KV_CUDA_CHECK(cudaMemcpy(d_kv_cache_->regions[slot],
                             h_kv_cache_staging_->regions[slot],
                             sizeof(tapid::KvRegionDesc) *
                                 h_kv_cache_staging_->max_layers,
                             cudaMemcpyHostToDevice), error);

    // Arm the decode loop. The FIRST generated token arrives through the
    // prefill's own terminal [T,2] (the back edge credits its turn at the
    // seam), so the feed budget is max_new_tokens - 1; the back edge stops
    // on EOS or when the budget is spent.
    tapid::DecodeSlotState& st = h_decode_ctl_staging_->slot[slot];
    st.active    = 1u;
    st.remaining = (max_new_tokens > 0u) ? max_new_tokens - 1u : 0u;
    st.done      = 0u;
    st.pos       = prompt_len;    // next feed position = prompt length
    st.fed_steps  = 0u;
    // done_gen is DEVICE-OWNED (review 1.4): a monotonic mailbox sequence the
    // host mirror can never know. The DMA covers only the host-visible prefix
    // and stops short of it — copying the whole struct used to regress the
    // counter and let a previous generation's late publish fire a ghost feed.
    KV_CUDA_CHECK(cudaMemcpy(&d_decode_ctl_->slot[slot], &st,
                             offsetof(tapid::DecodeSlotState, done_gen),
                             cudaMemcpyHostToDevice), error);
    // Review 1.5: initialize the DEVICE-owned turn ledger (feeds/turn_wm
    // plus the composing gate — PR#201 finding 3 — the three device-only
    // words that follow done_gen),
    // the two words past done_gen) with a separate DMA. Safe only because
    // arming happens after the previous release's quiesce handshake
    // completed — no sweep or back edge can be writing those words then.
    // (done_token is gone with the daemon CTA: the back edge reads the
    // sample straight off the terminal block it is cleaning.)
    // feeds starts at ONE, not zero: this arming is itself an admission —
    // the prefill's own terminal ([T,2]) resolves and credits turn_wm
    // exactly like a decode step's. With feeds=0 the ledger reads drained
    // while the prefill or the first fed step is still in flight (turn_wm
    // runs one ahead: feeds=15/turn_wm=16 after a normal EOS run), and a
    // release racing that step's sweep would see a quiescence that has not
    // happened. The back edge's own per-feed increments stack on top.
    const uint32_t ledger_init[3] = {1u, 0u, 0u};
    KV_CUDA_CHECK(cudaMemcpy(&d_decode_ctl_->slot[slot].feeds, ledger_init,
                             sizeof(ledger_init), cudaMemcpyHostToDevice),
                  error);
    return true;
}

// Shared tail of the release quiesce handshake. Polls slot_quiesced_gen
// against `baseline` for the same grace the release gives; on ack the dead
// generation is proven quiescent — clear the pending gate and return the
// slot's held pages. On timeout the gate goes UP (flag + baseline; the flag
// rather than a nonzero baseline because 0 is a valid baseline — the mailbox
// starts at zero), pages stay held, and the release reports failure. Both
// the first attempt and a later retry/alloc recheck come through here, so
// a timed-out release can always be finished but never reported done
// without the device's ack.
bool DeviceAgent::KvQuiesceFinish(uint32_t slot, uint32_t baseline,
                                  std::string& error)
{
    static constexpr int kQuiesceWaitMs = 2000;
    for (int i = 0; i < kQuiesceWaitMs; i++) {
        uint32_t q_now = 0u;
        KV_CUDA_CHECK(cudaMemcpy(&q_now,
                                 &d_decode_ctl_->slot_quiesced_gen[slot],
                                 sizeof(uint32_t), cudaMemcpyDeviceToHost),
                      error);
        if (q_now != baseline) {
            kv_slot_quiesce_awaiting_[slot] = false;
            const size_t returned = kv_slot_internal_pages_[slot].size();
            kv_free_pages_.insert(kv_free_pages_.end(),
                                  kv_slot_internal_pages_[slot].begin(),
                                  kv_slot_internal_pages_[slot].end());
            kv_slot_internal_pages_[slot].clear();
            fprintf(stderr,
                    "[gpu%u] kv release: slot %u quiesced by device, %zu "
                    "page(s) returned\n",
                    gpu_, slot, returned);
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    kv_slot_quiesce_awaiting_[slot] = true;
    kv_slot_quiesce_baseline_[slot] = baseline;
    fprintf(stderr,
            "[gpu%u] kv release: slot %u quiesce ack NOT received within "
            "%d ms — %zu page(s) stay held (see kv_audit), slot gated "
            "against re-arm\n",
            gpu_, slot, kQuiesceWaitMs, kv_slot_internal_pages_[slot].size());
    error = "kv release: slot " + std::to_string(slot) +
            " quiesce ack not received within " +
            std::to_string(kQuiesceWaitMs) + " ms — release pending, "
            "pages held, re-arm refused until the device acknowledges";
    return false;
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
    // Idempotent no-op for an idle slot (never allocated, or cleanly
    // released). A slot whose earlier release TIMED OUT also has
    // kv_slot_seq_ == 0 — that attempt cleared the identity before waiting —
    // but it still owes the quiesce handshake and holds its pages. The
    // pending flag distinguishes the two: a retry finishes the handshake
    // (acking completes the release, pages return) instead of taking this
    // success return, which would let an external allocator recycle pages
    // a ghost step may still reference.
    if (kv_slot_seq_[slot] == 0u) {
        if (!kv_slot_quiesce_awaiting_[slot]) return true;
        cudaSetDevice(gpu_);
        return KvQuiesceFinish(slot, kv_slot_quiesce_baseline_[slot], error);
    }
    cudaSetDevice(gpu_);

    // Quiesce-handshake baseline (review 1.4 Part 2). Read BEFORE the identity
    // row is invalidated: while in_use==1 the sweep never publishes
    // quiescence, so any mailbox change observed after this point is the ack
    // for THIS release (the ledger is cumulative, so a late ack owed to an
    // earlier timed-out release is an equally valid quiesce confirmation).
    uint32_t q_baseline = 0u;
    KV_CUDA_CHECK(cudaMemcpy(&q_baseline,
                             &d_decode_ctl_->slot_quiesced_gen[slot],
                             sizeof(uint32_t), cudaMemcpyDeviceToHost), error);

    // Identity FIRST (review 1.4): invalidate the seq → slot mapping before
    // anything else, so a row identity in flight resolves to nothing instead
    // of binding against the (still-present) regions. gen bumps alongside.
    h_kv_cache_staging_->slot_id[slot].in_use = 0u;
    h_kv_cache_staging_->slot_id[slot].gen   += 1u;
    kv_slot_seq_[slot] = 0u;
    KV_CUDA_CHECK(cudaMemcpy(&d_kv_cache_->slot_id[slot],
                             &h_kv_cache_staging_->slot_id[slot],
                             sizeof(tapid::SlotIdentity),
                             cudaMemcpyHostToDevice), error);

    // Region row next (in_use=0 stops new device reads at the step boundary).
    // Paged cap resets to 0, so a double release has nothing left to return
    // (idempotent).
    for (uint32_t l = 0; l < h_kv_cache_staging_->max_layers; l++) {
        tapid::KvRegionDesc& d = h_kv_cache_staging_->regions[slot][l];
        d.in_use = 0u;   // the back edge's cancel probe sees this at the step boundary
        d.gen    = h_kv_cache_staging_->slot_id[slot].gen;
        if (d.kind == (uint32_t)tapid::KvRegionKind::PagedAppend) {
            d.cap = 0u;
        }
    }
    // Row-copy (not whole-table): concurrent readers of other slots must not
    // observe a torn table. The in_use=0 word within the row is 4-byte aligned
    // — the store the back edge polls is atomic in practice even mid-copy.
    KV_CUDA_CHECK(cudaMemcpy(d_kv_cache_->regions[slot],
                             h_kv_cache_staging_->regions[slot],
                             sizeof(tapid::KvRegionDesc) *
                                 h_kv_cache_staging_->max_layers,
                             cudaMemcpyHostToDevice), error);

    // Review 1.4 lifecycle: the slot's pages stay HELD (not returned to the
    // free list) until the device-confirmed quiesce handshake below. An async
    // ghost step from the released generation may still hold region pointers;
    // if its pages went back and another sequence allocated them, that step
    // would write cross-sequence KV pollution. Holding keeps reuse within the
    // same slot, where a stale write can only touch the dead generation's own
    // state — and the handshake's return happens only after the device proves
    // no such step can still be in flight.
    // (External filler pages were never ours; nothing to hold or return.)

    // Cancel the decode feed: host-owned words only — the DMA must not touch
    // the device-owned mailbox counter (see the DecodeSlotState ownership
    // note in kv_cache_types.cuh).
    h_decode_ctl_staging_->slot[slot].active = 0u;
    h_decode_ctl_staging_->slot[slot].done   = 1u;
    KV_CUDA_CHECK(cudaMemcpy(&d_decode_ctl_->slot[slot].active,
                             &h_decode_ctl_staging_->slot[slot].active,
                             sizeof(uint32_t), cudaMemcpyHostToDevice), error);
    KV_CUDA_CHECK(cudaMemcpy(&d_decode_ctl_->slot[slot].done,
                             &h_decode_ctl_staging_->slot[slot].done,
                             sizeof(uint32_t), cudaMemcpyHostToDevice), error);

    // Review 1.4 Part 2 — quiesce handshake. The release is not "done" until
    // the DEVICE confirms the slot quiesced: the quiesce sweep (review 1.5:
    // JobIssuer poll loop + back edge, no daemon CTA) bumps
    // slot_quiesced_gen[slot] once the turn ledger (feeds - turn_wm drained)
    // proves every issued step's terminal publish has landed AND no back-edge
    // composer still holds the slot's composing mark (PR#201 finding 3 — the
    // mark covers the drain-to-next-feed window the ledger alone cannot), i.e.
    // no kernel can still be reading or writing the slot's pages and none is
    // on its way to being admitted. KvQuiesceFinish polls
    // the mailbox, returns the held pages on ack, and on timeout gates the
    // slot against re-arm with pages held (the safe direction — a ghost step
    // can only pollute its own dead generation; a filler-mode ghost step
    // would otherwise write into pages the external allocator has already
    // reused elsewhere). The baseline was read BEFORE the identity row was
    // invalidated, so any mailbox change observed now is the ack for THIS
    // release (the ledger is cumulative — a late ack owed to an earlier
    // timed-out release is an equally valid quiesce confirmation).
    if (!KvQuiesceFinish(slot, q_baseline, error)) return false;
    return true;
}

// External page-table filler (filler mode). Replaces the slot's page row
// with caller-supplied page ids and republishes. Safe mid-generation: the
// device only maps positions pos < cap through the row, and a step's page
// appends change only the row's tail — old entries keep their bytes.
bool DeviceAgent::KvSetPages(uint32_t slot, const uint32_t* page_ids,
                             uint32_t n_pages, std::string& error)
{
    if (h_kv_cache_staging_ == nullptr || d_kv_cache_ == nullptr) {
        error = "kv cache tables not allocated (DeviceMemAlloc missing?)";
        return false;
    }
    if (h_kv_cache_staging_->configured == 0u) {
        error = "kv set_pages: not configured";
        return false;
    }
    if (slot >= h_kv_cache_staging_->max_slots) {
        error = "kv set_pages: slot out of range";
        return false;
    }
    if (page_ids == nullptr || n_pages == 0u || n_pages > tapid::MAX_SLOT_PAGES) {
        error = "kv set_pages: bad page list";
        return false;
    }
    for (uint32_t i = 0; i < n_pages; i++) {
        if (page_ids[i] >= kv_total_pages_) {
            error = "kv set_pages: page id out of range";
            return false;
        }
    }
    cudaSetDevice(gpu_);

    // Zero-on-first-sight: an external allocator may hand back freed pages
    // carrying another sequence's stale content.
    // A page already in the slot's previous row keeps its bytes; every other
    // page in the new list is zeroed. Linear scan — rows are ≤ MAX_SLOT_PAGES
    // and the call happens only on admission/append, never per token.
    const tapid::KvRegionDesc* paged0 = nullptr;
    for (uint32_t l = 0; l < h_kv_cache_staging_->max_layers; l++) {
        const tapid::KvRegionDesc& d = h_kv_cache_staging_->regions[slot][l];
        if (d.kind == (uint32_t)tapid::KvRegionKind::PagedAppend) { paged0 = &d; break; }
    }
    const uint32_t prev_pages =
        (paged0 != nullptr) ? paged0->cap / tapid::KV_PAGE_SIZE : 0u;
    for (uint32_t i = 0; i < n_pages; i++) {
        const uint32_t id = page_ids[i];
        bool known = false;
        for (uint32_t j = 0; j < prev_pages && !known; j++) {
            known = (h_kv_cache_staging_->slot_pages[slot][j] == id);
        }
        if (!known) {
            KV_CUDA_CHECK(cudaMemset((char*)d_kv_pool_ +
                                         (size_t)id * kv_page_bytes_,
                                     0, kv_page_bytes_), error);
        }
    }

    // An external filler takes the slot over: give the internal allocator's
    // pages back so the free list never leaks them.
    kv_free_pages_.insert(kv_free_pages_.end(),
                          kv_slot_internal_pages_[slot].begin(),
                          kv_slot_internal_pages_[slot].end());
    kv_slot_internal_pages_[slot].clear();

    // Publish ORDER: page row BEFORE region row (cap grows only after the
    // pages it covers are visible).
    memset(h_kv_cache_staging_->slot_pages[slot], 0,
           sizeof(h_kv_cache_staging_->slot_pages[slot]));
    memcpy(h_kv_cache_staging_->slot_pages[slot], page_ids,
           n_pages * sizeof(uint32_t));
    KV_CUDA_CHECK(cudaMemcpy(d_kv_cache_->slot_pages[slot],
                             h_kv_cache_staging_->slot_pages[slot],
                             sizeof(h_kv_cache_staging_->slot_pages[slot]),
                             cudaMemcpyHostToDevice), error);
    if (paged0 != nullptr) {
        const uint32_t paged_cap = n_pages * tapid::KV_PAGE_SIZE;
        for (uint32_t l = 0; l < h_kv_cache_staging_->max_layers; l++) {
            tapid::KvRegionDesc& d = h_kv_cache_staging_->regions[slot][l];
            if (d.kind == (uint32_t)tapid::KvRegionKind::PagedAppend) d.cap = paged_cap;
        }
        KV_CUDA_CHECK(cudaMemcpy(d_kv_cache_->regions[slot],
                                 h_kv_cache_staging_->regions[slot],
                                 sizeof(tapid::KvRegionDesc) *
                                     h_kv_cache_staging_->max_layers,
                                 cudaMemcpyHostToDevice), error);
    }
    return true;
}

// Review 1.4: TokenId.seq_id source for host-fed terminal rows. A request_id
// that names an ARMED slot maps to that slot's 64-bit sequence identity —
// the prefill rows of a decode sequence carry the same id the decode back
// edge's fed rows carry, so the whole generation binds as one sequence. Anything else
// (unarmed slot ids, arbitrary client keys) passes through unchanged.
// Keying on the core-owned arm state, not on caller discipline: an unarmed
// id never maps, and a foreign request_id colliding with an armed slot gets
// exactly the binding it would have written under the old seq==slot scheme.
uint64_t DeviceAgent::ResolveSeqId(uint64_t request_id) const
{
    if (h_kv_cache_staging_ == nullptr ||
        h_kv_cache_staging_->configured == 0u ||
        request_id >= (uint64_t)tapid::MAX_DECODE_SLOTS) {
        return request_id;
    }
    const uint64_t seq = kv_slot_seq_[request_id];
    return (seq != 0u) ? seq : request_id;
}

// Review 1.6-b: reverse of ResolveSeqId for the drain demux — a back-edge-fed
// batch block's rows arrive under the batch-namespace request_id, so the
// host re-keys each row's result under the slot its sequence identity is
// bound to. Linear scan over the (tiny) arm table; a released or foreign
// identity resolves to nothing and the row is dropped by the caller.
int DeviceAgent::SlotForSeqId(uint64_t seq_id) const
{
    if (seq_id == 0u || h_kv_cache_staging_ == nullptr ||
        h_kv_cache_staging_->configured == 0u) {
        return -1;
    }
    for (uint32_t s = 0; s < (uint32_t)tapid::MAX_DECODE_SLOTS; s++) {
        if (kv_slot_seq_[s] == seq_id) return (int)s;
    }
    return -1;
}

// PR#201 review finding 6: direct-path results are stored under the caller's
// request_id, which for decode is the SLOT id — a key every new generation
// of that slot fetches by. The block's sidecar identity binds to the key iff
// it names the slot's CURRENT arming, or it is the pass-through stamping of
// an unarmed slot (a non-decode request under a small key carries the key
// itself as its sequence identity; ResolveSeqId passed it through). Anything
// else — a canceled or released generation's late output — binds to nothing
// and must not enter the queue the next generation will drain. Uncheckable
// shapes keep the old behavior: no identity table (kv not configured), a key
// outside the slot range, or an unstamped block (no sidecar arena).
bool DeviceAgent::ResultBindsToKey(uint64_t key, uint64_t row_seq) const
{
    if (h_kv_cache_staging_ == nullptr ||
        h_kv_cache_staging_->configured == 0u ||
        key >= (uint64_t)tapid::MAX_DECODE_SLOTS || row_seq == 0u) {
        return true;
    }
    const uint64_t live = kv_slot_seq_[key];
    return row_seq == live || (row_seq == key && live == 0u);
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
             "[gpu%u] kv audit: configured=%u slots=%u layers=%u max_len=%u "
             "page=%u n_paged=%u\n",
             gpu_, st.configured, st.max_slots, st.max_layers, st.max_len,
             st.page_size, st.n_paged_layers);
    out += line;
    if (st.configured == 0u) return true;
    // Quiesce mailbox (review 1.4 Part 2): the device's ack counter per slot.
    // A slot holding pages with a stalled counter is a release whose
    // handshake has not (yet) completed — exactly what an audit should show.
    uint32_t q_gen[tapid::MAX_DECODE_SLOTS];
    uint32_t r_gen[tapid::MAX_DECODE_SLOTS];
    KV_CUDA_CHECK(cudaMemcpy(q_gen, d_decode_ctl_->slot_quiesced_gen,
                             sizeof(q_gen), cudaMemcpyDeviceToHost), err);
    if (err.empty()) {
        KV_CUDA_CHECK(cudaMemcpy(r_gen, d_decode_ctl_->reported_gen,
                                 sizeof(r_gen), cudaMemcpyDeviceToHost), err);
    }
    if (!err.empty()) {
        out = "kv audit: " + err + "\n";
        return false;
    }
    for (uint32_t s = 0; s < st.max_slots; s++) {
        // Review 1.4: the slot's sequence identity — audit shows the 64-bit
        // id and whether the identity gen still matches the regions' gens
        // (a mismatch means a binding raced the release/realloc).
        // Review 1.5: the turn ledger. outstanding = feeds - turn_wm
        // > 0 means a step is admitted or in flight — a slot holding pages
        // with a DRAINED ledger and a stalled quiesced_gen points at the
        // gen-dedup gate; outstanding > 0 points at a turn that never
        // landed.
        uint32_t ledger[3] = {0u, 0u, 0u};
        KV_CUDA_CHECK(cudaMemcpy(ledger, &d_decode_ctl_->slot[s].feeds,
                                 sizeof(ledger), cudaMemcpyDeviceToHost), err);
        if (!err.empty()) {
            out = "kv audit: " + err + "\n";
            return false;
        }
        // A set pending gate marks a slot whose last release timed out:
        // pages stay held and re-arm is refused until quiesced_gen moves
        // past the recorded baseline (the audit is where a stuck gate shows).
        // A non-zero composing count with a drained ledger is a composer
        // still composing (PR#201 finding 3) — also where a LOST mark (a
        // path that forgot to drop) shows.
        snprintf(line, sizeof(line),
                 "  slot=%u seq=%llu id_gen=%u held_pages=%zu quiesced_gen=%u "
                 "feeds=%u turn_wm=%u composing=%u rgen=%u quiesce_pending=%u\n",
                 s, (unsigned long long)st.slot_id[s].seq_id,
                 st.slot_id[s].gen, kv_slot_internal_pages_[s].size(),
                 q_gen[s], ledger[0], ledger[1], ledger[2], r_gen[s],
                 kv_slot_quiesce_awaiting_[s] ? 1u : 0u);
        out += line;
        for (uint32_t l = 0; l < st.max_layers; l++) {
            const tapid::KvRegionDesc& d = st.regions[s][l];
            snprintf(line, sizeof(line),
                     "  slot=%u layer=%2u kind=%s len=%u cap=%u in_use=%u gen=%u base=%p\n",
                     s, l,
                     (d.kind == (uint32_t)tapid::KvRegionKind::PagedAppend) ? "paged" : "fixed",
                     d.len, d.cap, d.in_use, d.gen, d.base);
            out += line;
        }
    }
    return true;
}
