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
                // inside a wide page comes from page_row (see KvFaTokenPtr).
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
    if (pool_bytes > d_kv_pool_bytes_) {
        if (d_kv_pool_ != nullptr) cudaFree(d_kv_pool_);
        KV_CUDA_CHECK(cudaMalloc(&d_kv_pool_, pool_bytes), error);
        d_kv_pool_bytes_ = pool_bytes;
    }
    KV_CUDA_CHECK(cudaMemset(d_kv_pool_, 0, pool_bytes), error);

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
        for (uint32_t s = 0; s < tapid::MAX_DECODE_SLOTS; s++)
            kv_slot_internal_pages_[s].clear();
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
    // only the shortfall comes off the free list. A surplus stays held.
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
    for (uint32_t i = 0; i < held && n_pages < pages_needed; i++) {
        pages[n_pages++] = kv_slot_internal_pages_[slot][i];
    }
    for (uint32_t i = 0; i < pages_needed - n_pages; i++) {
        pages[n_pages++] = kv_free_pages_.back();
        kv_free_pages_.pop_back();
    }
    kv_slot_internal_pages_[slot].assign(pages, pages + n_pages);

    // Zero ONLY what this generation will touch (design §1.3 item 5: fixed
    // state has
    // no pos mask to hide stale elements). Regions/pages are idle here: the
    // slot is not in use and the daemon has not fed this generation. The
    // pre-paging code zeroed every slot's full max_len span (~hundreds of MiB
    // per admission); pages bring this down to the allocated span.
    for (uint32_t i = 0; i < pages_needed; i++) {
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
    const uint32_t paged_cap = pages_needed * tapid::KV_PAGE_SIZE;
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
    memset(h_kv_cache_staging_->slot_pages[slot], 0,
           sizeof(h_kv_cache_staging_->slot_pages[slot]));
    memcpy(h_kv_cache_staging_->slot_pages[slot], pages,
           pages_needed * sizeof(uint32_t));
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
    // Review 1.5: zero the DEVICE-owned turn ledger (feeds/turn_wm, the two
    // words past done_gen) with a separate DMA. Safe only because arming
    // happens after the previous release's quiesce handshake completed — no
    // sweep or back edge can be writing those words then. (done_token is
    // gone with the daemon CTA: the back edge reads the sample straight off
    // the terminal block it is cleaning.)
    const uint32_t ledger_zero[2] = {0u, 0u};
    KV_CUDA_CHECK(cudaMemcpy(&d_decode_ctl_->slot[slot].feeds, ledger_zero,
                             sizeof(ledger_zero), cudaMemcpyHostToDevice),
                  error);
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
    // Idempotent no-op: an idle slot (never allocated, or already released)
    // has nothing to invalidate and nothing to reclaim.
    if (kv_slot_seq_[slot] == 0u) return true;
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
        d.in_use = 0u;   // daemon's cancel probe sees this at the step boundary
        d.gen    = h_kv_cache_staging_->slot_id[slot].gen;
        if (d.kind == (uint32_t)tapid::KvRegionKind::PagedAppend) {
            d.cap = 0u;
        }
    }
    // Row-copy (not whole-table): concurrent readers of other slots must not
    // observe a torn table. The in_use=0 word within the row is 4-byte aligned
    // — the store the daemon polls is atomic in practice even mid-copy.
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
    // state — and the handshake's return happens only after the daemon proves
    // no such step can still be in flight.
    // (External filler pages were never ours; nothing to hold or return.)

    // Cancel the daemon feed: host-owned words only — the DMA must not touch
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
    // proves every issued step's terminal publish has landed, i.e. no kernel
    // can still be reading or writing the slot's pages. Only then do the held
    // pages return to the free list; on timeout they stay held (the safe
    // direction — a ghost step can only pollute its own dead generation) and
    // kv_audit shows them.
    static constexpr int kQuiesceWaitMs = 2000;
    bool quiesced = false;
    // Probe: sweep pass counter at wait-entry vs timeout. A growing count
    // means the JobIssuer loop IS iterating during the wait (→ a stale-gate
    // problem); a frozen count means the loop stopped (→ the sweep is dead,
    // nothing can ack).
    uint32_t sweep0 = 0u;
    cudaMemcpy(&sweep0, &d_decode_ctl_->sweep_iters, sizeof(sweep0),
               cudaMemcpyDeviceToHost);
    for (int i = 0; i < kQuiesceWaitMs; i++) {
        uint32_t q_now = 0u;
        KV_CUDA_CHECK(cudaMemcpy(&q_now, &d_decode_ctl_->slot_quiesced_gen[slot],
                                 sizeof(uint32_t), cudaMemcpyDeviceToHost),
                      error);
        if (q_now != q_baseline) {
            quiesced = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (quiesced) {
        const size_t returned = kv_slot_internal_pages_[slot].size();
        kv_free_pages_.insert(kv_free_pages_.end(),
                              kv_slot_internal_pages_[slot].begin(),
                              kv_slot_internal_pages_[slot].end());
        kv_slot_internal_pages_[slot].clear();
        fprintf(stderr,
                "[gpu%u] kv release: slot %u quiesced by device, %zu page(s) "
                "returned\n",
                gpu_, slot, returned);
    } else {
        // Review 1.5 probe: dump the sweep's gates at timeout — which one
        // blocked? outstanding = feeds - turn_wm > 0 → a turn never landed;
        // rgen == id_gen → the gen-dedup already consumed this generation's
        // ack; sweep_iters frozen → the sweep is not running at all;
        // dbg_inuse/dbg_igen are the DEVICE's own view of the gates (vs the
        // host staging's), and the d_config pointers reconcile which struct
        // the device actually reads.
        uint32_t ledger[2] = {0u, 0u};
        uint32_t rgen = 0u;
        uint32_t qnow = q_baseline;
        uint32_t en = 0u;
        uint32_t sweep_iters = 0u;
        uint32_t dbg_inuse = 0u;
        uint32_t dbg_igen = 0u;
        uint32_t dev_inuse = 0u;
        uint32_t dev_gen = 0u;
        cudaMemcpy(&ledger, &d_decode_ctl_->slot[slot].feeds, sizeof(ledger),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(&rgen, &d_decode_ctl_->reported_gen[slot], sizeof(rgen),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(&qnow, &d_decode_ctl_->slot_quiesced_gen[slot],
                   sizeof(qnow), cudaMemcpyDeviceToHost);
        cudaMemcpy(&en, &d_decode_ctl_->enabled, sizeof(en),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(&sweep_iters, &d_decode_ctl_->sweep_iters,
                   sizeof(sweep_iters), cudaMemcpyDeviceToHost);
        cudaMemcpy(&dbg_inuse, &d_decode_ctl_->dbg_inuse[slot],
                   sizeof(dbg_inuse), cudaMemcpyDeviceToHost);
        cudaMemcpy(&dbg_igen, &d_decode_ctl_->dbg_igen[slot],
                   sizeof(dbg_igen), cudaMemcpyDeviceToHost);
        cudaMemcpy(&dev_inuse, &d_kv_cache_->regions[slot][0].in_use,
                   sizeof(dev_inuse), cudaMemcpyDeviceToHost);
        cudaMemcpy(&dev_gen, &d_kv_cache_->slot_id[slot].gen,
                   sizeof(dev_gen), cudaMemcpyDeviceToHost);
        // Probe round 4: where did the JobIssuer's thread 0 stop? dbg_phase is
        // its last body checkpoint (20 claim / 30..37 issue / 38..39 cleanup /
        // 40 loop bottom); dbg_got_source is the last claim result. stop_word
        // != 0 means ShouldRun() went false — the loop exited legitimately and
        // nothing device-side can ack anymore.
        uint32_t dbg_phase_job = 0u;
        uint32_t dbg_phase_clean = 0u;
        uint32_t dbg_got_source = 0u;
        uint32_t stop_word = 0u;
        cudaMemcpy(&dbg_phase_job, &d_decode_ctl_->dbg_phase_job,
                   sizeof(dbg_phase_job), cudaMemcpyDeviceToHost);
        cudaMemcpy(&dbg_phase_clean, &d_decode_ctl_->dbg_phase_clean,
                   sizeof(dbg_phase_clean), cudaMemcpyDeviceToHost);
        cudaMemcpy(&dbg_got_source, &d_decode_ctl_->dbg_got_source,
                   sizeof(dbg_got_source), cudaMemcpyDeviceToHost);
        if (d_stop_word_ != nullptr) {
            cudaMemcpy(&stop_word, d_stop_word_, sizeof(stop_word),
                       cudaMemcpyDeviceToHost);
        }
        DeviceConfig cfg_view{};
        const cudaError_t cfg_st =
            cudaMemcpyFromSymbol(&cfg_view, d_config, sizeof(DeviceConfig));
        fprintf(stderr,
                "[gpu%u] kv release: slot %u quiesce ack NOT received within "
                "%d ms — %zu page(s) stay held (see kv_audit)\n"
                "  [feeds=%u turn_wm=%u rgen=%u id_gen=%u mailbox=%u "
                "baseline=%u enabled=%u]\n"
                "  [sweep_iters=%u (wait window +%u) dbg_inuse=%u dbg_igen=%u "
                "dev_inuse=%u dev_gen=%u cfg_ok=%d "
                "cfg_ctl=%s cfg_kv=%s]\n"
                "  [dbg_phase_job=%u dbg_phase_clean=%u dbg_got_source=%u stop_word=%u]\n",
                gpu_, slot, kQuiesceWaitMs, kv_slot_internal_pages_[slot].size(),
                ledger[0], ledger[1], rgen, h_kv_cache_staging_->slot_id[slot].gen,
                qnow, q_baseline, en,
                sweep_iters, sweep_iters - sweep0, dbg_inuse, dbg_igen, dev_inuse, dev_gen,
                (int)(cfg_st == cudaSuccess),
                (cfg_st == cudaSuccess && cfg_view.decode_ctl == d_decode_ctl_)
                    ? "match" : "MISMATCH",
                (cfg_st == cudaSuccess && cfg_view.kv_cache == d_kv_cache_)
                    ? "match" : "MISMATCH",
                dbg_phase_job, dbg_phase_clean, dbg_got_source, stop_word);
    }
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
    const tapid::KvRegionDesc* fa0 = nullptr;
    for (uint32_t l = 0; l < h_kv_cache_staging_->max_layers; l++) {
        const tapid::KvRegionDesc& d = h_kv_cache_staging_->regions[slot][l];
        if (d.kind == (uint32_t)tapid::KvRegionKind::PagedAppend) { fa0 = &d; break; }
    }
    const uint32_t prev_pages =
        (fa0 != nullptr) ? fa0->cap / tapid::KV_PAGE_SIZE : 0u;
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
    if (fa0 != nullptr) {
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
// the prefill rows of a decode sequence carry the same id the daemon's fed
// rows carry, so the whole generation binds as one sequence. Anything else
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

// Review 1.6-b: reverse of ResolveSeqId for the drain demux — a daemon-fed
// BATCH block's rows arrive under the batch-namespace request_id, so the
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
             "page=%u n_fa=%u\n",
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
        // Review 1.5 probe: the turn ledger. outstanding = feeds - turn_wm
        // > 0 means a step is admitted or in flight — a slot holding pages
        // with a DRAINED ledger and a stalled quiesced_gen points at the
        // gen-dedup gate; outstanding > 0 points at a turn that never
        // landed.
        uint32_t ledger[2] = {0u, 0u};
        KV_CUDA_CHECK(cudaMemcpy(ledger, &d_decode_ctl_->slot[s].feeds,
                                 sizeof(ledger), cudaMemcpyDeviceToHost), err);
        if (!err.empty()) {
            out = "kv audit: " + err + "\n";
            return false;
        }
        snprintf(line, sizeof(line),
                 "  slot=%u seq=%llu id_gen=%u held_pages=%zu quiesced_gen=%u "
                 "feeds=%u turn_wm=%u rgen=%u\n",
                 s, (unsigned long long)st.slot_id[s].seq_id,
                 st.slot_id[s].gen, kv_slot_internal_pages_[s].size(),
                 q_gen[s], ledger[0], ledger[1], r_gen[s]);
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
