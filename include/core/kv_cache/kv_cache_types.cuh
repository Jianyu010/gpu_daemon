#ifndef TAPID_KV_CACHE_TYPES_CUH
#define TAPID_KV_CACHE_TYPES_CUH

// Core kv_cache_mgr (issue #190 decode design §3.1): the state-semantic home for
// per-sequence model state that does not belong in the DenseWeight weight
// channel. One descriptor per (slot, layer) is published to the device through
// the same control-plane shape as the DenseWeight table: a stable DeviceConfig
// pointer to an HBM table whose contents the host (re)publishes by DMA.
//
// Two access modes share one table (issue #190 review 1.2 — these are the
// ONLY state concepts core knows; sizes, dtypes and layer mapping are
// configure-time parameters supplied by the model spec):
//   PagedAppend — token rows appended through a per-slot page table; reads
//              are pos-masked and never depend on len (len is host-maintained
//              bookkeeping for audit/evolution).
//   FixedState — one fixed-size in-place-overwrite block per region; zeroed
//              at AllocSequence because there is no pos mask to hide stale
//              elements.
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
// Paged-append mode (issue #190 §3.1 evolution): paged regions draw rows from
// a page pool; one wide page holds KV_PAGE_SIZE tokens of EVERY paged layer.
// One page-id list is shared per slot (a sequence is one sequence across
// layers); fixed-state regions stay contiguous overwrite blocks. The page
// table is the TAPID-owned device contract: the host fills slot_pages[slot] —
// from the built-in allocator (standalone mode) or from an external page
// allocator (filler mode) — through the same publish-per-row DMA path as the
// region descriptors. The page size and the page-table depth are core
// envelope constants; a filler aligning its allocation granularity to
// KV_PAGE_SIZE pays no fragmentation.
// ---------------------------------------------------------------------------
inline constexpr uint32_t KV_PAGE_SIZE = 16u;
// Per-slot page-table depth: 1024 pages = 16384 tokens @ 16/page. The
// original envelope was 512 pages (8192 tokens) over a 2048-token default
// max_len; the in10240 prefill benchmark needs the prompt itself to fit,
// so the table doubled (KvCacheState.slot_pages grows 32 KiB -> 64 KiB).
inline constexpr uint32_t MAX_SLOT_PAGES = 1024u;

// Storage width of a region's dtype (2 bytes for the 16-bit kind, 4 for 32-bit).
__host__ __device__ inline constexpr uint32_t elem_size_bytes(DType dt) {
    return (dt == DType::BF16) ? 2u : 4u;
}

// Layer-kind codes passed host→host through the pyshim (core stays
// model-agnostic; the model adapter computes the per-layer kind).
inline constexpr uint32_t KV_KIND_PAGED_APPEND = 0u;
inline constexpr uint32_t KV_KIND_FIXED_STATE  = 1u;

enum class KvRegionKind : uint32_t { PagedAppend = 0, FixedState = 1 };

struct KvRegionDesc {
    void*    base;          // PagedAppend: page-pool base (shared by all
                            //   paged rows); FixedState: region base (HBM)
    uint32_t len;           // PagedAppend: committed tokens (bookkeeping);
                            //   FixedState: 1
    uint32_t cap;           // PagedAppend: published token capacity (built-in
                            //   allocator: the whole budget from alloc; filler:
                            //   grows with each set_pages; device reads
                            //   only pages < ceil(pos/page_size) published in
                            //   slot_pages); FixedState: 1
    uint32_t in_use;        // AllocSequence sets, ReleaseSequence clears
    uint32_t page_row;      // PagedAppend: this layer's ordinal among paged
                            //   layers (the per-layer offset inside a wide
                            //   page); FixedState: 0
    uint64_t stride_elems;  // PagedAppend: elems per token; FixedState:
                            //   whole-block elems
    DType    dtype;         // storage width (configure-time parameter)
    uint32_t kind;          // KvRegionKind
    uint32_t gen;           // bumped on Alloc and on Release (stale-desc guard)
};

// Device-visible descriptor table. The pointer lives in DeviceConfig (uploaded
// at launch, stable for the kernel's lifetime); the CONTENTS are republished by
// the host on Configure/Alloc/Release — readers always go through the pointer,
// never a constant-memory snapshot.
// ---------------------------------------------------------------------------
// Per-slot sequence identity (issue #190 review 1.4). The client-facing
// handle (request_id / pyshim "slot") is the slot index; the SEQUENCE
// identity is a host-assigned 64-bit unique id that rides TokenId and is
// resolved to (slot, gen) through this device-visible table. A sequence
// released and a slot reused can therefore never be confused, and device
// code never inspects an id's VALUE to decide decode-vs-not.
// ---------------------------------------------------------------------------
struct SlotIdentity {
    uint64_t seq_id;   // 0 = slot unbound; monotonic host counter otherwise
    uint32_t gen;      // mirrors the slot's region gens (bumped on alloc/release)
    uint32_t in_use;   // 1 between alloc and release
};

struct KvCacheState {
    uint32_t max_slots;
    uint32_t max_layers;
    uint32_t max_len;
    uint32_t configured;
    uint32_t page_size;     // tokens per page (KV_PAGE_SIZE at Configure)
    uint32_t n_paged_layers;   // paged-layer count (wide-page layer span)
    uint32_t pad0;
    uint32_t pad1;
    // Sequence identity map (review 1.4): seq_id → (slot, gen). Published by
    // the host BEFORE the slot's region rows on alloc, and invalidated
    // (in_use=0, gen bump) FIRST on release — a binding resolved from a row
    // that raced the release fails the gen match and drops.
    SlotIdentity slot_id[MAX_DECODE_SLOTS];
    KvRegionDesc regions[MAX_DECODE_SLOTS][MAX_LAYERS];
    // Per-slot page-id lists, shared by all paged layers of the slot. Entries
    // beyond a slot's committed page count are 0 — a position maps through
    // slot_pages[slot][pos / page_size] only for pos < cap, and the host
    // publishes the page row BEFORE the region row that extends cap over it.
    uint32_t slot_pages[MAX_DECODE_SLOTS][MAX_SLOT_PAGES];
};

// ---------------------------------------------------------------------------
// Device API (workerop bodies). Every accessor tolerates an unconfigured/null
// table by returning null so old registrations keep their exact pre-mgr
// behavior (design §3.3 guard rule).
// ---------------------------------------------------------------------------

// (device API lives in kv_cache_mgr.cuh, which includes device_config.cuh)


// ---------------------------------------------------------------------------
// Decode back-edge control plane (design §3.2, review 1.5). One HBM struct per
// device; the head-completion seam (CleanupTail → DecodeBackEdge), the
// JobIssuer quiesce sweep and the host arm/release coordinate through it.
//
// Field ownership (review 1.4: the arm/cancel DMA must never clobber a
// device-owned word — a full-struct copy used to push a STALE host mirror of
// done_gen over the device's monotonic counter, regressing the mailbox
// sequence and letting a previous generation's late publish fire a ghost
// feed). done_gen therefore sits before the device-only ledger words, and the
// arm DMA covers only offsetof(DecodeSlotState, done_gen) bytes. The ledger
// pair (feeds/turn_wm) is zeroed by a SEPARATE 8-byte arm DMA that is safe
// only because arming happens after the previous release's quiesce handshake
// completed — the counters are stable then (review 1.5).
//   host-owned  : active, remaining (set), done (clear), pos (arm-time init)
//   device-owned: done_gen, pos (after arm), fed_steps, remaining (decrement),
//                 feeds, turn_wm (back-edge ledger), composing (composer gate)
// ---------------------------------------------------------------------------

// Review 1.6-b: request_id namespace of back-edge-fed batch decode blocks.
// The decode back edge composes one [M,1] token-id block per decode step (one
// row per fed
// slot) and stamps request_id = kDecodeBatchReqIdBase + step counter — a key
// space far above any client handle, so the host drain can recognize a batch
// block on sight, demux its terminal [M,2] per row through the sequence
// identity table, and re-key each row's result under its slot id. Clients
// keep fetching by the slot handle they armed; the marker itself is never a
// ResultStore key.
constexpr uint64_t kDecodeBatchReqIdBase = 0xD3C0DEBA7C000000ull;

struct DecodeSlotState {
    cuda::atomic<uint32_t, cuda::thread_scope_device> active;     // host arms/cancels
    cuda::atomic<uint32_t, cuda::thread_scope_device> remaining;  // feed budget (host sets, back edge decrements)
    cuda::atomic<uint32_t, cuda::thread_scope_device> done;       // terminal reached (EOS / budget / cancel)
    uint32_t pos;            // committed tokens = next feed position (host inits at arm, back edge owns after)
    uint32_t fed_steps;      // back-edge bookkeeping: steps fed this generation
    cuda::atomic<uint32_t, cuda::thread_scope_device> done_gen;   // SBW mailbox seq — DEVICE-OWNED, monotonic, never reset, never host-written
    // Review 1.5 (back-edge turn ledger, device-only, after done_gen so the
    // arm DMA cannot touch it): feeds counts steps this device admitted for
    // the slot, turn_wm counts terminal publishes it observed. A step in
    // flight is exactly feeds - turn_wm == 1 (the feed and the turn of the
    // PREVIOUS step land at the same seam); the quiesce sweep may report an
    // idle slot only when the difference has drained to <= 0.
    cuda::atomic<uint32_t, cuda::thread_scope_device> feeds;
    cuda::atomic<uint32_t, cuda::thread_scope_device> turn_wm;
    // PR#201 review finding 3 (generation-safe composition gate, DEVICE-only,
    // after the ledger pair so the arm DMA and the 8-byte ledger DMA keep
    // their original coverage — the ledger DMA extends to reset this too).
    // Number of back-edge composers currently composing a next feed for this
    // slot: set BEFORE the turn credit (the point where the ledger drains)
    // and cleared when the composer either drops the feed or has counted it
    // in feeds. The quiesce sweep treats a non-zero count as outstanding, so
    // a release can complete — and the slot re-arm — only once no composer is
    // alive; a composer can never publish a stale identity into a reused
    // slot. Reset at arm time together with the ledger: the ack that arm
    // waits for already implies the count is zero.
    cuda::atomic<uint32_t, cuda::thread_scope_device> composing;
};

struct DecodeLoopCtl {
    uint32_t enabled;        // 0 = the decode loop stays dormant (bench/N=0 unchanged)
    uint32_t eos_id;         // early-stop token id
    // Review 1.3 removed embed_layer/embed_role/hidden (DenseWeight layer_idx
    // + role of the entry embedding binding and its row width): the back edge
    // feeds token ids only, and the model's entry Embed SOP resolves the
    // vocabulary itself. The pads keep the struct layout stable for in-flight
    // arm/cancel DMAs across a rebuild.
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    uint32_t pad3;
    uint32_t pad4;
    uint32_t pad5;
    DecodeSlotState slot[MAX_DECODE_SLOTS];
    // Review 1.4 Part 2 (quiesce handshake): DEVICE→host mailbox, one word per
    // slot. The quiesce sweep (review 1.5: driven from the JobIssuer poll loop
    // and the back edge itself, no daemon CTA any more) bumps
    // slot_quiesced_gen[s] once per identity generation after it confirms slot
    // s is quiesced — every terminal publish the slot's work could still
    // produce has been observed, so no in-flight kernel can
    // touch the slot's pages any more. The host only READS it (D2H, release
    // path / audit) to gate the return of held pages; it never writes here.
    cuda::atomic<uint32_t, cuda::thread_scope_device>
        slot_quiesced_gen[MAX_DECODE_SLOTS];
    // Review 1.5: batch-namespace correlation counter for the rare multi-row
    // back-edge feed (single-slot chains restamp request_id = slot id and the
    // host drain Puts directly under it). DEVICE-only; the host configure
    // zeroes it once, nothing writes it afterwards but the back edge.
    cuda::atomic<uint64_t, cuda::thread_scope_device> batch_seq;
    // Review 1.5: quiesce-report dedup, DEVICE-private (the host never reads
    // or writes these): the sweep bumps slot_quiesced_gen[s] once per identity
    // generation by comparing against kv_cache->slot_id[s].gen. Lives here
    // because the sweep is stateless across callers (JobIssuer poll loop AND
    // the back edge itself), unlike the retired daemon CTA's locals.
    uint32_t reported_gen[MAX_DECODE_SLOTS];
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
// Paged regions first, then fixed-state regions, both slot-major then
// layer-major.
// `pool_base` may be null for a sizing-only pass (bases stay null and
// `configured` is left 0); with a base, descriptors are placed and
// `configured` is set. Returns the total pool byte count; false on a bad
// layout.
bool BuildKvCacheState(KvCacheState* staging, uint32_t max_slots,
                       uint32_t max_len, const uint32_t* layer_kinds,
                       uint32_t n_layers, uint32_t paged_stride_elems,
                       uint64_t fixed_state_elems, DType paged_dtype,
                       DType fixed_dtype, void* pool_base,
                       uint64_t& pool_bytes_out);

}  // namespace tapid

#endif  // TAPID_KV_CACHE_TYPES_CUH
