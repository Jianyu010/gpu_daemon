#ifndef DATA_SUBSTRATE_CUH
#define DATA_SUBSTRATE_CUH

// Phase 5a · Step 1 — substrate address resolution.
//
// Wheels and sidecars carry BlockRef (a logical slot reference); the substrate owns
// address decoding for every path (local HBM, peer-mapped HBM, host-staged). DataBlock.matrix
// is only a local cache — BlockRef + resolver is the authority (D1.14).
//
// Two rules the resolver depends on (DESIGN §3 "Address resolution"):
//   * Recycle guard: Release bumps slot_epoch; resolve rejects a stale BlockRef.slot_epoch.
//   * Row stride: address math uses the FIXED token_col_cap (allocated width), never token_col_n.
//
// The pure-arithmetic helpers below take explicit bases/strides so a peer address is a
// single-shot decode (arena-base table + arithmetic) that NEVER reads the remote descriptor.

#include <cstddef>
#include <cstdint>
#include <cuda/atomic>

#include "config.cuh"
#include "buffer_types.cuh"
#include "device_config.cuh"

// ---- Pure arithmetic core (host+device; no d_config, no descriptor read) ----

// Element size is an EXPLICIT parameter on every byte-scaled expression below (issue #71).
// `token_col_cap` and `col` stay in ELEMENTS — the element/byte conversion happens here and
// nowhere else, so a body or a caller never has to know which unit it is holding. The default
// keeps every pre-dtype call site (FP32) byte-identical.
static const uint32_t SUBSTRATE_DEFAULT_ELEM_BYTES = (uint32_t)sizeof(float);

// Local row address: arena_base + matrix_offset_bytes + (row*token_col_cap + col)*elem_bytes.
__host__ __device__ inline void* SubstrateRowPtr(
    void* arena_base, uint64_t matrix_offset_bytes,
    uint32_t row_id, uint32_t token_col_cap, uint32_t col = 0,
    uint32_t elem_bytes = SUBSTRATE_DEFAULT_ELEM_BYTES)
{
    char* slice = reinterpret_cast<char*>(arena_base) + matrix_offset_bytes;
    return slice + (static_cast<uint64_t>(row_id) * token_col_cap + col) * elem_bytes;
}

// Single-shot peer decode: uniform compile-time slab size makes a peer address pure arithmetic
// from the BlockRef alone — peer_arena_base + dblock_id*slab_bytes + (row*stride + col)*elem_bytes.
//
// TWO DIFFERENT SIZES, deliberately not one (issue #71):
//   * slab_bytes is an ALLOCATION property. Slabs are cut at BUFFER_SIZE regardless of what
//     dtype the payload happens to be, so the slab stride must not follow the payload dtype.
//   * elem_bytes is a PAYLOAD property and scales only the row/col offset INSIDE the slab.
// Collapsing them into one multiplier is the mistake this signature exists to prevent: a BF16
// payload in an FP32-sized arena would put every slab base at half its true offset, so a
// cross-card write lands inside a DIFFERENT DataBlock. That is the one dtype error that
// corrupts a whole peer pool instead of one operand, and it is silent.
__host__ __device__ inline void* SubstratePeerRowPtr(
    void* peer_arena_base, uint32_t dblock_id, uint64_t slab_bytes, uint32_t row_id,
    uint32_t token_col_cap, uint32_t col = 0,
    uint32_t elem_bytes = SUBSTRATE_DEFAULT_ELEM_BYTES)
{
    char* slice = reinterpret_cast<char*>(peer_arena_base) +
                  static_cast<uint64_t>(dblock_id) * slab_bytes;
    return slice + (static_cast<uint64_t>(row_id) * token_col_cap + col) * elem_bytes;
}

// Element-granular copy — the single payload-mover shared by MoveRow and (Step 2) emit_row.
// Copies PER ELEMENT, never per byte: the peer branch of emit_row runs this over P2P, where a
// byte loop would quadruple the store count and lose coalescing against the current 4B stores
// (issue #71 T6). Widths outside {1,2,4} fall back to bytes; nothing in the system emits one.
__host__ __device__ inline void SubstrateCopyElems(
    void* dst, const void* src, uint32_t n_elems, uint32_t elem_bytes)
{
    if (elem_bytes == 4u) {
        uint32_t* d = reinterpret_cast<uint32_t*>(dst);
        const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
        for (uint32_t i = 0; i < n_elems; ++i) d[i] = s[i];
    } else if (elem_bytes == 2u) {
        uint16_t* d = reinterpret_cast<uint16_t*>(dst);
        const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
        for (uint32_t i = 0; i < n_elems; ++i) d[i] = s[i];
    } else {
        char* d = reinterpret_cast<char*>(dst);
        const char* s = reinterpret_cast<const char*>(src);
        const uint64_t nb = (uint64_t)n_elems * elem_bytes;
        for (uint64_t b = 0; b < nb; ++b) d[b] = s[b];
    }
}

// ---- Sidecar registry + MoveRow (R4) — the core sidecar-complete row permutation ----
//
// MoveRow copies a matrix row AND every registered TRAVELLING sidecar under ONE permutation index,
// so a regroup/pack can never pair a row's payload with another row's metadata (DESIGN §"Permutation").
// The `reg[]` table below IS the registry and the single source of truth: registering a new travelling
// sidecar is one line here and it auto-participates — NO WorkerOp edit. `valid` is the permutation
// DRIVER (which source rows to pack), not a passenger — deliberately ABSENT from the registry.

struct SidecarDesc { uint32_t ptr_offset; uint32_t elem_size; };

__host__ __device__ inline void SubstrateSetDensePrefix(DataBlock* dst, uint32_t n_rows)
{
    dst->token_row_n = n_rows;
    dst->count.store(n_rows, cuda::memory_order_release);
}

// Issue #162 forward declarations. Definitions live with the d_config-backed
// resolvers at the bottom of this file (they read d_config.term_in_hint /
// term_out_hint); the status seams above call them. Host translation units
// (io_interface.cu) see only these declarations — the store path there uses
// the host's BumpTerminalMirror DMA instead.
__device__ inline cuda::atomic<uint32_t, cuda::thread_scope_device>* SubstrateTerminalHintPtr(DataBlock* blk);
__device__ inline void SubstrateTerminalHintStore(DataBlock* blk, BufferStatus status);
__device__ inline bool SubstrateTerminalHintLoad(
    DataBlock** pool, size_t pool_size, size_t i, BufferStatus& status);

__host__ __device__ inline void SubstrateReleaseToCleaned(DataBlock* blk)
{
    blk->slot_epoch++;
    blk->pc = INVALID_PC;
    blk->bound_sb = nullptr;
    blk->token_row_n = 0u;
    blk->token_col_n = 0u;
    blk->routed_payload_cols = 0u;
    blk->routed_slot_count = 0u;
    blk->count.store(0u, cuda::memory_order_release);
#ifdef __CUDA_ARCH__
    // Issue #162/#164: mirror FIRST, authoritative LAST. A release store on the
    // mirror (HBM, device scope) orders it before the authoritative release
    // store below becomes host-visible, so a host DMA that races on the same
    // slot can never be overwritten by a stale device mirror write. Host callers
    // (MoveIn failure, MoveOut release) issue the mirror DMA at their call site
    // instead — a __host__ pass has no d_config and must not touch HBM.
    SubstrateTerminalHintStore(blk, B_CLEANED);
#endif
    blk->status.store(B_CLEANED, cuda::memory_order_release);
}

// Terminal metadata is mapped pinned host memory. JobIssuer is its sole device-side
// claimant, so preserve the Phase-1 load/store handoff; system-scope atomic RMW is not
// supported on that memory. Work-pool metadata lives in HBM and retains CAS.
__device__ inline bool SubstrateTryClaimStatus(
    DataBlock* blk, BufferStatus old_status, BufferStatus new_status)
{
    if (blk == nullptr) return false;
    if (blk->pool_id == POOL_TERMINAL) {
        if (blk->status.load(cuda::memory_order_acquire) != old_status) return false;
        // Issue #162/#164: mirror FIRST, authoritative LAST so a concurrent host
        // mirror DMA can never be overwritten by a stale device store when the
        // authoritative word swings (the same rule as SubstrateReleaseToCleaned).
        SubstrateTerminalHintStore(blk, new_status);
        blk->status.store(new_status, cuda::memory_order_release);
        return true;
    }
    BufferStatus expected = old_status;
    return blk->status.compare_exchange_strong(
        expected, new_status,
        cuda::memory_order_acq_rel, cuda::memory_order_relaxed);
}

// ---- Step 3 substrate pull-forward (2026-07-07): PINNED held-source lease primitive ----
//
// A Pinned source is a work-pool block claimed as B_INUSE and held across multiple SOP
// firings — the lease outlives any single batch's scoreboard (the per-batch SBW cleanup
// MUST NOT release it; the caller owns the lifetime via SubstrateReleasePinned). Pure
// buffer-substrate primitive: no kernel, no routing knowledge, no d_config. The per-pc
// registry that tracks "held across firings" lives in scheduler_daemons.cu (it needs the
// work-pool); these two helpers are the protocol-agnostic claim/release half.
//
// Split (PROGRESS_step3 §"Substrate seams reclassified into 5a scope"):
//   * 5a substrate (this + the registry): the entire lease mechanism. No 5b client.
//   * 5b client: *(none)* — PINNED is entirely 5a substrate (no kernel).

// Claim one work-pool block for a held Pinned source lease (B_CLEANED → B_INUSE via CAS).
// The block is now held — it will NOT be re-claimed by the normal work-pool scan (which
// looks for B_CLEANED) until SubstrateReleasePinned is called. Scans the pool from index 0;
// caller loops for an N-block claim. Returns the claimed block or false on shortfall.
__host__ __device__ inline bool SubstrateClaimPinned(DataBlock** pool, size_t pool_size,
                                                     DataBlock** out)
{
    if (pool == nullptr || out == nullptr) return false;
    for (size_t i = 0; i < pool_size; i++) {
        DataBlock* blk = pool[i];
        if (blk == nullptr) continue;
        BufferStatus expected = B_CLEANED;
        if (blk->status.compare_exchange_strong(
                expected, B_INUSE,
                cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
            *out = blk;
            return true;
        }
    }
    return false;
}

// Release a held Pinned source lease (B_INUSE → B_CLEANED with slot_epoch bump). The block
// re-enters the normal work-pool claim path. Idempotent over nullptr.
__host__ __device__ inline void SubstrateReleasePinned(DataBlock* blk)
{
    if (blk == nullptr) return;
    SubstrateReleaseToCleaned(blk);
}

// ---- Step 1 substrate pull-forward (2026-07-07): ContribCount arrive/read primitive ----
//
// `ContribCount{expected, arrived}` is a Step-1 ABI reservation (R2/D1.15): a per-row
// (per-token) Recombine completion counter — token done <=> arrived == expected. The
// ARENA + per-pool wiring already landed (R2); what was missing is the protocol-agnostic
// ATOMIC ARRIVE + THRESHOLD READ primitive so a 5b client (Recombine SOP) can drop in
// without touching Step-1 fields. Pure substrate: no routing knowledge, no kernel.
//
// Split (PROGRESS_step1 §"Substrate seam reclassified into 5a scope"):
//   * 5a substrate (this): arena + atomic arrive + threshold read + zero-init at claim.
//   * 5b client: setting `expected` = routing fan-in count; the Recombine SOP consumer.
//
// Atomicity note: ContribCount is a 4-byte struct {uint16_t expected; uint16_t arrived;}.
// libcu++ in CUDA 12.3 rejects cuda::atomic_ref on 1/2-byte types, so the atomic arrive
// bumps just the `arrived` field via a 4-byte CAS on the packed word (preserves `expected`).
// Multiple producers may arrive concurrently; exactly the producer that observes
// arrived == expected is the "last writer" responsible for any downstream emit
// (last-writer-wins, no remote RMW). `expected`-population stays 5b.
static_assert(sizeof(ContribCount) == 4u, "ContribCount must be 4 bytes for the packed CAS");

// Zero-init the per-row ContribCount arena for the live row range. Call at claim time
// (single-writer; no atomic) so a stale counter from a prior slab life cannot corrupt
// the arrival math. Idempotent over null/inert blocks; bounds n_rows to n_rows_meta.
__host__ __device__ inline void SubstrateContribReset(DataBlock* blk, uint32_t n_rows)
{
    if (blk == nullptr || blk->contrib_count == nullptr) return;
    const uint32_t n = (n_rows <= blk->n_rows_meta) ? n_rows : blk->n_rows_meta;
    for (uint32_t r = 0; r < n; r++) {
        blk->contrib_count[r] = ContribCount{0u, 0u};
    }
}

// Atomic arrive: increment the per-row `arrived` counter, return the POST-increment value.
// Device-only (host has no concurrent producers in the 5a slice). Bounded by n_rows_meta.
__device__ inline uint16_t SubstrateContribArrive(DataBlock* blk, uint32_t row)
{
    if (blk == nullptr || blk->contrib_count == nullptr || row >= blk->n_rows_meta) return 0u;
    uint32_t* packed_ptr = reinterpret_cast<uint32_t*>(&blk->contrib_count[row]);
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> packed(*packed_ptr);
    union Pack { uint32_t w; ContribCount cc; };
    uint32_t prev = packed.load(cuda::memory_order_acquire);
    uint16_t new_arrived;
    do {
        Pack p; p.w = prev;
        p.cc.arrived = (uint16_t)(p.cc.arrived + 1u);
        new_arrived = p.cc.arrived;
        if (packed.compare_exchange_weak(prev, p.w,
                cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
            break;
        }
        // prev refreshed by the CAS failure; retry.
    } while (true);
    return new_arrived;
}

// Threshold read: token ready <=> expected != 0 && arrived >= expected. Atomic acquire
// on the 4-byte packed word so a concurrent producer's release-store is observed before
// the read; the load returns a consistent {expected, arrived} snapshot. `expected` is a
// single-writer field (5b client).
__host__ __device__ inline bool SubstrateContribReady(DataBlock* blk, uint32_t row)
{
    if (blk == nullptr || blk->contrib_count == nullptr || row >= blk->n_rows_meta) return false;
#ifdef __CUDA_ARCH__
    uint32_t* packed_ptr = reinterpret_cast<uint32_t*>(&blk->contrib_count[row]);
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> packed(*packed_ptr);
    union Pack { uint32_t w; ContribCount cc; };
    Pack p; p.w = packed.load(cuda::memory_order_acquire);
    return p.cc.expected != 0u && p.cc.arrived >= p.cc.expected;
#else
    ContribCount cc = blk->contrib_count[row];
    return cc.expected != 0u && cc.arrived >= cc.expected;
#endif
}

// Copy matrix row spos->dpos (stride token_col_cap) + each registered sidecar under one index. Null
// sidecar bases are skipped (Legacy/inert blocks). Caller owns dense-prefix bookkeeping after a pack
// (dst.token_row_n = dst.count = popcount(src.valid)).
// Element size comes from the SOURCE BLOCK now that DataBlock carries a dtype (issue #71).
// The explicit parameter stays for callers staging rows outside a block pair, but the default
// is no longer a hardcoded 4 -- a permutation that silently moved FP32-sized rows out of a
// BF16 block was the last place in this migration that could lie about a width.
// The sidecar half below was always elem_size-driven; this makes the payload half agree.
__host__ __device__ inline void SubstrateMoveRow(DataBlock* dst, uint32_t dpos,
                                                 const DataBlock* src, uint32_t spos,
                                                 uint32_t elem_bytes = 0u) {
    if (elem_bytes == 0u) elem_bytes = DTypeBytes(src->dtype);
    if (src->matrix && dst->matrix) {
        const char* s = reinterpret_cast<const char*>(src->matrix) +
                        (uint64_t)spos * src->token_col_cap * elem_bytes;
        char*       d = reinterpret_cast<char*>(dst->matrix) +
                        (uint64_t)dpos * dst->token_col_cap * elem_bytes;
        SubstrateCopyElems(d, s, src->token_col_n, elem_bytes);
    }
    const SidecarDesc reg[] = {
        { (uint32_t)offsetof(DataBlock, dest_route),    (uint32_t)sizeof(DestRoute) },
        { (uint32_t)offsetof(DataBlock, token_id),      (uint32_t)sizeof(TokenId) },
        { (uint32_t)offsetof(DataBlock, contrib_count), (uint32_t)sizeof(ContribCount) },
        // valid: NOT here — it is the permutation driver, consumed not carried.
    };
    const uint32_t n = (uint32_t)(sizeof(reg) / sizeof(reg[0]));
    for (uint32_t k = 0; k < n; ++k) {
        const char* sbase = *reinterpret_cast<char* const*>(
            reinterpret_cast<const char*>(src) + reg[k].ptr_offset);
        char* dbase = *reinterpret_cast<char* const*>(
            reinterpret_cast<const char*>(dst) + reg[k].ptr_offset);
        if (!sbase || !dbase) continue;
        const char* sp = sbase + (uint64_t)spos * reg[k].elem_size;
        char*       dp = dbase + (uint64_t)dpos * reg[k].elem_size;
        for (uint32_t b = 0; b < reg[k].elem_size; ++b) dp[b] = sp[b];
    }
}

// ---- d_config-backed device resolvers (local device) ----

#ifdef __CUDACC__
extern __constant__ DeviceConfig d_config;

// ---- Issue #162: HBM terminal-status mirror (term_in_hint / term_out_hint) ----
//
// One device-scope HBM copy per terminal slot, polled by every device loop that
// used to load the host-mapped authoritative word. The mirror is a HINT, not the
// authority: correctness is decided by the authoritative claim, so a stale mirror
// only defers an action one poll (self-healing) and a stale-positive fails the
// authoritative claim cleanly. #164 hardens the STALE-NEGATIVE case — the one
// self-healing does NOT cover (nothing repolls a stale mirror; see JobIssuer's
// authoritative reconciliation) — by (a) ordering every device handoff mirror-first
// so a host DMA is never overwritten, and (b) making the host mirror DMA sync +
// fatal. No generation word: the coherence protocol already gives "read HBM only
// when it changed" (§2). Poll loads use acquire, device mirror stores use release
// (#164).
//
// The identity scans below (ptr/store) run ONLY at claim/release time, which is
// rare; the indexed poll loops call SubstrateTerminalHintLoad, which reads
// term_in_hint[i] / term_out_hint[i] directly and never scans.

// Resolve a DataBlock* to its HBM mirror word by identity against the terminal
// pool arrays. Returns nullptr for work-pool / recv blocks or an unwired mirror
// (pre-#162 allocation), so every call site falls back to the authoritative
// word — the mirror must never be a correctness prerequisite.
__device__ inline cuda::atomic<uint32_t, cuda::thread_scope_device>* SubstrateTerminalHintPtr(DataBlock* blk)
{
    if (blk == nullptr || blk->pool_id != POOL_TERMINAL) return nullptr;
    if (d_config.term_in_hint != nullptr) {
        for (size_t i = 0; i < d_config.term_in_size; i++) {
            if (d_config.term_in[i] == blk) return &d_config.term_in_hint[i];
        }
    }
    if (d_config.term_out_hint != nullptr) {
        for (size_t i = 0; i < d_config.term_out_size; i++) {
            if (d_config.term_out[i] == blk) return &d_config.term_out_hint[i];
        }
    }
    return nullptr;
}

// HBM mirror store — RELEASE (Issue #164). Matches the acquire on the poll loads
// and #161's validated ShouldRun() semantics; a relaxed store had no
// happens-before edge against a device/host reader, so "poll eventually sees the
// new value" was not backed by the memory model. Write BEFORE the authoritative
// status.store in every device handoff (mirror first, authoritative last) so the
// release orders it ahead of the swinging authoritative word. __device__ seams
// only — host writers use the agent's BumpTerminalMirror DMA instead.
__device__ inline void SubstrateTerminalHintStore(DataBlock* blk, BufferStatus status)
{
    cuda::atomic<uint32_t, cuda::thread_scope_device>* hint = SubstrateTerminalHintPtr(blk);
    if (hint != nullptr) {
        hint->store((uint32_t)status, cuda::memory_order_release);
    }
}

// Poll-loop helper: ACQUIRE read of the hint for slot `i` of `pool` (#164 — the
// relaxed poll had no synchronizes-with edge, so liveness was unproven). Returns
// true only when `pool` is a terminal pool with a wired mirror; false leaves
// the caller on the authoritative-word path (work pool / recv / unwired).
__device__ inline bool SubstrateTerminalHintLoad(
    DataBlock** pool, size_t pool_size, size_t i, BufferStatus& status)
{
    if (pool == d_config.term_in && d_config.term_in_hint != nullptr &&
        i < d_config.term_in_size) {
        status = (BufferStatus)d_config.term_in_hint[i].load(cuda::memory_order_acquire);
        return true;
    }
    if (pool == d_config.term_out && d_config.term_out_hint != nullptr &&
        i < d_config.term_out_size) {
        status = (BufferStatus)d_config.term_out_hint[i].load(cuda::memory_order_acquire);
        return true;
    }
    status = B_STALED;
    return false;
}

__device__ inline DataBlock** SubstratePoolArray(uint32_t pool_id, size_t* n_out)
{
    if (pool_id == POOL_WORK) {
        if (n_out) *n_out = d_config.work_pool_size;
        return d_config.work_pool;
    }
    // POOL_TERMINAL: Step-1 keeps the input set as the addressable terminal pool
    // (the output set mirrors it; resolvers below take a pool array explicitly when needed).
    if (n_out) *n_out = d_config.term_in_size;
    return d_config.term_in;
}

__device__ inline float* SubstrateLocalArena(uint32_t pool_id)
{
    return (pool_id == POOL_WORK) ? d_config.work_arena : d_config.term_in_arena;
}

// Resolve the local descriptor and enforce the recycle guard. Returns nullptr on a
// stale ref (slot recycled since the BlockRef was minted) or out-of-range id.
__device__ inline DataBlock* ResolveBlockMeta(BlockRef ref)
{
    size_t n = 0;
    DataBlock** pool = SubstratePoolArray(ref.pool_id, &n);
    if (pool == nullptr || ref.dblock_id >= n) return nullptr;
    DataBlock* blk = pool[ref.dblock_id];
    if (blk == nullptr) return nullptr;
    if (blk->slot_epoch != ref.slot_epoch) return nullptr;   // recycle guard
    return blk;
}

__device__ inline void* ResolveBlockMatrix(BlockRef ref, uint32_t elem_bytes = SUBSTRATE_DEFAULT_ELEM_BYTES)
{
    DataBlock* blk = ResolveBlockMeta(ref);
    if (blk == nullptr) return nullptr;
    return SubstrateRowPtr(SubstrateLocalArena(ref.pool_id), blk->matrix_offset_bytes, 0,
                           blk->token_col_cap, 0, elem_bytes);
}

// Returns void*: the caller knows the dtype, the resolver only knows the address (issue #71).
__device__ inline void* ResolveRowPtr(BlockRef ref, uint32_t col = 0,
                                      uint32_t elem_bytes = SUBSTRATE_DEFAULT_ELEM_BYTES)
{
    DataBlock* blk = ResolveBlockMeta(ref);
    if (blk == nullptr) return nullptr;
    return SubstrateRowPtr(SubstrateLocalArena(ref.pool_id), blk->matrix_offset_bytes,
                           ref.row_id, blk->token_col_cap, col, elem_bytes);
}

// A BUFFER_SIZE slab must hold exactly N_ROWS_BUFFER rows of TOKEN_COL_CAP FP32 elements, or
// the peer decode below (slab stride BUFFER_SIZE, row stride TOKEN_COL_CAP) walks off the row
// grid the allocator laid down. Tripwire for anyone retuning these constants independently.
static_assert((uint64_t)BUFFER_SIZE ==
                  (uint64_t)N_ROWS_BUFFER * (uint64_t)TOKEN_COL_CAP * sizeof(float),
              "peer decode assumes a BUFFER_SIZE slab == N_ROWS_BUFFER x TOKEN_COL_CAP FP32 rows");

// Peer row pointer — single-shot decode via the per-(dev,pool) arena-base table; never
// reads the remote descriptor. This 5a slice allocates work slabs as full BUFFER_SIZE
// (N_ROWS_BUFFER-row) slices, so the peer stride is N_ROWS_BUFFER — NOT the design-target
// SLAB_ROWS (that stride returns when true small slabs land; issues #30/#31, #43).
//
// elem_bytes is the SENDER's element size. That is only the right answer under the invariant
// "every device runs a given stage at the same dtype" — the peer's own descriptor is out of
// reach by design, so there is no second source to cross-check against (issue #71 T4). The
// invariant holds today (one pipeline, uploaded to every device); it is load-bearing here.
__device__ inline void* ResolvePeerWorkRowPtr(BlockRef ref, uint32_t col = 0,
                                              uint32_t elem_bytes = SUBSTRATE_DEFAULT_ELEM_BYTES)
{
    if (ref.device_id >= d_config.active_device_count) return nullptr;  // #63: active prefix only
    float* peer_base = d_config.peer_work_arena[ref.device_id];
    if (peer_base == nullptr) return nullptr;
    // Slab stride comes from BUFFER_SIZE — literally the constant device_agent cuts the arena
    // with (`cudaMalloc(work_total * BUFFER_SIZE)`, `off = i * BUFFER_SIZE`) — so the decode
    // cannot drift from the allocation. elem_bytes scales only the offset within the slab.
    return SubstratePeerRowPtr(peer_base, ref.dblock_id, (uint64_t)BUFFER_SIZE, ref.row_id,
                               (uint32_t)TOKEN_COL_CAP, col, elem_bytes);
}

// ---- Step 4.5 peer work sidecar decode (issues #30/#31) — same single-shot rule. ----
// Sidecar arenas are row-parallel with a uniform N_BATCH_ROW rows-per-slab stride (#43).

__device__ inline DestRoute* ResolvePeerWorkDestRoute(BlockRef ref)
{
    if (ref.device_id >= d_config.active_device_count) return nullptr;  // #63: active prefix only
    DestRoute* base = d_config.peer_work_dest_route[ref.device_id];
    if (base == nullptr) return nullptr;
    return base + (uint64_t)ref.dblock_id * N_BATCH_ROW + ref.row_id;
}

__device__ inline TokenId* ResolvePeerWorkTokenId(BlockRef ref)
{
    if (ref.device_id >= d_config.active_device_count) return nullptr;  // #63: active prefix only
    TokenId* base = d_config.peer_work_tokenid[ref.device_id];
    if (base == nullptr) return nullptr;
    return base + (uint64_t)ref.dblock_id * N_BATCH_ROW + ref.row_id;
}

__device__ inline uint8_t* ResolvePeerWorkValid(BlockRef ref)
{
    if (ref.device_id >= d_config.active_device_count) return nullptr;  // #63: active prefix only
    uint8_t* base = d_config.peer_work_valid[ref.device_id];
    if (base == nullptr) return nullptr;
    return base + (uint64_t)ref.dblock_id * N_BATCH_ROW + ref.row_id;
}

__device__ inline ContribCount* ResolvePeerWorkContrib(BlockRef ref)
{
    if (ref.device_id >= d_config.active_device_count) return nullptr;  // #63: active prefix only
    ContribCount* base = d_config.peer_work_contrib[ref.device_id];
    if (base == nullptr) return nullptr;
    return base + (uint64_t)ref.dblock_id * N_BATCH_ROW + ref.row_id;
}

// Dense WeightRef -> TensorDesc resolution. Checkpoint names are consumed by
// the host adapter/loader; the device sees only the fixed logical role table.
__device__ inline TensorDesc ResolveWeight(WeightRef ref, uint32_t expected_epoch)
{
    TensorDesc missing{};
    if (d_config.dense_weights == nullptr) return missing;
    const uint32_t slot = DenseWeightSlotIndex(ref);
    if (slot == DENSE_WEIGHT_SLOT_INVALID) return missing;
    const DenseWeightSlot& entry = d_config.dense_weights->slots[slot];
    if (entry.valid == 0u || expected_epoch == 0u ||
        entry.desc.desc_epoch != expected_epoch) {
        return missing;
    }
    return entry.desc;
}

__device__ inline TensorDesc ResolveWeight(WeightRef ref)
{
    TensorDesc missing{};
    if (d_config.weight_pool == nullptr) return missing;
    return ResolveWeight(ref, d_config.weight_pool->desc_epoch);
}

// C-EP1: ExpertWeightTable lookup. Returns a zeroed entry (gate_up==down==0) on
// a miss, which the caller must treat as "not resident" — never a head into a
// null allocation. expert_id may be MAX_EXPERTS_PER_LAYER (the shared expert).
__device__ inline ExpertWeightEntry ResolveExpertWeightEntry(
    const ExpertWeightTable* table, uint32_t layer, uint32_t expert_id)
{
    ExpertWeightEntry miss{0u, 0u, DType::F32};
    if (table == nullptr || layer >= (uint32_t)MAX_LAYERS ||
        expert_id > (uint32_t)MAX_EXPERTS_PER_LAYER) {
        return miss;
    }
    const uint16_t slot = table->local_slot[layer][expert_id];
    if (slot == EXPERT_SLOT_UNBOUND || slot >= (uint32_t)MAX_LOCAL_EXPERT_SLOTS) {
        return miss;
    }
    return table->entry[slot];
}

// Convenience wrapper over d_config for the daemon-side weight decoder.
__device__ inline ExpertWeightEntry ResolveExpertWeightEntry(uint32_t layer, uint32_t expert_id)
{
    return ResolveExpertWeightEntry(d_config.expert_weights, layer, expert_id);
}
#endif // __CUDACC__

#endif // DATA_SUBSTRATE_CUH
