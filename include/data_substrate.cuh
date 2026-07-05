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

// Local row address: arena_base + matrix_offset_bytes + row*stride + col. Stride = token_col_cap.
__host__ __device__ inline float* SubstrateRowPtr(
    float* arena_base, uint64_t matrix_offset_bytes,
    uint32_t row_id, uint32_t token_col_cap, uint32_t col = 0)
{
    float* slice = reinterpret_cast<float*>(
        reinterpret_cast<char*>(arena_base) + matrix_offset_bytes);
    return slice + static_cast<uint64_t>(row_id) * token_col_cap + col;
}

// Single-shot peer decode: uniform compile-time slab size makes a peer address pure arithmetic
// from the BlockRef alone — peer_arena_base + dblock_id*SLAB_BYTES + row*stride + col.
__host__ __device__ inline float* SubstratePeerRowPtr(
    float* peer_arena_base, uint32_t dblock_id, uint32_t row_id,
    uint32_t slab_rows, uint32_t token_col_cap, uint32_t col = 0)
{
    uint64_t slab_bytes = static_cast<uint64_t>(slab_rows) * token_col_cap * sizeof(float);
    float* slice = reinterpret_cast<float*>(
        reinterpret_cast<char*>(peer_arena_base) + static_cast<uint64_t>(dblock_id) * slab_bytes);
    return slice + static_cast<uint64_t>(row_id) * token_col_cap + col;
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

__host__ __device__ inline void SubstrateReleaseToCleaned(DataBlock* blk)
{
    blk->slot_epoch++;
    blk->pc = INVALID_PC;
    blk->bound_sb = nullptr;
    blk->status.store(B_CLEANED, cuda::memory_order_release);
}

// Copy matrix row spos->dpos (stride token_col_cap) + each registered sidecar under one index. Null
// sidecar bases are skipped (Legacy/inert blocks). Caller owns dense-prefix bookkeeping after a pack
// (dst.token_row_n = dst.count = popcount(src.valid)).
__host__ __device__ inline void SubstrateMoveRow(DataBlock* dst, uint32_t dpos,
                                                 const DataBlock* src, uint32_t spos) {
    if (src->matrix && dst->matrix) {
        const float* s = src->matrix + (uint64_t)spos * src->token_col_cap;
        float*       d = dst->matrix + (uint64_t)dpos * dst->token_col_cap;
        uint32_t w = src->token_col_n ? src->token_col_n : src->token_col_cap;
        for (uint32_t c = 0; c < w; ++c) d[c] = s[c];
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

__device__ inline void* ResolveBlockMatrix(BlockRef ref)
{
    DataBlock* blk = ResolveBlockMeta(ref);
    if (blk == nullptr) return nullptr;
    return SubstrateRowPtr(SubstrateLocalArena(ref.pool_id), blk->matrix_offset_bytes, 0,
                           blk->token_col_cap, 0);
}

__device__ inline float* ResolveRowPtr(BlockRef ref, uint32_t col = 0)
{
    DataBlock* blk = ResolveBlockMeta(ref);
    if (blk == nullptr) return nullptr;
    return SubstrateRowPtr(SubstrateLocalArena(ref.pool_id), blk->matrix_offset_bytes,
                           ref.row_id, blk->token_col_cap, col);
}

// Peer row pointer — single-shot decode via the per-(dev,pool) arena-base table; never
// reads the remote descriptor. This 5a slice allocates work slabs as full BUFFER_SIZE
// (N_ROWS_BUFFER-row) slices, so the peer stride is N_ROWS_BUFFER — NOT the design-target
// SLAB_ROWS (that stride returns when true small slabs land; issues #30/#31, #43).
__device__ inline float* ResolvePeerWorkRowPtr(BlockRef ref, uint32_t col = 0)
{
    if (ref.device_id >= N_DEVICES) return nullptr;
    float* peer_base = d_config.peer_work_arena[ref.device_id];
    if (peer_base == nullptr) return nullptr;
    return SubstratePeerRowPtr(peer_base, ref.dblock_id, ref.row_id,
                               (uint32_t)N_ROWS_BUFFER, (uint32_t)TOKEN_COL_CAP, col);
}

// ---- Step 4.5 peer work sidecar decode (issues #30/#31) — same single-shot rule. ----
// Sidecar arenas are row-parallel with a uniform N_BATCH_ROW rows-per-slab stride (#43).

__device__ inline DestRoute* ResolvePeerWorkDestRoute(BlockRef ref)
{
    if (ref.device_id >= N_DEVICES) return nullptr;
    DestRoute* base = d_config.peer_work_dest_route[ref.device_id];
    if (base == nullptr) return nullptr;
    return base + (uint64_t)ref.dblock_id * N_BATCH_ROW + ref.row_id;
}

__device__ inline TokenId* ResolvePeerWorkTokenId(BlockRef ref)
{
    if (ref.device_id >= N_DEVICES) return nullptr;
    TokenId* base = d_config.peer_work_tokenid[ref.device_id];
    if (base == nullptr) return nullptr;
    return base + (uint64_t)ref.dblock_id * N_BATCH_ROW + ref.row_id;
}

__device__ inline uint8_t* ResolvePeerWorkValid(BlockRef ref)
{
    if (ref.device_id >= N_DEVICES) return nullptr;
    uint8_t* base = d_config.peer_work_valid[ref.device_id];
    if (base == nullptr) return nullptr;
    return base + (uint64_t)ref.dblock_id * N_BATCH_ROW + ref.row_id;
}

__device__ inline ContribCount* ResolvePeerWorkContrib(BlockRef ref)
{
    if (ref.device_id >= N_DEVICES) return nullptr;
    ContribCount* base = d_config.peer_work_contrib[ref.device_id];
    if (base == nullptr) return nullptr;
    return base + (uint64_t)ref.dblock_id * N_BATCH_ROW + ref.row_id;
}

// Weight resolver contract (§3e, D1.9). Stub in Step 1 — the loader/manifest fills the real
// WeightPool + TensorDesc map in Phase 5.2. Returns a zeroed desc until then.
__device__ inline TensorDesc ResolveWeight(WeightRef /*ref*/)
{
    TensorDesc d{};
    return d;   // Phase 5.2: manifest-backed WeightRef -> TensorDesc resolution.
}
#endif // __CUDACC__

#endif // DATA_SUBSTRATE_CUH
