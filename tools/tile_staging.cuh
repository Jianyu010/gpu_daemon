#ifndef TAPID_TOOLS_TILE_STAGING_CUH
#define TAPID_TOOLS_TILE_STAGING_CUH

#include <cassert>
#include <cstdint>
#include <cuda_pipeline_primitives.h>

#include "tools/thread_layout.cuh"

// The 16 B vector path below trusts two caller-side contracts it cannot check
// for itself: that every valid group's kVec elements are CONTIGUOUS in global
// memory (cp.async copies a run, it cannot gather) and that both ends are
// 16 B aligned. Breaking either silently reads the wrong bytes — no crash.
// Define TAPID_STAGING_DEBUG (e.g. DEBUG=1 builds) to turn those contracts
// into live device asserts on every staged group.
#if defined(TAPID_STAGING_DEBUG)
#define TAPID_STAGING_ASSERT(cond) assert(cond)
#else
#define TAPID_STAGING_ASSERT(cond) ((void)0)
#endif

// ---------------------------------------------------------------------------
// Shared-tile staging (issue #139).
//
// Every GEMM-shaped WorkerOP stages its K-tile with the same loop, and every one
// of them was written so the shared store consumes the global load issued on the
// same line:
//
//     for (i = t.linear_id; i < total; i += t.stride)
//         sB[...] = W[...];               // the STS reads the LDG's destination
//
// An LDG is asynchronous at ISSUE; the warp only stalls at the first USE of the
// destination register. Consuming it immediately means eating a full HBM latency
// inside every iteration -- ONE load in flight per thread. And t.stride is
// blockDim-derived, so the trip count is runtime-unknown: ptxas cannot unroll the
// loop and so cannot pipeline across iterations either. PTX confirms it --
// GemmMicroTile emits exactly one ld / one st.shared for a whole staging loop,
// against 1024 fully unrolled fma for the accumulate.
//
// Little's law on an L20X (~864 GB/s, ~700 ns latency) wants ~605 KB in flight to
// cover the latency. Spread over 96 SMs x 1 persistent CTA x 256 threads that is
// ~25 B, i.e. ~6 four-byte loads, PER THREAD. We had one.
//
// StageTile splits the loop into a load phase and a store phase so U loads are in
// flight at once. It stays stride-agnostic -- the residual loop covers any
// blockDim -- and uses no arch-specific intrinsic, so sm_80 and sm_89 compile the
// same code. The cost is U live registers across the staging phase. That does NOT
// cost occupancy here: omni_entry is a persistent launch of 97 blocks on 96 SMs,
// so warps-per-SM is fixed by geometry, not by register count. The real risk is
// crossing the 255-register cap into more local-memory spill, which is why every
// arm is checked with `cuobjdump -res-usage` before it is believed.
// ---------------------------------------------------------------------------
#ifndef TAPID_STAGE_UNROLL
#define TAPID_STAGE_UNROLL 8
#endif

// V is the staged value type: float for a single tile, float2 where one index
// feeds two tiles (GateUp stages the gate and up weights together).
template <uint32_t U, typename V, typename Load, typename Store>
__device__ __forceinline__ void StageTileU(
    uint32_t total, const ThreadLayout& t, Load load, Store store)
{
    uint32_t i = t.linear_id;
    for (; i + (U - 1u) * t.stride < total; i += U * t.stride) {
        V v[U];
        #pragma unroll
        for (uint32_t u = 0; u < U; u++) v[u] = load(i + u * t.stride);
        #pragma unroll
        for (uint32_t u = 0; u < U; u++) store(i + u * t.stride, v[u]);
    }
    for (; i < total; i += t.stride) store(i, load(i));
}

template <typename Load, typename Store>
__device__ __forceinline__ void StageTile(
    uint32_t total, const ThreadLayout& t, Load load, Store store)
{
    StageTileU<TAPID_STAGE_UNROLL, float>(total, t, load, store);
}

template <uint32_t Slots>
struct PrefetchedTile {
    float values[Slots];
};

template <uint32_t Slots, typename Load>
__device__ __forceinline__ void PrefetchTile(
    uint32_t total, const ThreadLayout& t, Load load,
    PrefetchedTile<Slots>& prefetched)
{
    #pragma unroll
    for (uint32_t slot = 0; slot < Slots; slot++) {
        const uint32_t i = t.linear_id + slot * t.stride;
        float value = i < total ? load(i) : 0.f;
        asm volatile("" : "+f"(value));
        prefetched.values[slot] = value;
    }
}

template <uint32_t Slots, typename Store>
__device__ __forceinline__ void CommitPrefetchedTile(
    uint32_t total, const ThreadLayout& t,
    const PrefetchedTile<Slots>& prefetched, Store store)
{
    #pragma unroll
    for (uint32_t slot = 0; slot < Slots; slot++) {
        const uint32_t i = t.linear_id + slot * t.stride;
        if (i < total) store(i, prefetched.values[slot]);
    }
}

// Stage a row-major B tile directly from global to shared memory. When 16
// consecutive bytes of the tile are contiguous in BOTH global and shared
// memory — 4 consecutive float elements / 8 consecutive bf16, true at every
// call site because tiles are staged in source order (A as [row][k], B as
// [k][n]; cp.async cannot transpose) — and both ends are 16 B aligned, ONE
// cp.async replaces that many 4 B copies: 4x fewer LSU issue slots per staged
// tile. Ragged K/N edges and unaligned rows fall back to the per-element
// (bf16: per-pair) 4 B copies below, so the zero-fill contract is unchanged:
// `valid(i)` gates element i; invalid elements copy nothing and zero-fill via
// the cp.async src-size trick. `source(i)` must return an aligned address for
// element i.
template <typename T, typename Source, typename Valid>
__device__ __forceinline__ void AsyncStageBTile(
    uint32_t total, const ThreadLayout& t, T* destination,
    Source source, Valid valid)
{
    constexpr uint32_t kVec = 16u / (uint32_t)sizeof(T);  // 4 (f32) / 8 (bf16)
    const uint32_t vec_groups = total / kVec;
    for (uint32_t g = t.linear_id; g < vec_groups; g += t.stride) {
        const uint32_t i = g * kVec;
        bool all_valid = true;
        #pragma unroll
        for (uint32_t e = 0; e < kVec; e++) all_valid = all_valid && valid(i + e);
        if (all_valid &&
            (reinterpret_cast<uintptr_t>(destination + i) & 15u) == 0u) {
            const T* src = source(i);
            if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
                // Group-contiguity contract: cp.async will copy the kVec
                // elements FOLLOWING src verbatim, so the caller's source(i)
                // must be a run, not kVec strided elements. Asserted (debug
                // builds only) rather than checked: the failure mode of a
                // broken call site is silent wrong weights, exactly what the
                // [row][k] / [k][n] source-order rule exists to prevent.
                TAPID_STAGING_ASSERT(source(i + kVec - 1u) == src + (kVec - 1u));
                __pipeline_memcpy_async(destination + i, src, 16u, 0u);
                continue;
            }
        }
        if constexpr (sizeof(T) == 2) {
            // Ragged/unaligned group: the 4 B pair copies (cp.async's minimum).
            #pragma unroll
            for (uint32_t p = 0; p < kVec / 2u; p++) {
                const uint32_t i2 = i + 2u * p;
                const uint32_t valid_bytes =
                    valid(i2) ? (valid(i2 + 1u) ? 4u : 2u) : 0u;
                const T* src2 = valid_bytes ? source(i2) : source(0u);
                __pipeline_memcpy_async(
                    reinterpret_cast<uint32_t*>(destination + i2),
                    reinterpret_cast<const uint32_t*>(src2), 4u, 4u - valid_bytes);
            }
        } else {
            #pragma unroll
            for (uint32_t e = 0; e < kVec; e++) {
                const uint32_t i2 = i + e;
                const bool is_valid = valid(i2);
                const T* src2 = is_valid ? source(i2) : source(0u);
                __pipeline_memcpy_async(destination + i2, src2, 4u,
                                        is_valid ? 0u : 4u);
            }
        }
    }
    // Remainder beyond the vector groups. No current call site hits this
    // (tiles are BK * 128 = 2048 elements, a multiple of both kVec values);
    // kept for generality with the original per-element semantics.
    if constexpr (sizeof(T) == 2) {
        const uint32_t pairs = (total + 1u) / 2u;
        for (uint32_t pair = vec_groups * kVec / 2u + t.linear_id; pair < pairs;
             pair += t.stride) {
            const uint32_t i = 2u * pair;
            const uint32_t valid_bytes = valid(i) ? (valid(i + 1u) ? 4u : 2u) : 0u;
            const T* src = valid_bytes ? source(i) : source(0u);
            __pipeline_memcpy_async(
                reinterpret_cast<uint32_t*>(destination + i),
                reinterpret_cast<const uint32_t*>(src), 4u, 4u - valid_bytes);
        }
    } else {
        for (uint32_t i = vec_groups * kVec + t.linear_id; i < total;
             i += t.stride) {
            const bool is_valid = valid(i);
            const T* src = is_valid ? source(i) : source(0u);
            __pipeline_memcpy_async(destination + i, src, 4u, is_valid ? 0u : 4u);
        }
    }
    __pipeline_commit();
}

// Fast path of AsyncStageBTile for tiles whose every element is valid:
// interior (row- and column-full) tiles staging a full K-block. The caller
// proves validity ONCE per K-block — full tile edges AND k_base + BK <= K —
// and the 16 B alignment of every group at both ends (source stride a
// multiple of kVec, tensor base 16 B aligned; the shared destination is
// aligned by construction: smem base plus stage offsets that are multiples
// of 16 B). REQUIRES total % kVec == 0: there is no remainder loop, elements
// past vec_groups * kVec are silently NOT staged. Every current call site
// stages BK * 128 = 2048 elements, a multiple of both kVec values (4 and 8);
// a call site that cannot prove the divisibility at compile time must call
// AsyncStageBTile instead. AsyncStageBTile instead evaluates valid() kVec
// times per 16 B group — with the divides and address math of the caller's
// lambdas, roughly 16 evaluations per thread per K-block of pure issue
// overhead; the microbenchmark priced that predication at ~0.5 us/K-block
// (MODE 3 - MODE 4). The copy layout is identical to AsyncStageBTile's 16 B
// path and the commit count matches (one per call), so staged bytes and
// pipeline semantics are unchanged. `source(i)` receives the group's first
// element index, exactly like AsyncStageBTile's fast path.
template <typename T, typename Source>
__device__ __forceinline__ void AsyncStageFullBTile(
    uint32_t total, const ThreadLayout& t, T* destination, Source source)
{
    constexpr uint32_t kVec = 16u / (uint32_t)sizeof(T);  // 4 (f32) / 8 (bf16)
    const uint32_t vec_groups = total / kVec;
    for (uint32_t g = t.linear_id; g < vec_groups; g += t.stride) {
        const uint32_t i = g * kVec;
        __pipeline_memcpy_async(destination + i, source(i), 16u, 0u);
    }
    __pipeline_commit();
}

__device__ __forceinline__ void WaitAsyncStage(uint32_t prior = 0u)
{
    __pipeline_wait_prior(prior);
}

#endif
