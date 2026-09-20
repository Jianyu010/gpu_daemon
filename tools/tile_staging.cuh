#ifndef TAPID_TOOLS_TILE_STAGING_CUH
#define TAPID_TOOLS_TILE_STAGING_CUH

#include <cstdint>
#include <cuda_pipeline_primitives.h>

#include "tools/thread_layout.cuh"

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

// Stage a row-major B tile directly from global to shared memory. BF16 copies
// are paired so every instruction satisfies cp.async's 4-byte minimum.
// `source(i)` must return an aligned address for element i; `valid(i)` controls
// zero-fill at ragged K/N edges.
template <typename T, typename Source, typename Valid>
__device__ __forceinline__ void AsyncStageBTile(
    uint32_t total, const ThreadLayout& t, T* destination,
    Source source, Valid valid)
{
    if constexpr (sizeof(T) == 2) {
        const uint32_t pairs = (total + 1u) / 2u;
        for (uint32_t pair = t.linear_id; pair < pairs; pair += t.stride) {
            const uint32_t i = 2u * pair;
            const uint32_t valid_bytes = valid(i) ? (valid(i + 1u) ? 4u : 2u) : 0u;
            const T* src = valid_bytes ? source(i) : source(0u);
            __pipeline_memcpy_async(
                reinterpret_cast<uint32_t*>(destination + i),
                reinterpret_cast<const uint32_t*>(src), 4u, 4u - valid_bytes);
        }
    } else {
        for (uint32_t i = t.linear_id; i < total; i += t.stride) {
            const bool is_valid = valid(i);
            const T* src = is_valid ? source(i) : source(0u);
            __pipeline_memcpy_async(destination + i, src, 4u, is_valid ? 0u : 4u);
        }
    }
    __pipeline_commit();
}

__device__ __forceinline__ void WaitAsyncStage(uint32_t prior = 0u)
{
    __pipeline_wait_prior(prior);
}

#endif
