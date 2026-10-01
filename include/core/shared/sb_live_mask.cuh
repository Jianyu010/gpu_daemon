#ifndef TAPID_SB_LIVE_MASK_CUH
#define TAPID_SB_LIVE_MASK_CUH

// Live-ScoreBoard bitmask (worker-overhead line, docs/results/2026-10-02-wo-livemask.md).
//
// Measurement build only (TAPID_SB_LIVE_MASK, default off). Bit i mirrors
// "d_config.sb[i]->in_use == 1": set right after every store of 1, cleared right
// after every store of 0 or 2. Workers read the mask once per sweep and only load
// in_use for boards whose bit is set; in_use stays the authority (a stale set bit
// costs one probe; a late bit only delays discovery), and every 64th sweep is a
// full scan so a missed bit can never hide a board.

#include <cstdint>
#include <cuda/atomic>

#ifdef TAPID_SB_LIVE_MASK
// Own 128-byte line: next to other daemon globals the load measured ~3 µs
// (false sharing), see docs/results/2026-10-02-wo-livemask.md.
struct alignas(128) SbLiveMaskLine { uint32_t mask; uint32_t pad[31]; };
extern __device__ SbLiveMaskLine g_sb_live_mask;

__device__ __forceinline__ void SbLiveSet(uint32_t idx)
{
    if (idx >= 32u) return;
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(g_sb_live_mask.mask)
        .fetch_or(1u << idx, cuda::memory_order_release);
}

__device__ __forceinline__ void SbLiveClear(uint32_t idx)
{
    if (idx >= 32u) return;
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(g_sb_live_mask.mask)
        .fetch_and(~(1u << idx), cuda::memory_order_release);
}

__device__ __forceinline__ uint32_t SbLiveLoad()
{
    return cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(g_sb_live_mask.mask)
        .load(cuda::memory_order_acquire);
}
#endif

#endif  // TAPID_SB_LIVE_MASK_CUH
