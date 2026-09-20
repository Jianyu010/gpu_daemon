#ifndef TAPID_TOOLS_TILE_FRAGMENT_CUH
#define TAPID_TOOLS_TILE_FRAGMENT_CUH

#include <cuda_bf16.h>

// ---------------------------------------------------------------------------
// Register-fragment vector loads shared by the GEMM-shaped WorkerOP bodies
// (issue #171). Each helper reads one thread's run of consecutive
// shared-memory row values as vector loads instead of scalar elements; the
// values land in the same order, so the MAC's FMA sequence is unchanged.
//
// ONE shared copy is deliberate. An earlier per-file copy of the bf16 8-wide
// loader unpacked two OVERLAPPING float4s and handed the MAC the element
// sequence 0,1,4,5,4,5,8,9 — wrong weights, silently. A bug that has to be
// fixed in N places at once is the strongest argument for keeping it in
// exactly one.
//
// `p` must be aligned to the natural vector width of T's size (16 B for
// float, 8/16 B for the bf16 paths below); the staged tiles these read are
// aligned by construction (smem base plus stage offsets that are multiples
// of the vector width).
// ---------------------------------------------------------------------------

// One thread's 8 consecutive values of a shared-memory row: two float4 for 8
// floats; one 16 B load of 4 bf16 pairs for 8 bf16. B rows: the warp's lanes
// hit 4 distinct 16 B windows (broadcast within a window). A rows: broadcast.
template <typename T>
__device__ __forceinline__ void LoadFrag8(const T* p, float* dst)
{
    if constexpr (sizeof(T) == 4u) {
        const float4 v0 = *reinterpret_cast<const float4*>(p);
        const float4 v1 = *reinterpret_cast<const float4*>(p + 4u);
        dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
        dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
    } else {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        const float2 f0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&v.w));
        dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
        dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
    }
}

// Four consecutive values of one shared-memory row in ONE vector load
// (f32: 16 B float4; bf16: 8 B uint2, unpacked as two bf16 pairs). Replaces
// four scalar shared loads per row — the A-side k4 chunk of the MAC then
// runs entirely from registers.
template <typename T>
__device__ __forceinline__ void LoadA4(const T* p, float* dst)
{
    if constexpr (sizeof(T) == 4u) {
        const float4 v = *reinterpret_cast<const float4*>(p);
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    } else {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        const float2 f0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&v.y));
        dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
    }
}

#endif  // TAPID_TOOLS_TILE_FRAGMENT_CUH
