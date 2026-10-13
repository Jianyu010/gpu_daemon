#pragma once
// Numerical candidate for issue #188, NOT the default arithmetic policy.
// 0: original FP32; 1: FP64 output projection; 2: input + output projections.
// Real BF16 weights are still widened exactly; activations remain FP32.
#ifndef TAPID_GDN_ACCUMULATION
#define TAPID_GDN_ACCUMULATION 0
#endif
static_assert(TAPID_GDN_ACCUMULATION >= 0 && TAPID_GDN_ACCUMULATION <= 2,
              "GDN_ACCUM must be 0, 1 or 2");

namespace tapid::gdn_accuracy {
#if TAPID_GDN_ACCUMULATION >= 1
using OutputAccum = double;
#else
using OutputAccum = float;
#endif
#if TAPID_GDN_ACCUMULATION >= 2
using InputAccum = double;
#else
using InputAccum = float;
#endif
__device__ __forceinline__ float Mac(float acc, float x, float w) {
    return __fmaf_rn(x, w, acc);
}
__device__ __forceinline__ double Mac(double acc, float x, float w) {
    return __fma_rn((double)x, (double)w, acc);
}

template <typename Acc, typename Emit>
__device__ bool ThinColumn(const float* x, uint64_t stride, uint32_t row,
                          uint32_t rows, const void* weights, DType dtype,
                          uint64_t w_stride, uint32_t col, uint32_t k_end, Emit emit)
{
    if (dtype != DType::F32 && dtype != DType::BF16) return false;
    Acc acc[tapid::kThinGemmMaxRows] = {};
    for (uint32_t k = 0; k < k_end; ++k) {
        const uint64_t wi = (uint64_t)k * w_stride + col;
        const float w = dtype == DType::BF16
            ? __bfloat162float(static_cast<const __nv_bfloat16*>(weights)[wi])
            : static_cast<const float*>(weights)[wi];
        for (uint32_t r = 0; r < rows; ++r)
            acc[r] = Mac(acc[r], x[(uint64_t)(row + r) * stride + k], w);
    }
    for (uint32_t r = 0; r < rows; ++r) emit(r, static_cast<float>(acc[r]));
    return true;
}
} // namespace tapid::gdn_accuracy
