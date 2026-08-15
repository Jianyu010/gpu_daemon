#ifndef MODELS_GDN_PREFILL_E2E_CUH
#define MODELS_GDN_PREFILL_E2E_CUH

#include <cstddef>
#include <cstdint>

#include "buffer_types.cuh"

namespace qwen27b::gdn_e2e {

inline constexpr uint32_t kRows = 257u;
inline constexpr uint32_t kHidden = 128u;
inline constexpr uint32_t kKeyHeads = 2u;
inline constexpr uint32_t kKeyHeadDim = 16u;
inline constexpr uint32_t kValueHeads = 6u;
inline constexpr uint32_t kValueHeadDim = 16u;
inline constexpr uint32_t kConvWidth = 4u;
inline constexpr uint32_t kQkv =
    2u * kKeyHeads * kKeyHeadDim + kValueHeads * kValueHeadDim;
inline constexpr uint32_t kValue = kValueHeads * kValueHeadDim;
inline constexpr uint32_t kBa = 2u * kValueHeads;
inline constexpr uint32_t kProjected = kQkv + kValue + kBa + 4u;
inline constexpr uint32_t kScanned = 2u * kValue;
inline constexpr uint32_t kPaddedWeightElements = 131072u;

inline constexpr BlockClass kNodeKind = (BlockClass)41;
inline constexpr DirectiveType kFullRowDirective = (DirectiveType)202;
inline constexpr DirectiveType kSequenceScanDirective = (DirectiveType)203;

inline constexpr uint32_t kEncodedDimsFlag = KERNEL_PARAM_METADATA_FLAG;

struct Dims {
    uint32_t nk;
    uint32_t dk;
    uint32_t nv;
    uint32_t dv;
};

__host__ __device__ constexpr bool ValidDims(Dims d)
{
    return d.nk != 0u && d.nk <= 0x3fu &&
           d.dk != 0u && d.dk <= 0xffu &&
           d.nv != 0u && d.nv <= 0x3fu &&
           d.dv != 0u && d.dv <= 0xffu && d.nv % d.nk == 0u;
}

__host__ __device__ constexpr uint32_t EncodeParams(Dims d)
{
    return ValidDims(d)
        ? (kEncodedDimsFlag | d.nk | (d.dk << 6u) |
           (d.nv << 14u) | (d.dv << 20u))
        : 0u;
}

__host__ __device__ constexpr bool DecodeParams(uint32_t word, Dims* d)
{
    if (d == nullptr) return false;
    *d = Dims{word & 0x3fu, (word >> 6u) & 0xffu,
              (word >> 14u) & 0x3fu, (word >> 20u) & 0xffu};
    return ValidDims(*d);
}

__host__ __device__ constexpr bool HasEncodedDims(uint32_t word)
{
    return (word & kEncodedDimsFlag) != 0u;
}

struct WeightLayout {
    size_t rms;
    size_t qkvz;
    size_t ba;
    size_t conv;
    size_t a_log;
    size_t dt_bias;
    size_t gate_norm;
    size_t out_proj;
    size_t used;
};

__host__ __device__ constexpr WeightLayout MakeWeightLayout(uint32_t hidden, Dims d)
{
    const size_t qkv = 2u * d.nk * d.dk + d.nv * d.dv;
    const size_t value = d.nv * d.dv;
    WeightLayout out{};
    out.rms = 0u;
    out.qkvz = out.rms + hidden;
    out.ba = out.qkvz + (size_t)hidden * (qkv + value);
    out.conv = out.ba + (size_t)hidden * (2u * d.nv);
    out.a_log = out.conv + qkv * kConvWidth;
    out.dt_bias = out.a_log + d.nv;
    out.gate_norm = out.dt_bias + d.nv;
    // Qwen3.6 RMSNormGated has normalized_shape=dv: one scale vector shared
    // by all value heads, not a flattened nv*dv vector.
    out.out_proj = out.gate_norm + d.dv;
    out.used = out.out_proj + value * hidden;
    return out;
}

inline constexpr Dims kDims{
    kKeyHeads, kKeyHeadDim, kValueHeads, kValueHeadDim};

static_assert(EncodeParams(kDims) != 0u);
static_assert(MakeWeightLayout(kHidden, kDims).used == 47388u);
static_assert(MakeWeightLayout(kHidden, kDims).used < kPaddedWeightElements);

}  // namespace qwen27b::gdn_e2e

#endif  // MODELS_GDN_PREFILL_E2E_CUH
