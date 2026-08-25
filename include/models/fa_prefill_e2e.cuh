#ifndef QWEN27B_SOPS_FA_PREFILL_E2E_CUH
#define QWEN27B_SOPS_FA_PREFILL_E2E_CUH

// Reduced-width numerical acceptance dims for the FullAttention (FA) prefill SOP.
// Mirrors the GDN e2e helper (include/models/gdn_prefill_e2e.cuh).

#include <cstddef>
#include <cstdint>

#include "buffer_types.cuh"
#include "tapid/sop.cuh"

namespace qwen27b::fa_e2e {

// Toy widths. Awkward row count (257) so tiling edges surface; head structure
// matches the golden TINY tier (n_q_heads=6, n_kv_heads=2, head_dim=32).
inline constexpr uint32_t kRows       = 257u;
inline constexpr uint32_t kHidden     = 128u;
inline constexpr uint32_t kNq         = 6u;    // n_q_heads
inline constexpr uint32_t kNkv        = 2u;    // n_kv_heads
inline constexpr uint32_t kHeadDim    = 32u;
inline constexpr uint32_t kRotaryDim  = kHeadDim / 4u;  // 8 (partial_rotary_factor 0.25)

inline constexpr uint32_t kQDim       = kNq * kHeadDim;             // 192
inline constexpr uint32_t kGateDim    = kQDim;                      // 192
inline constexpr uint32_t kKvDim      = kNkv * kHeadDim;            // 64
inline constexpr uint32_t kPackedQkv  = kQDim + kGateDim + kKvDim + kKvDim;  // 512
inline constexpr uint32_t kAttnOutDim = kQDim;                      // 192 (gated attn out)

inline constexpr uint32_t kPaddedWeightElements = 131072u;
// IDs 41/42 and directives 202..204 are owned by the GDN/MLP acceptance
// registrations on the current qwen27b branch. Keep the FA fixture disjoint so
// all three drop-ins can be linked into the same registry image.
inline constexpr BlockClass kNodeKind = (BlockClass)43;
inline constexpr DirectiveType kFullRowDirective = (DirectiveType)205;
inline constexpr DirectiveType kFullHeadDirective = (DirectiveType)206;
inline constexpr StageDependency kFullAttnOutputDependency =
    StageDependency::RowStripe;
inline constexpr uint32_t kEncodedDimsFlag = KERNEL_PARAM_METADATA_FLAG;
inline constexpr uint32_t kQueryRowsPerBlock = 128u;
inline constexpr uint32_t kQueryRowsPerChunk = 16u;
// Bc=8 keeps K+V at 16 KiB for HD=256, below the existing 24 KiB expert-FFN
// reservation. A larger attention tile would raise the dynamic allocation for
// every persistent CTA, including daemons and non-attention workers.
inline constexpr uint32_t kKeyRowsPerBlock = 8u;

struct Dims {
    uint32_t nq;    // n_q_heads
    uint32_t nkv;   // n_kv_heads
    uint32_t hd;    // head_dim
};

__host__ __device__ constexpr bool ValidDims(Dims d)
{
    return d.nq != 0u && d.nq <= 0x3fu &&
           d.nkv != 0u && d.nkv <= 0x3fu &&
           d.hd != 0u && d.hd <= 0xffu && d.nq % d.nkv == 0u;
}

// The metadata encoding has only eight head-dimension bits, so production
// HD=256 intentionally uses the unencoded fallback. Planning still has to
// accept that production shape.
__host__ __device__ constexpr bool ValidAttentionDims(Dims d)
{
    return d.nq != 0u && d.nkv != 0u && d.nq % d.nkv == 0u &&
           d.hd != 0u && d.hd <= 256u;
}

__host__ __device__ constexpr uint32_t EncodeParams(Dims d)
{
    return ValidDims(d)
        ? (kEncodedDimsFlag | d.nq | (d.nkv << 6u) | (d.hd << 12u))
        : 0u;
}

__host__ __device__ constexpr bool DecodeParams(uint32_t word, Dims* d)
{
    if (d == nullptr) return false;
    *d = Dims{word & 0x3fu, (word >> 6u) & 0x3fu, (word >> 12u) & 0xffu};
    return ValidDims(*d);
}

__host__ __device__ constexpr bool HasEncodedDims(uint32_t word)
{
    return (word & kEncodedDimsFlag) != 0u;
}

__host__ __device__ inline tapid::StageTilePlan PlanFullHeadAttention(
    uint32_t rows, Dims d)
{
    if (!ValidAttentionDims(d)) return tapid::StageTilePlan{};
    return tapid::PlanRect2D(
        rows, d.nq * d.hd, kQueryRowsPerBlock, d.hd);
}

__host__ __device__ inline bool DecodeFullHeadAttention(
    uint32_t rows, Dims d, const tapid::StageTilePlan& plan,
    uint32_t tile_idx, tapid::DecodedTile* out)
{
    return ValidAttentionDims(d) &&
           tapid::DecodeRect2D(
               rows, d.nq * d.hd, kQueryRowsPerBlock, d.hd,
               plan, tile_idx, out);
}

__host__ __device__ constexpr size_t FullAttnSmemBytes(uint32_t head_dim)
{
    return 2u * (size_t)kKeyRowsPerBlock * head_dim * sizeof(float);
}

__host__ __device__ constexpr uint32_t CausalTileKeyCount(
    uint32_t row_end, uint32_t key_beg, uint32_t key_capacity)
{
    if (key_beg >= row_end) return 0u;
    const uint32_t remaining = row_end - key_beg;
    return remaining < key_capacity ? remaining : key_capacity;
}

__host__ __device__ constexpr uint32_t CausalRowKeyCount(
    uint32_t row, uint32_t key_beg, uint32_t staged_count)
{
    if (key_beg > row) return 0u;
    const uint32_t causal_count = row - key_beg + 1u;
    return causal_count < staged_count ? causal_count : staged_count;
}

// Golden-fixture layout. Runtime code splits this flat test artifact into seven
// layer-scoped DenseWeight tensors before program publication.
//   rms     [hidden]                    (input RMSNorm, offset 0)
//   wq      [hidden, q_dim + gate_dim]  (q + gate from one q_proj GEMM)
//   wk      [hidden, k_dim]
//   wv      [hidden, v_dim]
//   q_norm  [head_dim]
//   k_norm  [head_dim]
//   wo      [q_dim, hidden]
struct WeightLayout {
    size_t rms;
    size_t wq;
    size_t wk;
    size_t wv;
    size_t q_norm;
    size_t k_norm;
    size_t wo;
    size_t used;
};

__host__ __device__ constexpr WeightLayout MakeWeightLayout(uint32_t hidden, Dims d)
{
    const size_t q_dim  = (size_t)d.nq * d.hd;
    const size_t k_dim  = (size_t)d.nkv * d.hd;
    WeightLayout out{};
    out.rms = 0u;
    out.wq = out.rms + hidden;
    out.wk = out.wq + (size_t)hidden * (q_dim + q_dim);
    out.wv = out.wk + (size_t)hidden * k_dim;
    out.q_norm = out.wv + (size_t)hidden * k_dim;
    out.k_norm = out.q_norm + d.hd;
    out.wo = out.k_norm + d.hd;
    out.used = out.wo + q_dim * (size_t)hidden;
    return out;
}

inline constexpr Dims kDims{kNq, kNkv, kHeadDim};

static_assert(EncodeParams(kDims) != 0u);
static_assert(MakeWeightLayout(kHidden, kDims).used == 90304u);
static_assert(MakeWeightLayout(kHidden, kDims).used < kPaddedWeightElements);

}  // namespace qwen27b::fa_e2e

#endif  // QWEN27B_SOPS_FA_PREFILL_E2E_CUH
