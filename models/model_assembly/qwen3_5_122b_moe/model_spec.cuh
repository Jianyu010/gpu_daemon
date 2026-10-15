#ifndef QWEN3_5_122B_MOE_MODEL_SPEC_CUH
#define QWEN3_5_122B_MOE_MODEL_SPEC_CUH

// ====================================================================
// Qwen3.5-122B-A10B (MoE) — model contract (issue #188, track 2 / spec §8).
//
// This is the model-side ABI / vocabulary header: dimensions, the op-id and
// node-kind allocation for this model's WorkerOPs and SOPs, and the
// static_asserts that pin the model inside the core's compile-time capacity.
//
// ID allocation (issue #188 reserves these; job mc-tp owns 64-79/160-179):
//   Qwen owns BlockClass 80-81 and 85-95, FuncType 180-199; core EP kinds own 82-84.
//
// Layer cadence: 48 layers = 36 linear_attention (GDN) + 12 full_attention,
// full_attention_interval = 4. Hidden 3072; 256 routed experts, top-8,
// moe_intermediate 1024, shared_expert_intermediate 1024.
// ====================================================================

#include "tapid/sop.cuh"
#include "tapid/routed_carrier.cuh"
#include "tapid/ep.cuh"

namespace qwen35_122b {

// DenseWeight role ids shared by this model's mixer and router SOPs. Mixer
// roles retain the existing Qwen3.6 assignments; 22..24 are Qwen3.5 MoE-only.
namespace role {
inline constexpr WeightRole AttnQ = (WeightRole)0;
inline constexpr WeightRole AttnK = (WeightRole)1;
inline constexpr WeightRole AttnV = (WeightRole)2;
inline constexpr WeightRole AttnO = (WeightRole)3;
inline constexpr WeightRole NormScale = (WeightRole)10;
inline constexpr WeightRole GdnNormScale = (WeightRole)12;
inline constexpr WeightRole GdnInputQkvz = (WeightRole)13;
inline constexpr WeightRole GdnInputBa = (WeightRole)14;
inline constexpr WeightRole GdnConv = (WeightRole)15;
inline constexpr WeightRole GdnALog = (WeightRole)16;
inline constexpr WeightRole GdnDtBias = (WeightRole)17;
inline constexpr WeightRole GdnGateNorm = (WeightRole)18;
inline constexpr WeightRole GdnOut = (WeightRole)19;
inline constexpr WeightRole AttnQNorm = (WeightRole)20;
inline constexpr WeightRole AttnKNorm = (WeightRole)21;
inline constexpr WeightRole RouterPostNormScale = (WeightRole)22;
inline constexpr WeightRole RouterWeight = (WeightRole)23;
inline constexpr WeightRole SharedGateWeight = (WeightRole)24;
static_assert((uint16_t)SharedGateWeight < MAX_DENSE_WEIGHT_ROLES,
              "Qwen3.5 model roles exceed DenseWeight table capacity");
}  // namespace role

// ---- Model dimensions (verified against HF config dc4d348…) ----
inline constexpr uint32_t kHidden             = 3072;
inline constexpr uint32_t kNumLayers          = 48;
inline constexpr uint32_t kNumExperts         = 256;
inline constexpr uint32_t kTopK               = 8;
inline constexpr uint32_t kMoeIntermediate    = 1024;
inline constexpr uint32_t kSharedIntermediate = 1024;
inline constexpr uint32_t kVocab              = 248320;
inline constexpr float    kRmsNormEps         = 1e-6f;

// GDN (linear_attention): 16 k heads / 64 v heads x 128, conv width 4.
// qkvz width = 2*k*dk + 2*v*dv = 20480; projected scratch adds the
// per-v-head g/beta values and four runtime-dimension tags for width 20612.
inline constexpr uint32_t kGdnNumKHeads      = 16;
inline constexpr uint32_t kGdnNumVHeads      = 64;
inline constexpr uint32_t kGdnHeadDim        = 128;
inline constexpr uint32_t kGdnConvKernel     = 4;
inline constexpr uint32_t kGdnQkvzWidth      = 20480;  // [q | k | v | z] projection width
inline constexpr uint32_t kGdnScratchWidth    =
    kGdnQkvzWidth + 2u * kGdnNumVHeads + 4u;  // + [g | beta] + runtime dims

// FA (full_attention): 32 q / 2 kv, head_dim 256, attn output gate.
inline constexpr uint32_t kFaNumQHeads = 32;
inline constexpr uint32_t kFaNumKvHeads = 2;
inline constexpr uint32_t kFaHeadDim   = 256;

// ---- Routed carrier shape (spec §8.3) ----
// payload 0 = x_norm (post_attention_layernorm(h1)), payload 1 = h1 (residual).
inline constexpr uint32_t kCarrierPayloads = 2;
inline constexpr uint32_t kCarrierSlots    = 10;   // 8 routed + shared + residual
// carrier width = 2 * hidden + R * ROUTED_SLOT_WORDS = 6144 + 30 = 6174.
inline constexpr uint32_t kCarrierWidth =
    kCarrierPayloads * kHidden + kCarrierSlots * ROUTED_SLOT_WORDS;

// Slot ordering within the carrier: first kTopK routed slots, then the shared
// slot, then the residual (EXPERT_SELF) slot.
inline constexpr uint32_t kSharedSlot   = kTopK;       // index of shared slot
inline constexpr uint32_t kResidualSlot = kTopK + 1;   // index of residual slot

// MoE expert output row contract: 3072 raw expert/residual contribution values,
// followed by one route-weight scalar. core_ep_return transports both columns;
// core_ep_combine multiplies the hidden payload by the tail weight, then emits
// only the hidden width. The carrier itself remains 6174 columns.
// MoeDown also restamps ContribCount.expected from source input 1 as {expected,0};
// core_ep_return must forward that expected count when transporting the row.
// Segment-row tiling uses 32x256 tiles (rows <=128, cols <=256, elems <=16384).
// At 10240 rows across 258 expert segments, the conservative bound is
// floor((10240 + 31*258)/32)=569 row tiles; with 13 output-column tiles,
// the down stage needs at most 569*13=7397 jobs, below the 16384 stage cap.
inline constexpr uint32_t kExpertRouteWeightCol = kHidden;
inline constexpr uint32_t kExpertContributionWidth = kHidden + 1u;

// ---- FuncType allocation (180-199) ----
namespace op {
inline constexpr FuncType RouterTopk  = (FuncType)180;
inline constexpr FuncType EpDispatch  = (FuncType)181;
inline constexpr FuncType EpReturn    = (FuncType)182;
inline constexpr FuncType EpCombine   = (FuncType)183;
// Qwen MoE wrappers reuse the common FFN math bodies and add routed-lane handling.
inline constexpr FuncType MoeGateUp = (FuncType)184;
inline constexpr FuncType MoeDown = (FuncType)185;
// Dedicated mixer IDs: never replace the dense registrations (64-79).
inline constexpr FuncType RmsNorm = (FuncType)186;
inline constexpr FuncType GdnInputProj = (FuncType)187;
inline constexpr FuncType GdnConvSiLU = (FuncType)188;
inline constexpr FuncType GdnScanPrep = (FuncType)189;
inline constexpr FuncType GdnScan = (FuncType)190;
inline constexpr FuncType GdnGateNorm = (FuncType)191;
inline constexpr FuncType OutProjAccum = (FuncType)192;
inline constexpr FuncType QkvProj = (FuncType)193;
inline constexpr FuncType QkNormRope = (FuncType)194;
inline constexpr FuncType FullAttnPrefill = (FuncType)195;
inline constexpr FuncType FaOutProjAccum = (FuncType)196;
}

// ---- BlockClass allocation (80-95) ----
namespace node {
inline constexpr BlockClass MoeRouter      = (BlockClass)80;
inline constexpr BlockClass MoeExpert      = (BlockClass)81;
inline constexpr BlockClass CoreEpDispatch = tapid::ep::kCoreEpDispatchKind;
inline constexpr BlockClass CoreEpReturn   = tapid::ep::kCoreEpReturnKind;
inline constexpr BlockClass CoreEpCombine  = tapid::ep::kCoreEpCombineKind;
inline constexpr BlockClass GdnMixer      = (BlockClass)85;
inline constexpr BlockClass FullMixer     = (BlockClass)86;
inline constexpr BlockClass FinalNorm     = (BlockClass)87;
}

// ---- Capacity pins ----
// The full projected GDN scratch row includes qkvz, g/beta, and dimension tags.
static_assert(TOKEN_COL_CAP >= kGdnScratchWidth,
              "TOKEN_COL_CAP must hold the full 122B GDN projected scratch row");
// The routed carrier must fit one row stride.
static_assert(kCarrierWidth <= TOKEN_COL_CAP,
              "routed carrier width must fit TOKEN_COL_CAP");
// 256 routed experts + shared = 257 <= MAX_EXPERTS_PER_LAYER+1 slot capacity.
static_assert(kNumExperts == MAX_EXPERTS_PER_LAYER,
              "122B has exactly MAX_EXPERTS_PER_LAYER routed experts");
static_assert(kCarrierSlots * ROUTED_SLOT_WORDS + kCarrierPayloads * kHidden ==
                  kCarrierWidth,
              "carrier width arithmetic");
// Core capacity includes the slot-ordered combine's ten rows per input token.
// Reduced-capacity builds are useful for small GPUs. Runners must require
// input_tokens * kCarrierSlots <= kMaxTokens before starting a request.
static_assert(tapid::capacity::kMaxTokens >= kCarrierSlots,
              "core capacity must hold at least one routed token's contributions");

}  // namespace qwen35_122b

#endif  // QWEN3_5_122B_MOE_MODEL_SPEC_CUH
