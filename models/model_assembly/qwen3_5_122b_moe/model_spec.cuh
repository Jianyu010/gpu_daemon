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
//   BlockClass 80-95, FuncType 180-199.
//
// Layer cadence: 48 layers = 36 linear_attention (GDN) + 12 full_attention,
// full_attention_interval = 4. Hidden 3072; 256 routed experts, top-8,
// moe_intermediate 1024, shared_expert_intermediate 1024.
// ====================================================================

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/shared/routed_carrier.cuh"

namespace qwen35_122b {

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
// qkvz width = k*(kdim) + 2*v*(vdim) ... measured by the loader; the activation
// envelope is fixed at 20480 by the qkvz projection.
inline constexpr uint32_t kGdnNumKHeads      = 16;
inline constexpr uint32_t kGdnNumVHeads      = 64;
inline constexpr uint32_t kGdnHeadDim        = 128;
inline constexpr uint32_t kGdnConvKernel     = 4;
inline constexpr uint32_t kGdnQkvzWidth      = 20480;  // in_proj_qkv output width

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

// ---- FuncType allocation (180-199) ----
namespace op {
inline constexpr FuncType RouterTopk  = (FuncType)180;
inline constexpr FuncType EpDispatch  = (FuncType)181;
inline constexpr FuncType EpReturn    = (FuncType)182;
inline constexpr FuncType EpCombine   = (FuncType)183;
// moe_expert reuses the dense GEMM bodies (GateUpSwiGLU, DownAccum) — no new
// FuncType; the SELF copy branch lives inside the re-used down body.
}

// ---- BlockClass allocation (80-95) ----
namespace node {
inline constexpr BlockClass MoeRouter      = (BlockClass)80;
inline constexpr BlockClass MoeExpert      = (BlockClass)81;
inline constexpr BlockClass CoreEpDispatch = (BlockClass)82;
inline constexpr BlockClass CoreEpReturn   = (BlockClass)83;
inline constexpr BlockClass CoreEpCombine  = (BlockClass)84;
}

// ---- Capacity pins ----
// The 122B GDN qkvz is 20480 wide: a DataBlock row must stride at least that.
static_assert(TOKEN_COL_CAP >= kGdnQkvzWidth,
              "TOKEN_COL_CAP must be >= 20480 for the 122B GDN qkvz");
// The routed carrier must fit one row stride.
static_assert(kCarrierWidth <= TOKEN_COL_CAP,
              "routed carrier width must fit TOKEN_COL_CAP");
// 256 routed experts + shared = 257 <= MAX_EXPERTS_PER_LAYER+1 slot capacity.
static_assert(kNumExperts == MAX_EXPERTS_PER_LAYER,
              "122B has exactly MAX_EXPERTS_PER_LAYER routed experts");
static_assert(kCarrierSlots * ROUTED_SLOT_WORDS + kCarrierPayloads * kHidden ==
                  kCarrierWidth,
              "carrier width arithmetic");
// 1024 tokens x 10 contributions == kMaxTokens under single-card {dev0}.
static_assert(tapid::capacity::kMaxTokens == 10240u,
              "G2.1 1024-token x 10 contributions assumes kMaxTokens=10240");

}  // namespace qwen35_122b

#endif  // QWEN3_5_122B_MOE_MODEL_SPEC_CUH