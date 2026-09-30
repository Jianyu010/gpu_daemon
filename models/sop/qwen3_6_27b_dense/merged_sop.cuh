#ifndef QWEN27B_SOPS_MERGED_SOP_CUH
#define QWEN27B_SOPS_MERGED_SOP_CUH

// Merged mixer+MLP SOP ids (ws-sopmerge; measurement-only, default OFF). These
// node kinds exist only in the merge build (TAPID_MAX_STAGES_PER_NODE >= 10),
// alongside the shipped per-half kinds.

#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"

namespace qwen27b_sopdev {

// GDN(7) + MLP(3) = 10 stages in one LinearMixer-class SOP.
inline constexpr BlockClass kGdnMlpNodeKind = (BlockClass)52;
// FA(5) + MLP(3) = 8 stages in one FullMixer-class SOP.
inline constexpr BlockClass kFaMlpNodeKind = (BlockClass)56;

}  // namespace qwen27b_sopdev

#endif  // QWEN27B_SOPS_MERGED_SOP_CUH