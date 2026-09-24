#ifndef QWEN27B_SOPS_GDN_SOP_CUH
#define QWEN27B_SOPS_GDN_SOP_CUH

// Companion ids for the production and reduced numerical GDN registrations.

#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/workerop/qwen3_6_27b_dense/gdn_prefill_e2e.cuh"

namespace qwen27b_sopdev {
inline constexpr BlockClass kGdnBf16NodeKind = (BlockClass)44;
inline constexpr BlockClass kGdnE2eBf16NodeKind = (BlockClass)47;
inline constexpr BlockClass kGdnTp2NodeKind = (BlockClass)67;
inline constexpr BlockClass kGdnTp4NodeKind = (BlockClass)76;
}

#endif  // QWEN27B_SOPS_GDN_SOP_CUH
