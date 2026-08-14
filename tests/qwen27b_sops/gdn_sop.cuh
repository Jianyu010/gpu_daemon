#ifndef QWEN27B_SOPS_GDN_SOP_CUH
#define QWEN27B_SOPS_GDN_SOP_CUH

// Companion ids for the production and reduced numerical GDN registrations.

#include "models/qwen27b_contract.cuh"
#include "models/gdn_prefill_e2e.cuh"

namespace qwen27b_sopdev {
inline constexpr BlockClass kGdnBf16NodeKind = (BlockClass)44;
inline constexpr BlockClass kGdnE2eBf16NodeKind = (BlockClass)47;
}

#endif  // QWEN27B_SOPS_GDN_SOP_CUH
