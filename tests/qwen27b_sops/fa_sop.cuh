#ifndef QWEN27B_SOPS_FA_SOP_CUH
#define QWEN27B_SOPS_FA_SOP_CUH

// Companion ids for the production and reduced numerical FA registrations.

#include "models/qwen27b_contract.cuh"
#include "models/fa_prefill_e2e.cuh"

namespace qwen27b_sopdev {
inline constexpr BlockClass kFaBf16NodeKind = (BlockClass)45;
inline constexpr BlockClass kFaE2eBf16NodeKind = (BlockClass)48;
}

#endif  // QWEN27B_SOPS_FA_SOP_CUH
