#ifndef QWEN27B_SOPS_FA_SOP_CUH
#define QWEN27B_SOPS_FA_SOP_CUH

// Companion ids for the production and reduced numerical FA registrations.

#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/workerop/qwen3_6_27b_dense/fa_prefill_e2e.cuh"

namespace qwen27b_sopdev {
inline constexpr BlockClass kFaBf16NodeKind = (BlockClass)45;
inline constexpr BlockClass kFaE2eBf16NodeKind = (BlockClass)48;
inline constexpr BlockClass kFaTp2NodeKind = (BlockClass)68;
inline constexpr BlockClass kFaTp4NodeKind = (BlockClass)77;
}

#endif  // QWEN27B_SOPS_FA_SOP_CUH
