#ifndef QWEN27B_SOPS_ROUTE_SOP_CUH
#define QWEN27B_SOPS_ROUTE_SOP_CUH

// 2-card Pipeline Parallelism boundary node for Qwen3.6-27B (dense).
// Forward every row of the layer-31 activation to logical device 1 so GPU1's
// JobIssuer can continue at layer 32 (land-!=-run over the P2P recv-ring).

#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"

namespace qwen27b_sopdev {

inline constexpr BlockClass kRouteToDev1NodeKind     = (BlockClass)53;
inline constexpr BlockClass kRouteToDev1Bf16NodeKind = (BlockClass)54;
// Synthetic-width variant (tile_k=0 -> falls back to EXPERT_DIM_0) for proving the
// 2-card route mechanism with the non-qwen bench SOPs (whose blocks are EXPERT_DIM_0-wide).
inline constexpr BlockClass kRouteToDev1BlockNodeKind = (BlockClass)55;

}  // namespace qwen27b_sopdev

#endif  // QWEN27B_SOPS_ROUTE_SOP_CUH
