#ifndef QWEN27B_SOPS_MLP_SOP_CUH
#define QWEN27B_SOPS_MLP_SOP_CUH

// Qwen3.6-27B dense MLP SOP ids. This header intentionally uses only the
// public TAPID SDK plus the frozen Qwen27B contract.

#include "tapid/sop.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"

namespace qwen27b_sopdev {

inline constexpr BlockClass kMlpNodeKind = qwen27b::node::Mlp;

// Reduced-width acceptance node used to compose the seven-stage GDN output
// directly into the dense MLP in one pc-program.  It intentionally has its own
// node id because SOP registration is one descriptor per BlockClass.
inline constexpr BlockClass kMlpGdnE2eNodeKind = (BlockClass)42;
inline constexpr BlockClass kMlpBf16NodeKind = (BlockClass)46;
inline constexpr BlockClass kMlpGdnE2eBf16NodeKind = (BlockClass)49;
inline constexpr BlockClass kMlpGateTestNodeKind = (BlockClass)51;

// GDN owns 202 and 203. The MLP registers 204 as a private full-row strategy
// so RMSNorm never observes a partial column tile. Keeping this id with the
// SOP makes the two-file drop-in independent of core directive enums.
inline constexpr StageShape kMlpFullRowDirective = (StageShape)204;

}  // namespace qwen27b_sopdev

#endif  // QWEN27B_SOPS_MLP_SOP_CUH
