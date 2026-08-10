#ifndef QWEN27B_SOPS_GDN_SOP_CUH
#define QWEN27B_SOPS_GDN_SOP_CUH

// tests/qwen27b_sops/gdn_sop.cuh — companion header for gdn_sop.cu.
// Public SDK headers only — the boundary lint scans this directory.

#include "tapid/sop.cuh"   // BlockClass, FuncType

namespace qwen27b_sopdev {

// GDN LinearMixer SOP node kind.  50..54 are available.
inline constexpr BlockClass kGdnNodeKind = (BlockClass)50;

}  // namespace qwen27b_sopdev

#endif  // QWEN27B_SOPS_GDN_SOP_CUH
