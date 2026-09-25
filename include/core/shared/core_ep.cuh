#ifndef CORE_EP_CUH
#define CORE_EP_CUH

#include "core/shared/buffer_types.cuh"

// Core-owned EP communication vocabulary. Model contracts may alias these
// node kinds, but core owns the stable ids and the routed-carrier plumbing.
namespace tapid::ep {
inline constexpr BlockClass kCoreEpDispatchKind = (BlockClass)82;
inline constexpr BlockClass kCoreEpReturnKind   = (BlockClass)83;
inline constexpr BlockClass kCoreEpCombineKind  = (BlockClass)84;

// FuncType 160-179 is reserved for core communication ops. Each pack/return
// operation uses count, prefix, and scatter bodies; combine has consume + emit.
inline constexpr FuncType kCoreEpDispatchCountOp   = (FuncType)162;
inline constexpr FuncType kCoreEpDispatchPrefixOp  = (FuncType)163;
inline constexpr FuncType kCoreEpDispatchScatterOp = (FuncType)164;
inline constexpr FuncType kCoreEpReturnCountOp     = (FuncType)165;
inline constexpr FuncType kCoreEpReturnPrefixOp    = (FuncType)166;
inline constexpr FuncType kCoreEpReturnScatterOp   = (FuncType)167;
inline constexpr FuncType kCoreEpCombineOp         = (FuncType)168;
inline constexpr FuncType kCoreEpEmitOp            = (FuncType)169;

// Buckets cover routed expert ids [0, 255], shared 256, and SELF 257.
inline constexpr uint32_t kExpertBucketCount =
    (uint32_t)MAX_EXPERTS_PER_LAYER + 2u;
}  // namespace tapid::ep

#endif  // CORE_EP_CUH
