#ifndef KERNELS_NODE_IDS_CUH
#define KERNELS_NODE_IDS_CUH

#include <cstdint>

enum class BlockClass : uint16_t;

// Common SOP node-kind vocabulary. Temporary location until the Phase 3 layout
// move. Core's BlockClass is opaque; these name the builtin bring-up kinds that
// src/sops_builtin.cu registers (and the SOP test fixture re-registers under the
// same ids). Preserve the registered/wire ids.
namespace common_node {
inline constexpr BlockClass Legacy = static_cast<BlockClass>(0);
inline constexpr BlockClass TestA = static_cast<BlockClass>(1);
inline constexpr BlockClass TestB = static_cast<BlockClass>(2);

static_assert(sizeof(BlockClass) == sizeof(uint16_t), "node-kind ids remain two bytes");
static_assert(static_cast<uint16_t>(BlockClass{}) == 0u, "default node-kind id remains zero");
}  // namespace common_node

#endif  // KERNELS_NODE_IDS_CUH
