#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define TAPID_EP_HD __host__ __device__
#else
#define TAPID_EP_HD
#endif

namespace tapid::ep {
// Stateless selection from a *per-firing snapshot*. Row/slot identities are
// unchanged between count and scatter. A new high-id replica can receive work;
// one expert contribution still goes to exactly one owner.
TAPID_EP_HD inline bool SelectReplica(uint32_t mask, uint32_t row, uint32_t slot,
                                     uint32_t expert, uint32_t origin,
                                     uint32_t* owner)
{
    if (mask == 0u || owner == nullptr) return false;
    uint32_t count = 0;
    for (uint32_t bits = mask; bits; bits &= bits - 1u) ++count;
    uint32_t key = row ^ (expert * 0x9e3779b9u) ^ (slot * 0x85ebca6bu) ^
                   (origin * 0xc2b2ae35u);
    key ^= key >> 16; key *= 0x7feb352du;
    key ^= key >> 15; key *= 0x846ca68bu; key ^= key >> 16;
    uint32_t ordinal = key % count;
    for (uint32_t d = 0; d < 32u; ++d) {
        if ((mask & (1u << d)) && ordinal-- == 0u) { *owner = d; return true; }
    }
    return false;
}
} // namespace tapid::ep
#undef TAPID_EP_HD
