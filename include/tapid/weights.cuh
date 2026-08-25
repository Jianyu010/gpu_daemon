#ifndef TAPID_WEIGHTS_CUH
#define TAPID_WEIGHTS_CUH

// Public DenseWeight descriptor/binding surface. Model adapters own checkpoint
// names and produce logical WeightRefs; TAPID validates and publishes their
// caller-owned device allocation behind the frozen bind_weights door.

#include <cstdint>
#include "buffer_types.cuh"

namespace tapid {

// Resolve the ordered WeightRoles carried by a DenseWeight stage. KernelParams
// is a union, so every producer uses the explicitly named final ABI word. That
// word is outside all dimension fields consumed by ApplyDimRule. The WorkerOp's
// n_weights is the count authority; role i lives in byte i, low byte first.
// SplitK may use the otherwise-free high byte for its slice count; the three
// dense-weight role bytes remain unchanged. Comm stages do not use this encoding.
__host__ __device__ inline uint32_t PackDenseWeightRoles(
    WeightRole role0,
    WeightRole role1 = WeightRole::Invalid,
    WeightRole role2 = WeightRole::Invalid)
{
    return ((uint32_t)role0) |
           ((uint32_t)role1 << 8u) |
           ((uint32_t)role2 << 16u);
}

__host__ __device__ inline uint32_t DenseWeightStageRoleSlot(
    const StageDirective& s, uint32_t weight_index = 0u)
{
    return weight_index < MAX_JOB_WEIGHTS
        ? (s.params.weights.weight_roles >> (8u * weight_index)) & 0xFFu
        : 0xFFFFFFFFu;
}

// Issue #143 Phase 1: pack/unpack the K-split factor (S) into the upper 8 bits
// of the weight_roles word. PackDenseWeightRoles uses bits 0-23 (3 roles × 8
// bits); bits 24-31 are free. S=0 or S=1 means no split (default).
__host__ __device__ inline uint32_t PackSplitK(uint32_t weight_roles, uint8_t s)
{
    return (weight_roles & 0x00FFFFFFu) | ((uint32_t)s << 24u);
}
__host__ __device__ inline uint8_t UnpackSplitK(uint32_t weight_roles)
{
    return (uint8_t)(weight_roles >> 24u);
}

// One logical tensor inside a caller-owned device allocation. This is the
// descriptor-table payload frozen in README.md: dtype/shape/stride belong to
// each tensor, and offsets are always bytes from WeightPoolDesc::base.
struct WeightBinding {
    WeightRef  ref{};
    TensorDesc desc{};
};

// Frozen facade door (#95): TAPID BORROWS a caller-owned device allocation.
// `bindings` is host descriptor metadata and is consumed during the call; `base`
// must remain alive until the scheduler is destroyed or the safe rebind window
// is used. device_mask reserves multi-device placement; this PR accepts the
// selected single logical device only.
struct WeightPoolDesc {
    void*                base{nullptr};
    uint64_t             capacity_bytes{0u};
    const WeightBinding* bindings{nullptr};
    uint32_t             n{0u};
    uint64_t             device_mask{0u};
};

// Explicit convenience input for tests/CLI adapters whose checkpoint data is
// genuinely host-resident. TAPID allocates and owns a device arena for this
// overload; real vLLM/torch integrations should use WeightPoolDesc instead.
struct HostWeightBinding {
    WeightBinding binding{};
    const void*   data{nullptr};
};

struct HostWeightPoolDesc {
    const HostWeightBinding* bindings{nullptr};
    uint32_t                 n{0u};
    uint64_t                 device_mask{0u};
};

}  // namespace tapid

#endif  // TAPID_WEIGHTS_CUH
