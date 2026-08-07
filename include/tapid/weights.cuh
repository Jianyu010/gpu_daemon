#ifndef TAPID_WEIGHTS_CUH
#define TAPID_WEIGHTS_CUH

// Public host-side DenseWeight loading surface. Model adapters own checkpoint
// names and produce logical WeightRefs; TAPID validates and packs the resulting
// tensors into a device-local WeightPool before installing the model program.

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "buffer_types.cuh"

namespace tapid {

struct DenseWeightHostTensor {
    WeightRef   ref{};
    const void* data{nullptr};
    uint64_t    nbytes{0u};
    DType       dtype{DType::F32};
    Shape       shape{};
    // Logical-device bitmask. The default replicates the tensor everywhere;
    // pipeline/TP adapters may select only the devices that execute the stage.
    uint64_t    device_mask{~0ull};
};

struct DenseWeightSet {
    const DenseWeightHostTensor* tensors{nullptr};
    uint32_t n_tensors{0u};
};

struct DenseWeightPlannedTensor {
    const DenseWeightHostTensor* source{nullptr};
    uint32_t slot{DENSE_WEIGHT_SLOT_INVALID};
    uint64_t offset_bytes{0u};
    Stride stride{};
};

struct DenseWeightPlan {
    std::vector<DenseWeightPlannedTensor> tensors;
    uint64_t total_bytes{0u};
};

inline uint64_t AlignDenseWeightOffset(uint64_t value)
{
    const uint64_t alignment = (uint64_t)DENSE_WEIGHT_ALIGNMENT;
    return (value + alignment - 1u) / alignment * alignment;
}

inline bool BuildDenseWeightPlan(
    const DenseWeightSet& set,
    uint32_t logical_device,
    DenseWeightPlan& out,
    std::string* error = nullptr)
{
    out = DenseWeightPlan{};
    auto fail = [&](const std::string& message) {
        if (error != nullptr) *error = message;
        out = DenseWeightPlan{};
        return false;
    };

    if (logical_device >= 64u) return fail("logical device id exceeds device_mask width");
    if (set.n_tensors != 0u && set.tensors == nullptr) {
        return fail("non-empty DenseWeightSet has a null tensor array");
    }

    std::vector<uint8_t> occupied(MAX_DENSE_WEIGHT_SLOTS, 0u);
    uint64_t cursor = 0u;
    for (uint32_t i = 0u; i < set.n_tensors; i++) {
        const DenseWeightHostTensor& tensor = set.tensors[i];
        if ((tensor.device_mask & (1ull << logical_device)) == 0u) continue;
        if (tensor.data == nullptr) return fail("dense tensor has null host data");
        if (tensor.dtype != DType::F32) {
            return fail("first DenseWeight vertical slice accepts F32 tensors only");
        }
        if (tensor.shape.rank == 0u || tensor.shape.rank > 4u) {
            return fail("dense tensor rank must be in [1,4]");
        }

        uint64_t elements = 1u;
        for (uint32_t d = 0u; d < tensor.shape.rank; d++) {
            const uint32_t dim = tensor.shape.dim[d];
            if (dim == 0u || elements > std::numeric_limits<uint64_t>::max() / dim) {
                return fail("dense tensor shape is empty or overflows uint64");
            }
            elements *= dim;
        }
        if (elements > std::numeric_limits<uint64_t>::max() / sizeof(float) ||
            tensor.nbytes != elements * sizeof(float)) {
            return fail("dense tensor nbytes does not match its F32 shape");
        }

        const uint32_t slot = DenseWeightSlotIndex(tensor.ref);
        if (slot == DENSE_WEIGHT_SLOT_INVALID) {
            return fail("dense tensor WeightRef is not directly addressable");
        }
        if (occupied[slot] != 0u) return fail("duplicate dense tensor WeightRef");
        occupied[slot] = 1u;

        cursor = AlignDenseWeightOffset(cursor);
        if (cursor > (uint64_t)WEIGHT_POOL_CAP_BYTES ||
            tensor.nbytes > (uint64_t)WEIGHT_POOL_CAP_BYTES - cursor) {
            return fail("DenseWeightSet exceeds WEIGHT_POOL_CAP_BYTES");
        }

        DenseWeightPlannedTensor planned{};
        planned.source = &tensor;
        planned.slot = slot;
        planned.offset_bytes = cursor;
        uint64_t stride = 1u;
        for (int d = (int)tensor.shape.rank - 1; d >= 0; d--) {
            planned.stride.dim[d] = stride;
            stride *= tensor.shape.dim[d];
        }
        out.tensors.push_back(planned);
        cursor += tensor.nbytes;
    }
    out.total_bytes = AlignDenseWeightOffset(cursor);
    return true;
}

}  // namespace tapid

#endif  // TAPID_WEIGHTS_CUH
