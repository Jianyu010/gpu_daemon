#ifndef TAPID_WEIGHTS_HOST_CUH
#define TAPID_WEIGHTS_HOST_CUH

// Host-only DenseWeight validation and packing helpers. Device TUs that only
// decode StageDirective roles include tapid/weights.cuh and do not parse the
// std::vector/std::string planning implementation.

#include <limits>
#include <string>
#include <vector>

#include "tapid/weights.cuh"

namespace tapid {

struct PlannedWeightTensor {
    WeightBinding binding{};
    uint32_t slot{DENSE_WEIGHT_SLOT_INVALID};
    const void* host_data{nullptr};
};

struct WeightPoolPlan {
    std::vector<PlannedWeightTensor> tensors;
    uint64_t used_bytes{0u};
};

inline uint64_t AlignWeightOffset(uint64_t value)
{
    const uint64_t alignment = (uint64_t)DENSE_WEIGHT_ALIGNMENT;
    return (value + alignment - 1u) / alignment * alignment;
}

inline bool ValidateWeightBinding(const WeightBinding& binding,
                                 uint64_t capacity_bytes,
                                 PlannedWeightTensor& planned,
                                 std::string* error)
{
    auto fail = [&](const char* message) {
        if (error != nullptr) *error = message;
        return false;
    };
    const TensorDesc& tensor = binding.desc;
    if (tensor.dtype != DType::F32 && tensor.dtype != DType::BF16) {
        return fail("DenseWeight accepts F32 and BF16 tensors only");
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
    const uint32_t element_bytes = DTypeBytes(tensor.dtype);
    if (element_bytes == 0u ||
        elements > std::numeric_limits<uint64_t>::max() / element_bytes ||
        tensor.nbytes != elements * element_bytes) {
        return fail("dense tensor nbytes does not match its dtype and shape");
    }
    if (tensor.offset_bytes > capacity_bytes ||
        tensor.nbytes > capacity_bytes - tensor.offset_bytes) {
        return fail("dense tensor range exceeds the bound weight arena");
    }
    const uint32_t slot = DenseWeightSlotIndex(binding.ref);
    if (slot == DENSE_WEIGHT_SLOT_INVALID) {
        return fail("dense tensor WeightRef is not directly addressable");
    }
    planned = PlannedWeightTensor{};
    planned.binding = binding;
    planned.slot = slot;
    uint64_t expected_stride = 1u;
    for (int d = (int)tensor.shape.rank - 1; d >= 0; d--) {
        if (tensor.stride.dim[d] != expected_stride) {
            return fail("dense tensor stride must describe a contiguous row-major tensor");
        }
        expected_stride *= tensor.shape.dim[d];
    }
    return true;
}

inline bool BuildWeightPoolPlan(const WeightPoolDesc& desc, uint32_t logical_id,
                                 WeightPoolPlan& out,
                                 std::string* error = nullptr)
{
    out = WeightPoolPlan{};
    auto fail = [&](const char* message) {
        if (error != nullptr) *error = message;
        out = WeightPoolPlan{};
        return false;
    };
    if (desc.base == nullptr || desc.capacity_bytes == 0u ||
        desc.bindings == nullptr || desc.n == 0u) {
        return fail("WeightPoolDesc requires base/capacity/bindings");
    }
    if (logical_id >= 64u || (desc.device_mask & (1ull << logical_id)) == 0u) {
        return fail("WeightPoolDesc device_mask excludes the selected logical device");
    }
    std::vector<uint8_t> occupied(MAX_DENSE_WEIGHT_SLOTS, 0u);
    for (uint32_t i = 0u; i < desc.n; i++) {
        PlannedWeightTensor planned{};
        if (!ValidateWeightBinding(desc.bindings[i], desc.capacity_bytes,
                                   planned, error)) {
            out = WeightPoolPlan{};
            return false;
        }
        if (occupied[planned.slot] != 0u) return fail("duplicate dense tensor WeightRef");
        occupied[planned.slot] = 1u;
        const uint64_t end = planned.binding.desc.offset_bytes +
                             planned.binding.desc.nbytes;
        if (end > out.used_bytes) out.used_bytes = end;
        out.tensors.push_back(planned);
    }
    return true;
}

inline bool BuildHostWeightPlan(const HostWeightPoolDesc& desc, uint32_t logical_id,
                                WeightPoolPlan& out,
                                std::string* error = nullptr)
{
    out = WeightPoolPlan{};
    auto fail = [&](const char* message) {
        if (error != nullptr) *error = message;
        out = WeightPoolPlan{};
        return false;
    };
    if (desc.bindings == nullptr || desc.n == 0u) {
        return fail("HostWeightPoolDesc requires bindings");
    }
    if (logical_id >= 64u || (desc.device_mask & (1ull << logical_id)) == 0u) {
        return fail("HostWeightPoolDesc device_mask excludes the selected logical device");
    }
    std::vector<uint8_t> occupied(MAX_DENSE_WEIGHT_SLOTS, 0u);
    uint64_t cursor = 0u;
    for (uint32_t i = 0u; i < desc.n; i++) {
        const HostWeightBinding& source = desc.bindings[i];
        if (source.data == nullptr) return fail("host weight tensor has null data");
        WeightBinding packed = source.binding;
        packed.desc.offset_bytes = AlignWeightOffset(cursor);
        PlannedWeightTensor planned{};
        const uint64_t cap = packed.desc.offset_bytes <= (uint64_t)WEIGHT_POOL_CAP_BYTES
                                 ? (uint64_t)WEIGHT_POOL_CAP_BYTES : 0u;
        if (!ValidateWeightBinding(packed, cap, planned, error)) {
            out = WeightPoolPlan{};
            return false;
        }
        if (occupied[planned.slot] != 0u) return fail("duplicate dense tensor WeightRef");
        occupied[planned.slot] = 1u;
        planned.host_data = source.data;
        out.tensors.push_back(planned);
        cursor = packed.desc.offset_bytes + packed.desc.nbytes;
    }
    out.used_bytes = AlignWeightOffset(cursor);
    return true;
}

}  // namespace tapid

#endif  // TAPID_WEIGHTS_HOST_CUH
