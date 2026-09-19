#ifndef SYNTHETIC_EXPERT_POOL_CUH
#define SYNTHETIC_EXPERT_POOL_CUH

// SyntheticExpertPool — a stand-in for the upstream that really owns the weights.
//
// In deployment the expert matrices are allocated and filled by somebody else:
// vLLM, a user PyTorch script, an HF loader. That owner hands TAPID a base
// pointer plus addressing metadata and keeps the allocation. This class plays
// exactly that role for tests and self-test runs — it allocates its OWN device
// buffer, fills it, and passes {base, ids, offsets, dtype} in through
// DeviceAgent::BindExpertPool, the same door a real client uses.
//
// It is deliberately NOT a DeviceAgent member. The daemon must never synthesize
// weight contents; keeping the producer outside the agent is what makes the
// bridge the only path in.
//
// Contents match the pre-bridge CreateExperts() byte for byte: expert
// (logical_device_id * N_LOCAL_EXPERT_PER_DEVICE + i) is filled with the
// constant float(expert_id), so every oracle written against the old synthetic
// weights still holds. The fill runs on the DEVICE, so unlike CreateExperts()
// there is no 16 GiB host allocation and no 16 GiB H2D copy.

#include <cstdint>

#include "core/shared/buffer_types.cuh"   // DType
#include "core/shared/config.cuh"         // N_LOCAL_EXPERT_PER_DEVICE, EXPERT_DIM_0/1

class SyntheticExpertPool {
public:
    SyntheticExpertPool() = default;
    ~SyntheticExpertPool();

    // Owns a device allocation — copying would double-free.
    SyntheticExpertPool(const SyntheticExpertPool&)            = delete;
    SyntheticExpertPool& operator=(const SyntheticExpertPool&) = delete;

    // Allocate and fill the pool on physical_gpu_id. logical_device_id selects
    // the expert id range, matching the legacy home-device layout that
    // AllocateSharedRouterMap() assumes (expert e lives on e / N_LOCAL).
    // Returns false and leaves the object empty on any CUDA failure.
    bool Create(int physical_gpu_id, uint32_t logical_device_id);

    // Idempotent; also called by the destructor.
    void Destroy();

    bool            valid()   const { return base_ != nullptr; }
    void*           base()    const { return base_; }
    const uint32_t* ids()     const { return ids_; }
    // ELEMENTS, not bytes — the unit ExpertMapLocal.offsets[] uses (issue #71).
    const uint32_t* offsets() const { return offsets_; }
    uint32_t        count()   const { return (uint32_t)N_LOCAL_EXPERT_PER_DEVICE; }
    DType           dtype()   const { return DType::F32; }

private:
    int      gpu_{-1};
    void*    base_{nullptr};
    uint32_t ids_[N_LOCAL_EXPERT_PER_DEVICE]{};
    uint32_t offsets_[N_LOCAL_EXPERT_PER_DEVICE]{};
};

#endif  // SYNTHETIC_EXPERT_POOL_CUH
