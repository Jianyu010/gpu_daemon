// synthetic_expert_pool.cu — see include/core/host_side/synthetic_expert_pool.cuh.
//
// The upstream-owner stand-in. Nothing in the daemon may call into this file;
// it reaches TAPID only through DeviceAgent::BindExpertPool.

#include <cstdio>

#include <cuda_runtime.h>

#include "core/host_side/synthetic_expert_pool.cuh"

namespace {

// Fill one expert matrix with a constant. cudaMemset is byte-wise and cannot
// write an arbitrary float, so this is a kernel rather than a memset.
__global__ void FillConstF32Kernel(float* dst, uint64_t n_elements, float value)
{
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n_elements; i += stride) {
        dst[i] = value;
    }
}

}  // namespace

bool SyntheticExpertPool::Create(int physical_gpu_id, uint32_t logical_device_id)
{
    Destroy();

    cudaError_t err = cudaSetDevice(physical_gpu_id);
    if (err != cudaSuccess) {
        fprintf(stderr, "[SyntheticExpertPool] cudaSetDevice(%d) failed: %s\n",
                physical_gpu_id, cudaGetErrorString(err));
        return false;
    }
    gpu_ = physical_gpu_id;

    const uint64_t elems_per_expert = (uint64_t)EXPERT_DIM_0 * (uint64_t)EXPERT_DIM_1;
    const uint64_t total_bytes      = (uint64_t)MATRIX_BYTES * N_LOCAL_EXPERT_PER_DEVICE;

    // ExpertMapLocal.offsets[] is uint32_t in ELEMENTS. At the shipped config
    // (64 x 8192 x 8192) the last offset is 4,227,858,432 -- 67M elements short
    // of wrapping. One more expert, or a wider matrix, silently truncates and
    // every job past the wrap reads another expert's weights with no fault.
    // Refuse loudly instead.
    const uint64_t last_offset = (uint64_t)(N_LOCAL_EXPERT_PER_DEVICE - 1) * elems_per_expert;
    if (last_offset > 0xFFFFFFFFull) {
        fprintf(stderr, "[SyntheticExpertPool] offset %llu elements exceeds the uint32_t "
                "ExpertMapLocal.offsets[] ABI; widen the field before growing the pool\n",
                (unsigned long long)last_offset);
        return false;
    }

    err = cudaMalloc(&base_, total_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[SyntheticExpertPool] cudaMalloc(%llu bytes) on gpu %d failed: %s\n",
                (unsigned long long)total_bytes, physical_gpu_id, cudaGetErrorString(err));
        base_ = nullptr;
        return false;
    }

    // Same expert-id layout and same constant contents as the pre-bridge
    // DeviceAgent::CreateExperts(), so existing oracles are unaffected.
    for (uint32_t i = 0; i < (uint32_t)N_LOCAL_EXPERT_PER_DEVICE; i++) {
        const uint32_t expert_id = logical_device_id * (uint32_t)N_LOCAL_EXPERT_PER_DEVICE + i;
        ids_[i]     = expert_id;
        offsets_[i] = (uint32_t)(i * elems_per_expert);   // ELEMENTS

        float* dst = static_cast<float*>(base_) + (uint64_t)i * elems_per_expert;
        FillConstF32Kernel<<<1024, 256>>>(dst, elems_per_expert, (float)expert_id);
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "[SyntheticExpertPool] fill on gpu %d failed: %s\n",
                physical_gpu_id, cudaGetErrorString(err));
        Destroy();
        return false;
    }

    printf("[SyntheticExpertPool] gpu %d: %zu experts, %.1f GiB, ids [%u..%u]\n",
           physical_gpu_id, N_LOCAL_EXPERT_PER_DEVICE,
           (double)total_bytes / (double)(1ull << 30),
           ids_[0], ids_[N_LOCAL_EXPERT_PER_DEVICE - 1]);
    return true;
}

void SyntheticExpertPool::Destroy()
{
    if (base_ != nullptr) {
        if (gpu_ >= 0) cudaSetDevice(gpu_);
        cudaFree(base_);
        base_ = nullptr;
    }
    gpu_ = -1;
    for (uint32_t i = 0; i < (uint32_t)N_LOCAL_EXPERT_PER_DEVICE; i++) {
        ids_[i]     = 0u;
        offsets_[i] = 0u;
    }
}

SyntheticExpertPool::~SyntheticExpertPool()
{
    Destroy();
}
