#ifndef TAPID_RUNTIME_TENSOR_CUH
#define TAPID_RUNTIME_TENSOR_CUH

#include <cuda_bf16.h>

#include "tapid/worker_op.cuh"

namespace tapid {

__host__ __device__ inline constexpr bool RuntimeStorageDTypeSupported(DType dtype)
{
    return dtype == DType::F32 || dtype == DType::BF16;
}

// Uniform runtime-typed views for model-driven WorkerOPs. Storage is F32 or
// BF16, compute is FP32, and no caller may silently reinterpret an unsupported
// tag. The dtype branch is uniform for the whole job.
class RuntimeInput {
public:
    __device__ RuntimeInput(const void* data, DType dtype, uint64_t base = 0u)
        : data_(data), dtype_(dtype), base_(base) {}

    __device__ float operator[](uint64_t index) const
    {
        const uint64_t i = base_ + index;
        return dtype_ == DType::F32
                   ? static_cast<const float*>(data_)[i]
                   : __bfloat162float(static_cast<const __nv_bfloat16*>(data_)[i]);
    }

    __device__ RuntimeInput operator+(uint64_t offset) const
    {
        return RuntimeInput(data_, dtype_, base_ + offset);
    }

    __device__ DType dtype() const { return dtype_; }

    template <typename T>
    __device__ const T* raw_as(uint64_t offset = 0u) const
    {
        return static_cast<const T*>(data_) + base_ + offset;
    }

private:
    const void* data_;
    DType dtype_;
    uint64_t base_;
};

class RuntimeElementRef {
public:
    __device__ RuntimeElementRef(void* data, DType dtype, uint64_t index)
        : data_(data), dtype_(dtype), index_(index) {}

    __device__ RuntimeElementRef& operator=(float value)
    {
        if (dtype_ == DType::F32) static_cast<float*>(data_)[index_] = value;
        else static_cast<__nv_bfloat16*>(data_)[index_] = __float2bfloat16(value);
        return *this;
    }

    __device__ operator float() const
    {
        return dtype_ == DType::F32
                   ? static_cast<const float*>(data_)[index_]
                   : __bfloat162float(static_cast<const __nv_bfloat16*>(data_)[index_]);
    }

private:
    void* data_;
    DType dtype_;
    uint64_t index_;
};

class RuntimeOutput {
public:
    __device__ RuntimeOutput(void* data, DType dtype, uint64_t base = 0u)
        : data_(data), dtype_(dtype), base_(base) {}

    __device__ RuntimeElementRef operator[](uint64_t index) const
    {
        return RuntimeElementRef(data_, dtype_, base_ + index);
    }

    __device__ RuntimeOutput operator+(uint64_t offset) const
    {
        return RuntimeOutput(data_, dtype_, base_ + offset);
    }

private:
    void* data_;
    DType dtype_;
    uint64_t base_;
};

__device__ __forceinline__ bool RuntimeTileStorageSupported(
    const TileCtx& ctx, uint32_t required_weights)
{
    if (ctx.in_dtype != ctx.out_dtype ||
        !RuntimeStorageDTypeSupported(ctx.in_dtype)) return false;
    for (uint32_t i = 0u; i < required_weights; i++) {
        if (!RuntimeStorageDTypeSupported(ctx.weight_dtype(i))) return false;
    }
    return true;
}

}  // namespace tapid

#endif  // TAPID_RUNTIME_TENSOR_CUH
