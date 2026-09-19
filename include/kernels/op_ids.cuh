#ifndef KERNELS_OP_IDS_CUH
#define KERNELS_OP_IDS_CUH

#include "tapid/registry.cuh"

// Common WorkerOP vocabulary. Temporary location until the Phase 3 layout move.
// Preserve the registered/wire ids; id 7 belongs only to the SOP test fixture.
namespace common_op {
inline constexpr FuncType MatrixSum{0};
inline constexpr FuncType ElemMul{1};
inline constexpr FuncType Gemm{2};
inline constexpr FuncType Softmax{3};
inline constexpr FuncType ReLU{4};
inline constexpr FuncType GELU{5};
inline constexpr FuncType SiLU{6};
inline constexpr FuncType GateUpSwiGLU{8};
inline constexpr FuncType Down{9};

static_assert(sizeof(FuncType) == sizeof(uint8_t), "worker-op ids remain one byte");
static_assert(static_cast<uint8_t>(FuncType{}) == 0u, "default worker-op id remains zero");
}  // namespace common_op

#endif  // KERNELS_OP_IDS_CUH
