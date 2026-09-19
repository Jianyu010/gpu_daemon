#ifndef KERNELS_OP_IDS_CUH
#define KERNELS_OP_IDS_CUH

#include <cstdint>

enum class FuncType : uint8_t;
enum class WeightRole : uint16_t;

// Common WorkerOP vocabulary. Temporary location until the Phase 3 layout move.
// Preserve the registered/wire ids; id 7 belongs only to the SOP test fixture.
namespace common_op {
inline constexpr FuncType MatrixSum = static_cast<FuncType>(0);
inline constexpr FuncType ElemMul = static_cast<FuncType>(1);
inline constexpr FuncType Gemm = static_cast<FuncType>(2);
inline constexpr FuncType Softmax = static_cast<FuncType>(3);
inline constexpr FuncType ReLU = static_cast<FuncType>(4);
inline constexpr FuncType GELU = static_cast<FuncType>(5);
inline constexpr FuncType SiLU = static_cast<FuncType>(6);
inline constexpr FuncType GateUpSwiGLU = static_cast<FuncType>(8);
inline constexpr FuncType Down = static_cast<FuncType>(9);

static_assert(sizeof(FuncType) == sizeof(uint8_t), "worker-op ids remain one byte");
static_assert(static_cast<uint8_t>(FuncType{}) == 0u, "default worker-op id remains zero");
}  // namespace common_op

// Shared expert-FFN weight vocabulary. These preserve the original core wire
// values while keeping concrete roles out of the substrate type definition.
namespace common_role {
inline constexpr WeightRole ExpertGate = static_cast<WeightRole>(7);
inline constexpr WeightRole ExpertUp = static_cast<WeightRole>(8);
inline constexpr WeightRole ExpertDown = static_cast<WeightRole>(9);

static_assert(sizeof(WeightRole) == sizeof(uint16_t), "weight-role ids remain two bytes");
}  // namespace common_role

#endif  // KERNELS_OP_IDS_CUH
