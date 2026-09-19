#ifndef SOP_TEST_IDS_CUH
#define SOP_TEST_IDS_CUH

#include "tapid/registry.cuh"

// Shared only by the SOP fixture and its harness; never part of the common ops.
namespace sop_test_op {
inline constexpr FuncType StageTag{7};
}  // namespace sop_test_op

#endif  // SOP_TEST_IDS_CUH
