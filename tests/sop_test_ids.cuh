#ifndef SOP_TEST_IDS_CUH
#define SOP_TEST_IDS_CUH

#include <cstdint>

enum class FuncType : uint8_t;

// Shared only by the SOP fixture and its harness; never part of the common ops.
namespace sop_test_op {
inline constexpr FuncType StageTag = static_cast<FuncType>(7);
}  // namespace sop_test_op

#endif  // SOP_TEST_IDS_CUH
