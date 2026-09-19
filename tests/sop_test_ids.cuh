#ifndef SOP_TEST_IDS_CUH
#define SOP_TEST_IDS_CUH

#include <cstdint>

enum class FuncType : uint8_t;
enum class BlockClass : uint16_t;

// Shared only by the SOP fixture and its harness; never part of the common ops.
namespace sop_test_op {
inline constexpr FuncType StageTag = static_cast<FuncType>(7);
}  // namespace sop_test_op

// Shared only by SOP/runtime test fixtures. Production registrars and model
// contracts own their node-kind names independently; the wire ids stay fixed.
namespace sop_test_node {
inline constexpr BlockClass Legacy{0};
inline constexpr BlockClass TestA{1};
inline constexpr BlockClass TestB{2};
}  // namespace sop_test_node

#endif  // SOP_TEST_IDS_CUH
