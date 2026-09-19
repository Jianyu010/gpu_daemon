#ifndef CAPACITY_CUH
#define CAPACITY_CUH

#include <cstdint>

// Core-owned compile-time capacity envelope. These values size persistent
// storage and choose the persistent launch shape; a model registers against
// them and static_asserts that its own shapes fit inside them.
namespace tapid::capacity {

inline constexpr uint32_t kWorkersPerDevice = 80u;
inline constexpr uint32_t kThreadsPerWorker = 256u;
inline constexpr uint32_t kMaxTokens = 10240u;
inline constexpr uint32_t kListGroupCap = kWorkersPerDevice;
inline constexpr uint32_t kMaxStagesPerNode = 7u;
inline constexpr uint32_t kMaxListsPerNode =
    kMaxStagesPerNode * kListGroupCap;
inline constexpr uint32_t kWorkerSmemBytes = 40960u;
inline constexpr uint64_t kMaxDataBlockBytes = 1ull << 30;
inline constexpr uint32_t kMaxJobsPerStage = 10880u;
inline constexpr uint32_t kMaxEdgesPerNode = kMaxStagesPerNode * kListGroupCap;

}  // namespace tapid::capacity

#endif  // CAPACITY_CUH
