#ifndef MODELS_QWEN36_27B_CONFIG_CUH
#define MODELS_QWEN36_27B_CONFIG_CUH

#include <cstdint>

// Compile-time capacity envelope for the selected model.  These values size
// persistent storage or choose the persistent launch shape; runtime batches
// only select valid prefixes inside them.
namespace tapid::model_config {

inline constexpr uint32_t kWorkersPerDevice = 80u;
inline constexpr uint32_t kThreadsPerWorker = 256u;
inline constexpr uint32_t kMaxTokens = 10240u;
inline constexpr uint32_t kListGroupCap = kWorkersPerDevice;
inline constexpr uint32_t kColsPerTile = 256u;
inline constexpr uint32_t kMaxStagesPerNode = 7u;
inline constexpr uint32_t kMaxListsPerNode =
    kMaxStagesPerNode * kListGroupCap;
inline constexpr uint32_t kWorkerSmemBytes = 40960u;
inline constexpr uint64_t kMaxDataBlockBytes = 1ull << 30;

constexpr uint32_t MaxJobsPerList(uint32_t width)
{
    return kListGroupCap *
           ((width + kColsPerTile - 1u) / kColsPerTile);
}

}  // namespace tapid::model_config

#endif  // MODELS_QWEN36_27B_CONFIG_CUH
