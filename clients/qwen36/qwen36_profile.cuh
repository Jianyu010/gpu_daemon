#ifndef TAPID_CLIENTS_QWEN36_PROFILE_CUH
#define TAPID_CLIENTS_QWEN36_PROFILE_CUH

#include <cstdint>

// Compile-time client profile for Qwen/Qwen3.6-27B. The Python manifest
// adapter validates these constants against config.json before model load.
namespace qwen36 {

constexpr uint32_t kHiddenSize = 5120u;
constexpr uint32_t kIntermediateSize = 17408u;
constexpr uint32_t kNumHiddenLayers = 64u;
constexpr uint32_t kHeadDim = 256u;
constexpr float kRmsNormEpsilon = 1.0e-6f;

}  // namespace qwen36

#endif  // TAPID_CLIENTS_QWEN36_PROFILE_CUH
