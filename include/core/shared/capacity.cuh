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
// GateUpSwiGLU (models/workerop/common/expert_ffn.cuh) sets the WorkerOP-wide
// maximum: A tile triple-buffered lookahead 2 + both weight tiles
// double-buffered = (3*BK*ROW + 4*BK*COL) * 4 B = 56 KiB worst case
// (EXPERT_FFN_GATEUP_SMEM_BYTES, f32 everywhere). Deliberately inside the
// A100's 64 KiB smem/L1 carveout bucket — a larger reservation would push the
// persistent kernel up a bucket and cut every other body's L1. The
// static_assert in expert_ffn.cuh keeps this constant and that value in
// lockstep.
inline constexpr uint32_t kWorkerSmemBytes = 57344u;
inline constexpr uint64_t kMaxDataBlockBytes = 1ull << 30;
inline constexpr uint32_t kMaxJobsPerStage = 10880u;
inline constexpr uint32_t kMaxEdgesPerNode = kMaxStagesPerNode * kListGroupCap;

}  // namespace tapid::capacity

#endif  // CAPACITY_CUH
