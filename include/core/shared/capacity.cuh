#ifndef CAPACITY_CUH
#define CAPACITY_CUH

#include <cstdint>

// Core-owned compile-time capacity envelope. These values size persistent
// storage and choose the persistent launch shape; a model registers against
// them and static_asserts that its own shapes fit inside them.
namespace tapid::capacity {

// Persistent worker CTAs per device. The launch grid is this plus
// N_DAEMON_BLOCKS, and it must stay strictly below the device SM count:
// measured on gpu_node (L20X, 132 SMs), 80/120/122/124 all run, while 126
// (grid == 132 == SM count) and 132 hang. See the residency guard in
// src/core/host_side/device_agent.cu, and issue #184 for making this
// runtime-derived instead of compile-time.
// TAPID_WORKERS_PER_DEVICE overrides it for measurement builds only (worker-size
// W2, docs/results/2026-09-29-worker-size.md); the shipped value is 120.
#ifdef TAPID_WORKERS_PER_DEVICE
inline constexpr uint32_t kWorkersPerDevice = TAPID_WORKERS_PER_DEVICE;
#else
inline constexpr uint32_t kWorkersPerDevice = 120u;
#endif
inline constexpr uint32_t kThreadsPerWorker = 256u;
inline constexpr uint32_t kMaxTokens = 10240u;
// TAPID_LIST_GROUP_CAP (measurement builds only, worker-size W2): keep the
// row-group granularity at the shipped 120 while the worker count changes, so
// non-GEMM tilings and the per-stage job count stay within kMaxJobsPerStage.
#ifdef TAPID_LIST_GROUP_CAP
inline constexpr uint32_t kListGroupCap = TAPID_LIST_GROUP_CAP;
#else
inline constexpr uint32_t kListGroupCap = kWorkersPerDevice;
#endif
// TAPID_MAX_STAGES_PER_NODE (measurement builds only, ws-sopmerge): the merged
// GDN+MLP SOP has 10 stages, so a merge build raises this to >= 10. The shipped
// value is 7; every array the graph builder sizes by this constant grows with it.
#ifdef TAPID_MAX_STAGES_PER_NODE
inline constexpr uint32_t kMaxStagesPerNode = TAPID_MAX_STAGES_PER_NODE;
#else
inline constexpr uint32_t kMaxStagesPerNode = 7u;
#endif
// Dynamic-smem reservation of the persistent worker launch (omni_entry).
// The value is OWNED by the models tree: it must equal the largest dynamic
// smem demand of any registered WorkerOP body, and that body's static_assert
// against this constant fails the build if the two drift apart (which is how
// a body growing past the reservation surfaces — never as a runtime
// under-reservation). Size/sizing rationale lives with the body that sets
// the maximum, not here.
inline constexpr uint32_t kWorkerSmemBytes = 57344u;
inline constexpr uint64_t kMaxDataBlockBytes = 1ull << 30;
inline constexpr uint32_t kMaxJobsPerStage = 10880u;

}  // namespace tapid::capacity

#endif  // CAPACITY_CUH
