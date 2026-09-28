#ifndef CAPACITY_CUH
#define CAPACITY_CUH

#include <cstdint>

// Core-owned compile-time capacity envelope. These values size persistent
// storage and choose the persistent launch shape; a model registers against
// them and static_asserts that its own shapes fit inside them.
namespace tapid::capacity {

// Persistent worker CTAs per device. The launch grid is this plus
// N_DAEMON_BLOCKS (7 since the issue #190 decode daemon), and it must stay
// strictly below the device SM count: measured on gpu_node (L20X, 132 SMs),
// 80/120/122/124 all run, while 126 (grid == 132 == SM count) and 132 hang.
// See the residency guard in src/core/host_side/device_agent.cu, and issue
// #184 for making this runtime-derived instead of compile-time.
//
// 99 sizes for the A100 cloud node (108 SMs): 99 + 7 = 106 = 108 - 2, exactly
// the N_OMNI_LAUNCH_SM_HEADROOM boundary. It also fits gpu_node (106 <= 130).
// If an A100 run still hangs at launch, drop to 98 and re-measure — the
// residency guard turns the mismatch into a fail-fast error, not a hang.
inline constexpr uint32_t kWorkersPerDevice = 99u;
inline constexpr uint32_t kThreadsPerWorker = 256u;
// Carrier envelope row capacity. 2560 = 20 x 128 keeps the row count a
// multiple of the private 128-row micro-tile used by the body
// implementations (a non-multiple like 2500 would break the tiling).
// Lowered from 10240 (2026-09-22): the vLLM-integration workloads stay at
// or below ~2500 prompt tokens, and every DataBlock scales with this row
// count (680 -> 170 MiB each; the 24-block pool drops ~12.3 GiB), which
// matters on the nearly-full 80 GB A100.
inline constexpr uint32_t kMaxTokens = 2560u;
inline constexpr uint32_t kListGroupCap = kWorkersPerDevice;
inline constexpr uint32_t kMaxStagesPerNode = 7u;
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
