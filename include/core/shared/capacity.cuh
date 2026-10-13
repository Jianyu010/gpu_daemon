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
// Both nightly capacity knobs and upstream deployment-profile aliases are
// accepted. An explicit TAPID_WORKERS takes precedence over its alias.
#ifndef TAPID_WORKERS
#ifndef TAPID_WORKERS_PER_DEVICE
#define TAPID_WORKERS_PER_DEVICE 120u
#endif
#define TAPID_WORKERS TAPID_WORKERS_PER_DEVICE
#endif
#ifndef TAPID_MAX_TOKENS
#define TAPID_MAX_TOKENS 10240u
#endif
inline constexpr uint32_t kWorkersPerDevice = TAPID_WORKERS;
inline constexpr uint32_t kThreadsPerWorker = 256u;
inline constexpr uint32_t kMaxTokens = TAPID_MAX_TOKENS;
static_assert(kWorkersPerDevice > 0 && kWorkersPerDevice <= 120,
              "WORKERS must fit the supported storage envelope");
static_assert(kMaxTokens > 0 && kMaxTokens <= 10240 && kMaxTokens % 128 == 0,
              "MAX_TOKENS must be a positive multiple of 128 up to 10240");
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
// Per-stage job envelope. Sized by the widest stage any registered model can
// tile at the N_ROWS_BUFFER carrier envelope: Qwen3.5-122B's GdnInputProj
// writes a 20612-column intermediate, so its 128x128 cost-driven tile yields
// ceil(10240/128) * ceil(20612/128) = 80 * 162 = 12960 jobs. The previous 10880
// (sized for Qwen3.6-27B's 16480-column projection, 80*129=10320) was too
// small. Must stay <= UINT16_MAX (Job.dependency_tile). Support for a wider
// model raises this cap and re-runs the gates, per project-layout convention.
inline constexpr uint32_t kMaxJobsPerStage = 16384u;

}  // namespace tapid::capacity

#endif  // CAPACITY_CUH
