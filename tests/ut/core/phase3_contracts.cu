#include <type_traits>

#include "core/shared/buffer_types.cuh"
#include "core/shared/config.cuh"
#include "core/shared/device_config.cuh"
#include "core/device_side/daemon/graph_orchestration.cuh"

static_assert(MAX_PIPELINE_STAGES == 16, "Phase 3 D8 fixes MAX_PIPELINE_STAGES at 16");
static_assert(CMD_PAYLOAD_BYTES == 440, "32+32 PP needs four 108-byte folded sections");
static_assert(8 + 3 * sizeof(ProgramSection) == 332,
              "legacy three-section SetProgram wire ABI must remain accepted");
static_assert(CMD_QUEUE_DEPTH > 0, "HostCommandQueue must have at least one slot");
// N_DAEMON_BLOCKS == 6 (JobIssuer=0, CoordRequester=1, CoordRequestTracker=2,
// CoordProvider=3, CoordGrantTracker=4, HostCommandDecoder=5). S5c removed the
// JobPromoter: workers take work off the graph ready frontier, so there is no
// waiting list to promote from. Review 1.5 retired the issue #190
// DecodeLoopDaemon block (the head-completion seam closes the decode loop).
// No longer a global config constant — moved to a local constexpr in device_agent.cu
// to emphasize it is an implementation detail of the kernel dispatch table, not a
// user-facing config parameter. The count is enforced by the explicit role assignments
// in the omni_entry if-chain.

static_assert(std::is_trivially_copyable<StageDirective>::value,
              "StageDirective must be payload-copyable between host and device");
static_assert(std::is_trivially_copyable<SetPipelinePayload>::value,
              "SetPipelinePayload must be payload-copyable between host and device");
static_assert(sizeof(SetPipelinePayload) <= CMD_PAYLOAD_BYTES,
              "SET_PIPELINE payload must fit the fixed host command payload");

static_assert(sizeof(((HostCommand*)nullptr)->payload) == CMD_PAYLOAD_BYTES,
              "HostCommand payload bytes must match CMD_PAYLOAD_BYTES");
static_assert(sizeof(((HostCommandQueue*)nullptr)->slots) ==
                  CMD_QUEUE_DEPTH * sizeof(HostCommand),
              "HostCommandQueue must expose CMD_QUEUE_DEPTH command slots");

static_assert(std::is_same<decltype(((Job*)nullptr)->accumulate), uint8_t>::value,
              "Job.accumulate is the D13 atomicAdd/plain-store selector");

// G8: barrier-free depth cap visible at validation site. Value chosen for
// matmul -> (act fused-chain) -> matmul pattern; see G8 in IMPLEMENTATION_PLAN.
static_assert(MAX_BARRIER_FREE_DEPTH >= 1,
              "MAX_BARRIER_FREE_DEPTH must allow at least one barrier-free stage");
static_assert(MAX_BARRIER_FREE_DEPTH <= MAX_PIPELINE_STAGES,
              "MAX_BARRIER_FREE_DEPTH cannot exceed total pipeline stages");

// S5c: the JobQueue / JobWaitingList / PromotionQueue layout contracts are gone
// with the structures. A Job is no longer stored anywhere — JobIssuer publishes
// one prototype per stage and the worker derives the rest — so the surviving
// contract is on the Job itself, not on a ring that holds it.
static_assert(std::is_same<decltype(((Job*)nullptr)->stage_idx), uint8_t>::value,
              "Job.stage_idx maps a job back to its graph list (stage, row group)");

static_assert(std::is_same<decltype(((ScoreBoard*)nullptr)->n_stages), uint32_t>::value,
              "ScoreBoard must carry the per-token pipeline stage count");
static_assert(std::is_same<decltype(((ScoreBoard*)nullptr)->dynamic_graph),
                           tapid::graph::DynamicGraphInstance*>::value,
              "Each ScoreBoard owns the group-realized graph instance that replaced its WaitList");
static_assert(std::is_same<
                  typename std::remove_reference<decltype(((ScoreBoard*)nullptr)->stage_directive[0])>::type,
                  StageDirective>::value,
              "ScoreBoard must retain the stage directives BuildTileCtx reads params from");
static_assert(std::is_same<decltype(((DeviceConfig*)nullptr)->node_rt),
                           tapid::graph::NodeRuntime*>::value,
              "DeviceConfig exposes the per-ScoreBoard node runtime workers derive from");

int main() { return 0; }
