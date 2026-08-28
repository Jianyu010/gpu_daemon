#include <type_traits>

#include "buffer_types.cuh"
#include "config.cuh"
#include "device_config.cuh"

static_assert(MAX_PIPELINE_STAGES == 16, "Phase 3 D8 fixes MAX_PIPELINE_STAGES at 16");
static_assert(CMD_PAYLOAD_BYTES == 440, "32+32 PP needs four 108-byte folded sections");
static_assert(8 + 3 * sizeof(ProgramSection) == 332,
              "legacy three-section SetProgram wire ABI must remain accepted");
static_assert(CMD_QUEUE_DEPTH > 0, "HostCommandQueue must have at least one slot");
// N_DAEMON_BLOCKS == 7 (JobIssuer=0, ScoreBoardWatcher=1, CoordRequester=2,
// CoordRequestTracker=3, CoordProvider=4, CoordGrantTracker=5,
// HostCommandDecoder=6).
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

// G4 prep: lock the JobQueue layout fields the issue-time enqueue path relies on.
static_assert(std::is_same<decltype(((JobQueue*)nullptr)->capacity), uint32_t>::value,
              "JobQueue.capacity must be uint32_t");
static_assert(sizeof(((JobQueue*)nullptr)->slots) ==
                  JOBQUEUE_CAPACITY * sizeof(Slot),
              "JobQueue slots[] must match JOBQUEUE_CAPACITY (HBM budget)");

// Job carries the per-stage index used by the worker L2/L3 graph bump and the
// ScoreBoardWatcher current_stage loop.
static_assert(std::is_same<decltype(((Job*)nullptr)->stage_idx), uint8_t>::value,
              "Job.stage_idx is the per-stage index");

static_assert(std::is_same<decltype(((ScoreBoard*)nullptr)->current_stage), uint32_t>::value,
              "ScoreBoard must track the currently retiring pipeline stage");
static_assert(std::is_same<decltype(((ScoreBoard*)nullptr)->n_stages), uint32_t>::value,
              "ScoreBoard must carry the per-token pipeline stage count");
static_assert(std::is_same<
                  typename std::remove_reference<decltype(((ScoreBoard*)nullptr)->stage_snapshot[0])>::type,
                  StageDirective>::value,
              "ScoreBoard must retain the per-stage descriptor snapshot for worker params (issue #33)");

int main() { return 0; }
