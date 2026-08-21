#include <type_traits>

#include "buffer_types.cuh"
#include "config.cuh"
#include "device_config.cuh"

static_assert(MAX_PIPELINE_STAGES == 16, "Phase 3 D8 fixes MAX_PIPELINE_STAGES at 16");
static_assert(CMD_PAYLOAD_BYTES == 336, "Phase 5b raises CMD_PAYLOAD_BYTES to 336 for MAX_SECTION_STEPS=8");
static_assert(CMD_QUEUE_DEPTH > 0, "HostCommandQueue must have at least one slot");
// N_DAEMON_BLOCKS == 8 (DataFeeder=0, ScoreBoardWatcher=1, CoordRequester=2,
// CoordRequestTracker=3, CoordProvider=4, CoordGrantTracker=5,
// HostCommandDecoder=6, JobPromoter=7).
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

// G4 prep: JobQueue layout is what JobWaitingList and PromotionQueue clone in
// Phase 3C (Tasks 9 + 11). Lock the fields the patch path relies on.
static_assert(std::is_same<decltype(((JobQueue*)nullptr)->capacity), uint32_t>::value,
              "JobQueue.capacity must be uint32_t (Phase 3C clones this layout)");
static_assert(sizeof(((JobQueue*)nullptr)->slots) ==
                  JOBQUEUE_CAPACITY * sizeof(Slot),
              "JobQueue slots[] must match JOBQUEUE_CAPACITY (Phase 3C HBM budget)");
static_assert(WAITLIST_OCCUPANCY_WORDS == 32u,
              "Issue #136 occupancy bitmap must be one 128-byte line");
static_assert(sizeof(WaitKey) == 8u,
              "Issue #136 WaitKey sidecar must remain 8 bytes");
static_assert(sizeof(WaitCounterPlane) == 1552u,
              "Issue #136 counter plane must remain 1552 bytes");

// Job carries enough self-description for ScoreBoardWatcher to evaluate the
// G4 readiness condition on a 1D mixed WaitingList — no batch index required.
static_assert(std::is_same<decltype(((Job*)nullptr)->stage_idx), uint8_t>::value,
              "Job.stage_idx is required for G4 WaitingList readiness scan");

static_assert(std::is_same<decltype(((ScoreBoard*)nullptr)->current_stage), uint32_t>::value,
              "ScoreBoard must track the currently retiring pipeline stage");
static_assert(std::is_same<decltype(((ScoreBoard*)nullptr)->n_stages), uint32_t>::value,
              "ScoreBoard must carry the per-token pipeline stage count");
static_assert(std::is_same<decltype(((ScoreBoard*)nullptr)->waiting_list), JobWaitingList>::value,
              "Each ScoreBoard must own a Phase 3C JobWaitingList");
static_assert(std::is_same<
                  typename std::remove_reference<decltype(((ScoreBoard*)nullptr)->stage_snapshot[0])>::type,
                  StageDirective>::value,
              "ScoreBoard must retain the descriptor snapshot used for stage-1+ jobs");
static_assert(std::is_same<decltype(((DeviceConfig*)nullptr)->pq), PromotionQueue**>::value,
              "DeviceConfig must expose per-worker PromotionQueue pointers");

int main() { return 0; }
