#include <type_traits>

#include "core/shared/buffer_types.cuh"
#include "core/shared/config.cuh"
#include "core/host_side/host_scheduler.cuh"
#include "tapid/coordination.cuh"

static_assert(MAX_COORD_TYPE == 32, "Step 5 coord type cap must be centralized");
static_assert(MAX_CONDITION_TYPE == 32, "Step 5 condition cap must be centralized");
static_assert(MAX_ENABLED_COORDS == 16, "Step 5 enabled coordination cap must be centralized");
static_assert(COORD_URGENCY_LEVELS >= 3, "Step 5 expects fault/efficiency/background layers");
static_assert(COORD_USER_WORDS == 8, "Step 5 coordination payload wildcard must be fixed");
static_assert(MAX_HOST_SIGNAL == 16, "Step 5 host signal cap must be centralized");
static_assert(HOST_SIGNAL_PAYLOAD_WORDS >= 24, "host signal payload must fit DMA views");

static_assert((uint32_t)HostCommandType::EnableCoord == 5u,
              "EnableCoord follows SetProgram in the host command ABI");
static_assert((uint32_t)HostCommandType::DisableCoord == 6u,
              "DisableCoord follows EnableCoord in the host command ABI");
static_assert((uint32_t)HostCommandType::UpdateCoordParams == 7u,
              "UpdateCoordParams follows DisableCoord in the host command ABI");

static_assert(sizeof(EnableCoordPayload) <= CMD_PAYLOAD_BYTES, "");
static_assert(sizeof(DisableCoordPayload) <= CMD_PAYLOAD_BYTES, "");
static_assert(sizeof(UpdateCoordParamsPayload) <= CMD_PAYLOAD_BYTES, "");

static_assert(std::is_same<decltype(CoordXferBlock::bytes), uint64_t>::value, "");
static_assert(std::is_same<decltype(CoordRequest::xfer), CoordXferBlock>::value, "");
static_assert(std::is_same<decltype(CoordGrant::xfer), CoordXferBlock>::value, "");
static_assert(sizeof(CoordRequest::user) == COORD_USER_WORDS * sizeof(uint32_t), "");
static_assert(sizeof(CoordGrant::user) == COORD_USER_WORDS * sizeof(uint32_t), "");

static_assert(std::is_same<decltype(CoordProtocol::lifecycle), CoordLifecycle>::value, "");
static_assert(std::is_same<decltype(CoordSegmentPolicy::stop_at), CoordSegmentStop>::value, "");
static_assert(!std::is_member_object_pointer<decltype(&CoordSegmentPolicy::stop_at)>::value ||
                  sizeof(CoordSegmentPolicy) >= sizeof(CoordSegmentStop),
              "CoordSegmentPolicy carries target-state stop, not protocol milestone enum");

static_assert(std::is_same<decltype(HostSignalCell::state),
                           cuda::atomic<uint32_t, cuda::thread_scope_system>>::value, "");
static_assert(std::is_same<decltype(DeviceConfig::local_haq), HostSignalPool*>::value,
              "DeviceConfig must point at host-signal pool");

static_assert(std::is_same<decltype(&HostScheduler::enable_coord),
                           HostCommandResult (HostScheduler::*)(
                               const EnableCoordPayload&, std::chrono::milliseconds)>::value,
              "HostScheduler::enable_coord API shape drifted");

int main() { return 0; }
