// Phase 4 — static contract checks.
// Compiled without a GPU device: verifies API shapes and struct layout only.

#include <chrono>
#include <type_traits>

#include "core/host_side/host_scheduler.cuh"
#include "core/shared/buffer_types.cuh"

// -----------------------------------------------------------------------
// RuntimeConfig / ConfigField / UpdateConfigPayload must exist in buffer_types.cuh
// -----------------------------------------------------------------------

static_assert(sizeof(UpdateConfigPayload) <= CMD_PAYLOAD_BYTES,
              "UpdateConfigPayload must fit in HostCommand payload");

static_assert(alignof(UpdateConfigPayload) <= alignof(uint64_t),
              "UpdateConfigPayload alignment must be sane");

// All five fields exist and are uint32_t
static_assert(std::is_same<decltype(RuntimeConfig::hotspot_sb_threshold),  uint32_t>::value, "");
static_assert(std::is_same<decltype(RuntimeConfig::nanosleep_poll_delay_ns), uint32_t>::value, "");
static_assert(std::is_same<decltype(RuntimeConfig::nanosleep_slot_wait_ns),  uint32_t>::value, "");
static_assert(std::is_same<decltype(RuntimeConfig::provider_idle_retract_iters), uint32_t>::value, "");
static_assert(std::is_same<decltype(RuntimeConfig::omni_retry_limit),        uint32_t>::value, "");
static_assert(std::is_same<decltype(RuntimeConfig::frontier_priority_policy), uint32_t>::value, "");

// ConfigField enum values
static_assert((uint32_t)ConfigField::HotspotSbThreshold      == 0u, "");
static_assert((uint32_t)ConfigField::NanosleepPollDelayNs    == 1u, "");
static_assert((uint32_t)ConfigField::NanosleepSlotWaitNs     == 2u, "");
static_assert((uint32_t)ConfigField::ProviderIdleRetractIters == 3u, "");
static_assert((uint32_t)ConfigField::OmniRetryLimit          == 4u, "");
static_assert((uint32_t)ConfigField::FrontierPriorityPolicy  == 10u, "");

// HostCommandType::UpdateConfig = 3 must still hold
static_assert((uint32_t)HostCommandType::UpdateConfig == 3u,
              "UpdateConfig ordinal is part of the command protocol");

// -----------------------------------------------------------------------
// DeviceAgent::GetDeviceRtCfg must exist and return RuntimeConfig*
// -----------------------------------------------------------------------
static_assert(std::is_same<
                  decltype(std::declval<const DeviceAgent>().GetDeviceRtCfg()),
                  RuntimeConfig*>::value,
              "DeviceAgent::GetDeviceRtCfg must return RuntimeConfig*");

// -----------------------------------------------------------------------
// HostScheduler::update_config must fan out a status-bearing command result
// -----------------------------------------------------------------------
static_assert(std::is_same<
                  decltype(std::declval<HostScheduler>().update_config(
                      ConfigField::NanosleepPollDelayNs,
                      uint32_t{128},
                      std::chrono::milliseconds{1})),
                  HostCommandResult>::value,
              "HostScheduler::update_config must return HostCommandResult");

// -----------------------------------------------------------------------
// DeviceConfig must carry rt_cfg
// -----------------------------------------------------------------------
static_assert(std::is_same<decltype(DeviceConfig::rt_cfg), RuntimeConfig*>::value,
              "DeviceConfig must have RuntimeConfig* rt_cfg");

int main() { return 0; }
