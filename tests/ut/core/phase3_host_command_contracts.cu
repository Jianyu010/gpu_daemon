#include <chrono>
#include <type_traits>
#include <vector>

#include "core/host_side/host_scheduler.cuh"

static_assert(std::is_same<
                  decltype(std::declval<DeviceAgent>().SendCommand(
                      HostCommandType::SetPipeline,
                      static_cast<const void*>(nullptr),
                      size_t{0},
                      std::chrono::milliseconds{1})),
                  HostCommandResult>::value,
              "DeviceAgent::SendCommand must return a status-bearing command result");

static_assert(std::is_same<
                  decltype(std::declval<HostScheduler>().set_pipeline(
                      std::declval<const std::vector<StageDirective>&>(),
                      std::chrono::milliseconds{1})),
                  HostCommandResult>::value,
              "HostScheduler::set_pipeline must fan out a status-bearing command");

static_assert(std::is_same<
                  decltype(std::declval<HostScheduler>().update_directive(
                      uint32_t{0},
                      std::declval<const StageDirective&>(),
                      std::chrono::milliseconds{1})),
                  HostCommandResult>::value,
              "HostScheduler::update_directive must fan out a status-bearing command");

static_assert(std::is_same<
                  decltype(std::declval<const DeviceAgent>().HasUnissuedInput()),
                  bool>::value,
              "DeviceAgent::HasUnissuedInput must be const and return bool");

int main() { return 0; }
