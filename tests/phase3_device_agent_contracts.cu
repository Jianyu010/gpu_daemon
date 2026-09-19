#include <type_traits>

#include "core/host_side/device_agent.cuh"

static_assert(std::is_same<decltype(std::declval<DeviceAgent>().GetDevicePipeline()),
                           PipelineDescriptor*>::value,
              "DeviceAgent must expose the device-visible PipelineDescriptor pointer");
static_assert(std::is_same<decltype(std::declval<DeviceAgent>().GetDeviceHCQ()),
                           HostCommandQueue*>::value,
              "DeviceAgent must expose the device-visible HostCommandQueue pointer");
static_assert(std::is_same<decltype(std::declval<DeviceAgent>().GetDeviceBatchContext()),
                           BatchContext*>::value,
              "DeviceAgent must expose the device-visible BatchContext pointer");

int main() { return 0; }
