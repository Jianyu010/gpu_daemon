#include <type_traits>

#include "core/device_side/daemon/coordinate_daemons.cuh"

static_assert(std::is_same<decltype(&HostCommandDecoder), void (*)()>::value,
              "HostCommandDecoder must be exposed as a zero-argument daemon function");

int main() { return 0; }
