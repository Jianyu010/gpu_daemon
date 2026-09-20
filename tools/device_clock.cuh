#ifndef TAPID_TOOLS_DEVICE_CLOCK_CUH
#define TAPID_TOOLS_DEVICE_CLOCK_CUH

#include <cstdint>
#include <cuda_runtime.h>

// Issue #122 latency probe: device-global monotonic nanosecond clock.
// %globaltimer is a single clock domain across all SMs on Ada/Hopper, so a
// timestamp from the JobIssuer CTA is directly comparable to one from the
// SBW CTA — unlike clock64(), which is per-SM and cannot cross CTAs.
// Used only inside TAPID_TEST_PIPELINE_TRACE builds; emits no code otherwise.
__device__ __forceinline__ uint64_t TapidGlobalClockNs()
{
    uint64_t t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Issue #122 latency probe: per-SM cycle counter.
// clock64() is per-SM and only advances while THIS CTA's threads are actually
// executing on the SM. Comparing its delta against TapidGlobalClockNs's delta
// over the same interval tells us what fraction of wall time the CTA was
// scheduled. If clock64 advances ~1.5 ticks per ns of wall (1.5 GHz SM clock),
// the CTA was running flat-out; if it advances ~0 ticks, the CTA was
// descheduled by the GPU's CTA scheduler (e.g., pushed out by 100 spinning
// worker CTAs competing for the same SMs).
__device__ __forceinline__ uint64_t TapidSmClock()
{
    return clock64();
}

#endif
