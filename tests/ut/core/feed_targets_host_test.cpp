// feed_targets_host_test.cpp — GPU-free, PURE C++ host gate for the issue #188
// feed-target policy (FeedTargets / SelectMixerOrigin).
//
// Unlike the nvcc-built parallel_strategies_test.cu, this TU compiles with a
// plain C++17 host compiler (no CUDA toolkit, no nvcc) so the policy can be
// verified on any dev box. It includes ONLY parallel_plan.cuh — the pure §4.3
// leaf — and stubs the two empty CUDA qualifier macros that the header uses
// outside of __CUDACC__.
//
// Build + run:
//   g++ -std=c++17 -Iinclude -I. tests/ut/core/feed_targets_host_test.cpp \
//       -o build/feed_targets_host_test && ./build/feed_targets_host_test
//   (or `make feed-targets-host-test`)

#define __host__
#define __device__
#define __forceinline__ inline

#include <cstdio>
#include <cstdint>

#include "core/shared/parallel_plan.cuh"

using namespace tapid::ps;

static int g_pass = 0;
static int g_fail = 0;

static void Check(const char* name, bool ok)
{
    if (ok) { g_pass++; } else { g_fail++; printf("[FAIL] %s\n", name); }
}

static ParallelPlan Ep2()
{
    ParallelPlan p = MakeDefaultPlan();
    p.ep_group    = 0x3u;
    p.mixer_group = 0x3u;
    return p;
}

static ParallelPlan Afd2A2F()
{
    ParallelPlan p = MakeDefaultPlan();
    p.ep_group    = 0xCu;
    p.mixer_group = 0x3u;
    return p;
}

static ParallelPlan Tp2()
{
    ParallelPlan p = MakeDefaultPlan();
    p.tp_degree   = 2u;
    p.tp_group    = 0x3u;
    return p;
}

int main()
{
    // ---- FeedTargets: TP broadcast and legacy hint routing are preserved, and
    // an active mixer group becomes the (single-source) candidate set. ----
    Check("feed: legacy no-EP returns the hint device",
          FeedTargets(MakeDefaultPlan(), 0u) == 0x1u &&
          FeedTargets(MakeDefaultPlan(), 3u) == 0x8u);
    Check("feed: TP returns the whole group regardless of hint",
          FeedTargets(Tp2(), 0u) == 0x3u && FeedTargets(Tp2(), 99u) == 0x3u);
    Check("feed: EP2 (mixers 0/1) returns the mixer group",
          FeedTargets(Ep2(), 0u) == 0x3u);
    Check("feed: AFD (mixers 0/1, F 2/3) returns mixers only, never F-only ranks",
          FeedTargets(Afd2A2F(), 2u) == 0x3u && FeedTargets(Afd2A2F(), 0u) == 0x3u);

    // ---- SelectMixerOrigin: deterministic round-robin, shortest-queue, and
    // mask validation against the active rank count. ----
    const uint32_t flat[4] = {0u, 0u, 0u, 0u};
    Check("origin: round-robin cursor 0 -> dev0",
          SelectMixerOrigin(0x3u, 2u, flat, 0u) == 0u);
    Check("origin: round-robin cursor 1 -> dev1",
          SelectMixerOrigin(0x3u, 2u, flat, 1u) == 1u);
    Check("origin: round-robin cursor 2 wraps -> dev0",
          SelectMixerOrigin(0x3u, 2u, flat, 2u) == 0u);

    const uint32_t skew[4] = {3u, 0u, 0u, 0u};
    Check("origin: shortest queue beats the round-robin start (any cursor)",
          SelectMixerOrigin(0x3u, 2u, skew, 0u) == 1u &&
          SelectMixerOrigin(0x3u, 2u, skew, 1u) == 1u);

    Check("origin: single candidate always chosen",
          SelectMixerOrigin(0x2u, 2u, flat, 0u) == 1u &&
          SelectMixerOrigin(0x2u, 2u, flat, 3u) == 1u);

    Check("origin: out-of-range mask bit discarded (dev2/dev3 with active=2)",
          SelectMixerOrigin(0xCu, 2u, flat, 0u) == (uint32_t)MAX_DEVICES);
    Check("origin: out-of-range bit discarded but in-range bit survives",
          SelectMixerOrigin(0x9u, 2u, flat, 0u) == 0u);

    Check("origin: empty candidate set -> MAX_DEVICES",
          SelectMixerOrigin(0x0u, 2u, flat, 0u) == (uint32_t)MAX_DEVICES);

    printf("feed_targets_host_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}