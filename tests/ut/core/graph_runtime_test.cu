// ====================================================================
// graph_runtime_test.cu — S1 device contracts for graph instantiation.
//
// Drives tapid::graph::InitDynamicBatch and the device-local watchdog
// directly against a real, load-built dynamic graph. No daemon launch, no
// HostScheduler: InitDynamicBatch deliberately depends on nothing but the
// published group templates, the resolved NodeRuntime and a live dynamic
// graph instance, and this gate is what keeps that true.
//
// The per-tile CSR runtime this file used to pin (InitBatch / AcquireJob /
// RetireJob on GraphInstance) is retired; its group-realized replacement
// (InitDynamicBatch / AcquireDynamicJob / RetireDynamicJob) is the only
// runtime path and is covered here and in group_runtime_test.cu.
//
// Covered:
//   1. clean refusal      — an unpublished graph and an out-of-range pc reset
//                            the instance and report, as the retired InitBatch
//                            did
//   2. watchdog           — progress / stall / leak / heartbeat / bounded
//                            sweep over the dynamic graph instance
//   3. dynamic frontier   — publish / clear / republish self-consistency
// ====================================================================

#include <cassert>
#include <cstdint>
#include <cstdio>

#include <cuda_runtime.h>

#include "core/host_side/graph_builder.cuh"
#include "core/device_side/daemon/graph_orchestration.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/sop/qwen3_6_27b_dense/mlp_sop.cuh"
#include "core/shared/sop_registry.cuh"

namespace {

using tapid::graph::GraphBatchStats;
using tapid::graph::GraphInitStatus;
using tapid::graph::DeviceHealth;
using tapid::graph::HealthTracker;

#define CUDA_OK(call)                                                        \
    do {                                                                     \
        cudaError_t _rc = (call);                                            \
        if (_rc != cudaSuccess) {                                            \
            printf("CUDA error %s at %s:%d\n", cudaGetErrorString(_rc),      \
                   __FILE__, __LINE__);                                      \
            assert(false);                                                   \
        }                                                                    \
    } while (0)

// Case counter so the run_gates.sh parser gets the "N passed, M failed" line it
// looks for. An assert that fires aborts before the line is printed, which the
// runner scores as NO-VERDICT rather than a silent pass.
uint32_t g_cases_passed = 0u;
#define CASE_OK(msg) do { g_cases_passed++; printf("  [ok] %s\n", (msg)); } while (0)

// ---- device driver -------------------------------------------------------

__global__ void InitDynamicBatchKernel(
    ScoreBoard* sb, const tapid::graph::GraphProgram* graph,
    const tapid::graph::NodeRuntime* rt, uint32_t pc, int32_t epoch_id,
    GraphBatchStats* stats)
{
    tapid::graph::InitDynamicBatch(sb, graph, rt, pc, epoch_id, threadIdx.x,
                                   blockDim.x, stats);
}

__global__ void SampleHealthKernel(
    ScoreBoard** sbs, uint32_t n_sb, uint64_t now_ns, uint32_t stall_ms,
    HealthTracker* tracker, DeviceHealth* health)
{
    if (threadIdx.x != 0u) return;
    tapid::graph::SampleHealth(sbs, n_sb, now_ns, stall_ms, tracker, health);
}

// Drive the counters the watchdog reads, without a scheduler.
__global__ void SetBoardProgressKernel(
    ScoreBoard* sb, uint32_t in_use, uint32_t expected, uint32_t finished,
    int32_t epoch, uint8_t reserved_n)
{
    if (threadIdx.x != 0u) return;
    sb->in_use.store(in_use, cuda::memory_order_release);
    sb->n_jobs_expected.store(expected, cuda::memory_order_release);
    sb->n_jobs_finished.store(finished, cuda::memory_order_release);
    sb->epoch_id = epoch;
    sb->reserved_set.n = reserved_n;
}

// Stand in for a worker holding a job on this board.
__global__ void SetWorkerClaimKernel(ScoreBoard* sb, uint32_t worker, uint32_t held)
{
    if (threadIdx.x != 0u) return;
    sb->active_workers[worker] = held;
}

__global__ void SetInstanceFlagsKernel(ScoreBoard* sb, uint16_t flags)
{
    if (threadIdx.x != 0u) return;
    if (sb->dynamic_graph != nullptr) sb->dynamic_graph->flags = flags;
}

// The watchdog names stuck lists from the board's dynamic graph instance.
__global__ void SetDynamicGraphKernel(
    ScoreBoard* sb, tapid::graph::DynamicGraphInstance* instance)
{
    if (threadIdx.x != 0u) return;
    sb->dynamic_graph = instance;
}

// ---- 1. InitDynamicBatch clean refusal ------------------------------------

// An unpublished graph (null header) and an out-of-range pc must both reset the
// instance and report, exactly as the retired InitBatch did.
void TestInitDynamicBatchRefusesCleanly(ScoreBoard* d_sb, GraphBatchStats* d_stats)
{
    tapid::graph::DynamicGraphInstance* d_dynamic = nullptr;
    CUDA_OK(cudaMalloc(&d_dynamic, sizeof(tapid::graph::DynamicGraphInstance)));
    CUDA_OK(cudaMemset(d_dynamic, 0, sizeof(tapid::graph::DynamicGraphInstance)));
    SetDynamicGraphKernel<<<1, 32>>>(d_sb, d_dynamic);
    CUDA_OK(cudaDeviceSynchronize());

    // A zeroed NodeRuntime: non-null so a bad pc is distinguishable from NoGraph.
    tapid::graph::NodeRuntime* d_rt = nullptr;
    CUDA_OK(cudaMalloc(&d_rt, sizeof(tapid::graph::NodeRuntime)));
    CUDA_OK(cudaMemset(d_rt, 0, sizeof(tapid::graph::NodeRuntime)));

    // A graph header with non-null arenas but zero group nodes: pc 0 is out of
    // range by construction.
    tapid::graph::GraphProgram* d_graph = nullptr;
    tapid::graph::GroupNodeTemplate* d_group_nodes = nullptr;
    tapid::graph::ListGroupTemplate* d_groups = nullptr;
    CUDA_OK(cudaMalloc(&d_graph, sizeof(tapid::graph::GraphProgram)));
    CUDA_OK(cudaMalloc(&d_group_nodes, sizeof(tapid::graph::GroupNodeTemplate)));
    CUDA_OK(cudaMalloc(&d_groups, sizeof(tapid::graph::ListGroupTemplate)));
    tapid::graph::GraphProgram header{};
    header.entry_pc = 0u;
    header.group_nodes = d_group_nodes;
    header.groups = d_groups;
    header.n_group_nodes = 0u;
    header.n_groups = 0u;
    CUDA_OK(cudaMemcpy(d_graph, &header, sizeof(header), cudaMemcpyHostToDevice));

    // No published graph -> NoGraph, and the instance is reset.
    InitDynamicBatchKernel<<<1, 256>>>(d_sb, nullptr, d_rt, 0u, 7, d_stats);
    CUDA_OK(cudaDeviceSynchronize());
    GraphBatchStats stats{};
    CUDA_OK(cudaMemcpy(&stats, d_stats, sizeof(stats), cudaMemcpyDeviceToHost));
    assert(stats.status == GraphInitStatus::NoGraph);
    tapid::graph::DynamicGraphInstance instance{};
    CUDA_OK(cudaMemcpy(&instance, d_dynamic, sizeof(instance), cudaMemcpyDeviceToHost));
    assert(instance.n_groups == 0u && instance.n_lists == 0u);
    assert(instance.pc == INVALID_PC);

    // Out-of-range pc -> PcOutOfRange, and the instance is reset again.
    InitDynamicBatchKernel<<<1, 256>>>(d_sb, d_graph, d_rt, 0u, 8, d_stats);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(&stats, d_stats, sizeof(stats), cudaMemcpyDeviceToHost));
    assert(stats.status == GraphInitStatus::PcOutOfRange);
    CUDA_OK(cudaMemcpy(&instance, d_dynamic, sizeof(instance), cudaMemcpyDeviceToHost));
    assert(instance.n_groups == 0u && instance.n_lists == 0u);
    assert(instance.pc == INVALID_PC);

    SetDynamicGraphKernel<<<1, 32>>>(d_sb, nullptr);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaFree(d_groups));
    CUDA_OK(cudaFree(d_group_nodes));
    CUDA_OK(cudaFree(d_graph));
    CUDA_OK(cudaFree(d_rt));
    CUDA_OK(cudaFree(d_dynamic));
    CASE_OK("InitDynamicBatch: unpublished graph and out-of-range pc refused cleanly");
}

// ---- 2. Watchdog ----------------------------------------------------------

// 6. Watchdog: progress, stall, leak, heartbeat, and a bounded read-only sweep.
void TestDeviceHealthWatchdog(ScoreBoard* d_sb, GraphBatchStats* d_stats)
{
    constexpr uint32_t kStallMs = 100u;
    constexpr uint64_t kMs = 1000000ull;

    DeviceHealth* d_health = nullptr;
    HealthTracker* d_tracker = nullptr;
    ScoreBoard** d_sb_list = nullptr;
    CUDA_OK(cudaMalloc(&d_health, sizeof(DeviceHealth)));
    CUDA_OK(cudaMemset(d_health, 0, sizeof(DeviceHealth)));
    CUDA_OK(cudaMalloc(&d_tracker, sizeof(HealthTracker)));
    CUDA_OK(cudaMemset(d_tracker, 0, sizeof(HealthTracker)));
    CUDA_OK(cudaMalloc(&d_sb_list, sizeof(ScoreBoard*)));
    CUDA_OK(cudaMemcpy(d_sb_list, &d_sb, sizeof(ScoreBoard*),
                       cudaMemcpyHostToDevice));

    // Give the board a real dynamic graph instance so the stuck-list report has
    // something to name. Production acquisition and the watchdog read the
    // group-realized instance, not the retired per-tile lists.
    (void)d_stats;
    const SOP* mlp = tapid::HostSopFor((uint16_t)qwen27b_sopdev::kMlpNodeKind);
    assert(mlp != nullptr);
    const Step mlp_step{qwen27b_sopdev::kMlpNodeKind, 0u, 1u, STEP_FLAG_TERMINAL,
                        0u, {0u, 0u}};
    tapid::graph::GroupNodeStorage mlp_groups{};
    assert(tapid::graph::BuildNodeGroups(
               mlp_step, *mlp, (uint32_t)N_ROWS_BUFFER, qwen27b::kHidden,
               &mlp_groups, (uint32_t)MAX_DEVICES) == tapid::graph::GraphBuildStatus::Ok);
    tapid::graph::DynamicGraphInstance* d_dynamic = nullptr;
    CUDA_OK(cudaMalloc(&d_dynamic, sizeof(tapid::graph::DynamicGraphInstance)));
    auto upload_instance = [&](uint32_t rows) {
        static tapid::graph::DynamicGraphInstance host_instance{};
        assert(tapid::graph::InitializeDynamicGraph(
                   mlp_groups, rows, qwen27b::kHidden, &host_instance) ==
               tapid::graph::DynamicInitStatus::Ok);
        CUDA_OK(cudaMemcpy(d_dynamic, &host_instance,
                           sizeof(tapid::graph::DynamicGraphInstance),
                           cudaMemcpyHostToDevice));
        SetDynamicGraphKernel<<<1, 32>>>(d_sb, d_dynamic);
        CUDA_OK(cudaDeviceSynchronize());
    };
    upload_instance(4u);

    auto sweep = [&](uint64_t now_ns) {
        SampleHealthKernel<<<1, 32>>>(d_sb_list, 1u, now_ns, kStallMs,
                                      d_tracker, d_health);
        CUDA_OK(cudaDeviceSynchronize());
        DeviceHealth h{};
        CUDA_OK(cudaMemcpy(&h, d_health, sizeof(h), cudaMemcpyDeviceToHost));
        return h;
    };
    auto board = [&](uint32_t in_use, uint32_t exp, uint32_t fin, int32_t ep,
                     uint8_t rn) {
        SetBoardProgressKernel<<<1, 32>>>(d_sb, in_use, exp, fin, ep, rn);
        CUDA_OK(cudaDeviceSynchronize());
    };

    // A board that keeps advancing is never stalled, however long it runs.
    board(1u, 10u, 0u, 7, 4u);
    DeviceHealth h = sweep(1000ull * kMs);
    assert(h.heartbeat == 1u && h.stalled_sb_mask == 0u);
    for (uint32_t step = 1u; step <= 8u; step++) {
        board(1u, 10u, step, 7, 4u);
        h = sweep((1000ull + step * 1000ull) * kMs);   // 1 s between samples
        assert(h.stalled_sb_mask == 0u);
        assert(h.heartbeat == 1u + step);
    }

    // Stop advancing at finished == 8. The clock starts at the last sweep that
    // SAW progress — 9 s, the step-8 sample above — not at the next call, so
    // the threshold is measured from the last observed change and nothing else.
    const uint64_t frozen = 9000ull * kMs;
    h = sweep(frozen + (kStallMs / 2u) * kMs);
    assert(h.stalled_sb_mask == 0u);
    h = sweep(frozen + (kStallMs + 10u) * kMs);
    assert(h.stalled_sb_mask == 1u);
    assert(h.worst_stall_ms >= kStallMs);
    assert(h.stalled_list_id != tapid::graph::kNoStalledList);
    assert(h.contradictions == 0u);       // complete and stalled are disjoint

    // Resuming clears it on the next sweep — the watchdog reports, it does not
    // latch, and it never repairs.
    board(1u, 10u, 9u, 7, 4u);
    h = sweep(frozen + (kStallMs + 20u) * kMs);
    assert(h.stalled_sb_mask == 0u);

    // Completion is classified on the same three counters the retired
    // ScoreBoardWatcher used: in_use == 1, expected > 0, finished == expected.
    board(1u, 10u, 10u, 7, 4u);
    h = sweep(frozen + (kStallMs + 30u) * kMs);
    assert(h.complete_sb_mask == 1u);
    assert(h.stalled_sb_mask == 0u);
    assert(h.contradictions == 0u);

    // A board with no graph instance is never called stalled, however long it
    // sits: counters alone cannot tell a wedge from a legitimate wait, and a
    // retained combine window waits for seconds by design.
    {
        upload_instance(0u);   // zero rows -> no list owes work
        board(1u, 10u, 3u, 9, 4u);
        h = sweep(frozen + (kStallMs + 21u) * kMs);
        assert(h.stalled_sb_mask == 0u);
        h = sweep(frozen + (kStallMs * 4u) * kMs);
        assert(h.stalled_sb_mask == 0u);
        assert(h.stalled_list_id == tapid::graph::kNoStalledList);
    }

    // An idle board still holding ledger slabs is a leak (the shape of #41).
    board(0u, 0u, 0u, 8, 3u);
    h = sweep(frozen + (kStallMs + 40u) * kMs);
    assert(h.leaked_slab_mask == 1u);
    board(0u, 0u, 0u, 8, 0u);
    h = sweep(frozen + (kStallMs + 50u) * kMs);
    assert(h.leaked_slab_mask == 0u);

    // A board with a worker still holding one of its jobs is RUNNING, not
    // wedged, however long the body takes. The movement gate has a body that
    // deliberately sleeps 2 s per tile; without this the watchdog calls every
    // such batch stalled. Timestamps continue forward from the block above —
    // the tracker's clock is the last sweep that SAW progress, so a sweep at an
    // earlier instant would silently measure a zero-length stall.
    uint64_t t_ns = frozen + (kStallMs + 100u) * kMs;
    {
        upload_instance(4u);
        board(1u, 10u, 8u, 11, 4u);              // live instance, work outstanding
        h = sweep(t_ns);                          // records this as the last change
        assert(h.stalled_sb_mask == 0u);
        t_ns += (kStallMs + 10u) * kMs;
        h = sweep(t_ns);
        assert(h.stalled_sb_mask == 1u);          // aged out, no claim -> reported

        SetWorkerClaimKernel<<<1, 32>>>(d_sb, 3u, 1u);
        CUDA_OK(cudaDeviceSynchronize());
        t_ns += 10u * kMs;
        h = sweep(t_ns);
        assert(h.stalled_sb_mask == 0u);          // same age, claim held -> silent

        SetWorkerClaimKernel<<<1, 32>>>(d_sb, 3u, 0u);
        CUDA_OK(cudaDeviceSynchronize());
        t_ns += 10u * kMs;
        h = sweep(t_ns);
        assert(h.stalled_sb_mask == 1u);          // claim released -> reported again
    }

    // A batch gathering rows another device still owes is not this watchdog's
    // to judge: locally it looks exactly like a wedge.
    {
        SetInstanceFlagsKernel<<<1, 32>>>(
            d_sb, tapid::graph::kInstanceAwaitsArrival);
        CUDA_OK(cudaDeviceSynchronize());
        t_ns += 10u * kMs;
        h = sweep(t_ns);
        assert(h.stalled_sb_mask == 0u);
        SetInstanceFlagsKernel<<<1, 32>>>(d_sb, 0u);
        CUDA_OK(cudaDeviceSynchronize());
        t_ns += 10u * kMs;
        h = sweep(t_ns);
        assert(h.stalled_sb_mask == 1u);
    }

    // The sweep is bounded: a nullptr board list costs nothing and still beats.
    const uint64_t before = h.heartbeat;
    t_ns += 10u * kMs;
    SampleHealthKernel<<<1, 32>>>(nullptr, (uint32_t)N_SCORE_BOARD, t_ns,
                                  kStallMs, d_tracker, d_health);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(&h, d_health, sizeof(h), cudaMemcpyDeviceToHost));
    assert(h.heartbeat == before + 1u);
    assert(h.stalled_sb_mask == 0u && h.leaked_slab_mask == 0u);

    SetDynamicGraphKernel<<<1, 32>>>(d_sb, nullptr);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaFree(d_dynamic));
    CUDA_OK(cudaFree(d_sb_list));
    CUDA_OK(cudaFree(d_tracker));
    CUDA_OK(cudaFree(d_health));
    CASE_OK("watchdog: progress / stall / leak / heartbeat / bounded sweep");
}

// ---- 3. Dynamic frontier self-consistency --------------------------------

// A list published while its word is otherwise cleared must stay visible to
// DynamicFrontierPop, and the two-level summary must always agree with the
// ready words. This is the group-realized equivalent of the retired
// per-tile frontier contract: DynamicFrontierClearList carries the same
// clear-then-re-check discipline that fixed the 1024-token prefill hang.
void TestDynamicFrontierPublishClearRepublish()
{
    using tapid::graph::DynamicFrontier;

    // Drive the primitives directly on a standalone frontier so the host needs
    // no kernel launch.
    DynamicFrontier f;
    for (uint32_t w = 0u; w < tapid::graph::kDynamicFrontierWords; ++w)
        f.ready[w].store(0u, cuda::memory_order_relaxed);
    for (uint32_t w = 0u; w < tapid::graph::kDynamicFrontierSummaryWords; ++w)
        f.summary[w].store(0u, cuda::memory_order_relaxed);

    // Publish two lists in the same word, clear one, the other must survive.
    tapid::graph::DynamicFrontierPublish(f, 6u);
    tapid::graph::DynamicFrontierPublish(f, 7u);
    assert(tapid::graph::DynamicFrontierPop(f, 0u) == 6u);
    tapid::graph::DynamicFrontierClearList(f, 6u);
    // The surviving list is still published even though its word's first list
    // was cleared — the summary/ready pair must not be torn.
    assert(tapid::graph::DynamicFrontierPop(f, 0u) == 7u);

    // Re-publish the cleared list, then drain both: pop returns each exactly
    // once and then reports empty.
    tapid::graph::DynamicFrontierPublish(f, 6u);
    assert(tapid::graph::DynamicFrontierPop(f, 0u) == 6u);
    tapid::graph::DynamicFrontierClearList(f, 6u);
    assert(tapid::graph::DynamicFrontierPop(f, 0u) == 7u);
    tapid::graph::DynamicFrontierClearList(f, 7u);
    assert(tapid::graph::DynamicFrontierPop(f, 0u) == UINT32_MAX);

    CASE_OK("dynamic frontier: publish / clear / republish stays consistent");
}

}  // namespace

int main()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        printf("graph_runtime_test: no CUDA device available\n");
        return 77;
    }
    CUDA_OK(cudaSetDevice(0));
    if (!tapid::InitRegistries()) {
        printf("tapid::InitRegistries failed\n");
        return 1;
    }

    printf("graph_runtime_test\n");
    TestDynamicFrontierPublishClearRepublish();

    ScoreBoard* d_sb = nullptr;
    CUDA_OK(cudaMalloc(&d_sb, sizeof(ScoreBoard)));
    CUDA_OK(cudaMemset(d_sb, 0, sizeof(ScoreBoard)));
    GraphBatchStats* d_stats = nullptr;
    CUDA_OK(cudaMalloc(&d_stats, sizeof(GraphBatchStats)));

    TestInitDynamicBatchRefusesCleanly(d_sb, d_stats);
    TestDeviceHealthWatchdog(d_sb, d_stats);

    CUDA_OK(cudaFree(d_stats));
    CUDA_OK(cudaFree(d_sb));
    printf("graph_runtime_test: %u passed, 0 failed\n", g_cases_passed);
    return 0;
}