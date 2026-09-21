// ====================================================================
// graph_runtime_test.cu — S1 device contracts for graph instantiation.
//
// Drives tapid::graph::InitBatch directly against a real, load-built
// two-layer Qwen MLP graph. No daemon launch, no HostScheduler: InitBatch
// deliberately depends on nothing but the published templates and a
// resolved slab array, and this gate is what keeps that true.
//
// Covered:
//   1. transactional upload   — a rejected build/envelope leaves the
//                               previously published graph live
//   2. per-ScoreBoard reset   — a dirty instance is fully re-initialized
//   3. roots after headers    — every published bit names a formed list
//   4. zero-job propagation   — row groups past the batch retire
//                               recursively at init, releasing successors
//   5. exact job accounting   — the graph total reproduces the tile plans
//                               computed at the ACTUAL batch shape
// ====================================================================

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <cuda_runtime.h>

#include "core/host_side/graph_builder.cuh"
#include "core/device_side/daemon/graph_orchestration.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/sop/qwen3_6_27b_dense/mlp_sop.cuh"
#include "core/shared/sop_registry.cuh"

namespace {

using tapid::graph::DependencyList;
using tapid::graph::GraphBatchStats;
using tapid::graph::GraphBuildStatus;
using tapid::graph::GraphInitStatus;
using tapid::graph::GraphProgram;
using tapid::graph::GraphProgramHost;
using tapid::graph::DeviceHealth;
using tapid::graph::HealthTracker;
using tapid::graph::ListTemplate;
using tapid::graph::Retire;
using tapid::graph::WorkerCtx;

#define CUDA_OK(call)                                                        \
    do {                                                                     \
        cudaError_t _rc = (call);                                            \
        if (_rc != cudaSuccess) {                                            \
            printf("CUDA error %s at %s:%d\n", cudaGetErrorString(_rc),      \
                   __FILE__, __LINE__);                                      \
            assert(false);                                                   \
        }                                                                    \
    } while (0)

// The legacy per-tile CSR runtime cannot template the 10240-row carrier;
// exercise it at the same legacy envelope graph_builder_test uses.
constexpr uint32_t kLegacyRows = 1024u;
constexpr uint32_t kLegacyRowGroups = kLegacyRows / (uint32_t)ROW_DIM_PER_BLOCK;
constexpr uint32_t kThreads = 256u;
// One acquirer CTA per worker slot. Previously hardcoded 88 (80 workers + the
// old 8-block daemon table); it now tracks kWorkersPerDevice so the acquisition
// grid follows a worker-count change without restating the count.
constexpr uint32_t kWorkerCtas = tapid::capacity::kWorkersPerDevice;

// Test-local stand-in for "some op with the Identity dim rule sitting in a
// StageShape::Uniform stage". TestTransactionalBuildAndEnvelope needs that
// combination to exercise inherited-width marking with COL_DIM_PER_BLOCK
// tiling; qwen27b::op::RmsNorm used to serve as that stand-in, but its
// registered descriptor (qwen27b::desc::RmsNorm) declares
// StageShape::RowReduce, so since 6ffcb34 (registry-derived row-reduce
// tiling) UniformPlan gives it a single full-row column group instead of the
// COL_DIM_PER_BLOCK split this test is checking. Register a dedicated op
// with the same arity/dep/dim_rule as RmsNorm but StageShape::Uniform, so
// only the shape differs.
__device__ bool TestIdentityUniformBody(tapid::TileCtx&) { return true; }
constexpr FuncType kIdentityUniformOp = static_cast<FuncType>(126);
constexpr tapid::KernelDescriptor TEST_IDENTITY_UNIFORM_DESC{
    1u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u, 128u, 0u, 0u};
REGISTER_WORKER_OP(graph_runtime_test_identity_uniform_worker,
                   kIdentityUniformOp, TestIdentityUniformBody,
                   TEST_IDENTITY_UNIFORM_DESC);

// Case counter so the run_gates.sh parser gets the "N passed, M failed" line it
// looks for. An assert that fires aborts before the line is printed, which the
// runner scores as NO-VERDICT rather than a silent pass.
uint32_t g_cases_passed = 0u;
#define CASE_OK(msg) do { g_cases_passed++; printf("  [ok] %s\n", (msg)); } while (0)

// ---- device driver -------------------------------------------------------

__global__ void InitBatchKernel(
    ScoreBoard* sb, const GraphProgram* graph, uint32_t pc, uint32_t rows,
    uint32_t input_cols, int32_t epoch_id, DataBlock* const* slabs,
    uint32_t n_slabs, GraphBatchStats* stats)
{
    tapid::graph::InitBatch(sb, graph, pc, rows, input_cols, epoch_id, slabs,
                            n_slabs, threadIdx.x, blockDim.x, stats);
}

// Writes junk into every instance field a fresh batch must clear, so the
// reset contract cannot pass by accident on zeroed memory.
__global__ void DirtyInstanceKernel(ScoreBoard* sb)
{
    for (uint32_t i = threadIdx.x; i < tapid::capacity::kMaxListsPerNode;
         i += blockDim.x) {
        DependencyList& L = sb->graph.lists[i];
        L.next_tile.store(7u + i, cuda::memory_order_relaxed);
        L.n_jobs_finished.store(13u, cuda::memory_order_relaxed);
        L.deps.store(99u, cuda::memory_order_relaxed);
        L.n_jobs_expected = 4242u;
        L.tmpl_id = 1234u;
        L.out = (DataBlock*)0x1;
        for (uint32_t k = 0u; k < (uint32_t)MAX_JOB_INPUTS; k++)
            L.in[k] = (DataBlock*)0x1;
    }
    for (uint32_t w = threadIdx.x; w < tapid::graph::kFrontierWords;
         w += blockDim.x) {
        sb->graph.frontier.ready[w].store(0xFFFFFFFFu, cuda::memory_order_relaxed);
    }
    if (threadIdx.x == 0u) {
        sb->graph.pc = 4242u;
        sb->graph.n_lists = 4242u;
        sb->graph.n_jobs_finished.store(77u, cuda::memory_order_relaxed);
    }
}

// Reads the PUBLISHED header (not the host copy) and validates every node's
// list/edge range against the header's own extents. A header published while
// its arenas were half-written would fail here.
__global__ void ValidatePublishedGraphKernel(
    const GraphProgram* graph, uint32_t* ok, uint32_t* n_nodes_out)
{
    if (threadIdx.x != 0u) return;
    *n_nodes_out = graph->n_nodes;
    if (graph->nodes == nullptr || graph->lists == nullptr) { *ok = 0u; return; }
    for (uint32_t n = 0u; n < graph->n_nodes; n++) {
        const tapid::graph::GraphNodeTemplate& node = graph->nodes[n];
        if (node.list_off + node.list_count > graph->n_lists ||
            node.succ_off + node.succ_count > graph->n_edges) { *ok = 0u; return; }
        for (uint32_t i = 0u; i < node.list_count; i++) {
            const ListTemplate& T = graph->lists[node.list_off + i];
            if (T.tmpl_id != node.list_off + i) { *ok = 0u; return; }
            if (T.succ_off + T.n_succ > graph->n_edges) { *ok = 0u; return; }
            for (uint32_t e = 0u; e < T.n_succ; e++) {
                const uint32_t succ = graph->succ_pool[T.succ_off + e];
                // Cascade order: a successor is always a LATER list of the
                // same node. InitBatch's single forward pass depends on it.
                if (succ <= node.list_off + i ||
                    succ >= node.list_off + node.list_count) { *ok = 0u; return; }
            }
        }
    }
    *ok = 1u;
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

// One block per (list, tile) pair; thread 0 retires it. Blocks race, which is
// the point: the exactly-once properties must hold under real contention, not
// in a serialized replay.
__global__ void RetireJobsKernel(
    ScoreBoard* sb, const GraphProgram* graph, const uint32_t* list_of_job,
    uint32_t n_jobs, uint32_t* sop_complete_count, uint32_t* first_succ_hits)
{
    if (threadIdx.x != 0u) return;
    const uint32_t idx = blockIdx.x;
    if (idx >= n_jobs) return;
    WorkerCtx w{};
    const Retire verdict =
        tapid::graph::RetireJob(sb, graph, list_of_job[idx], w);
    if (verdict == Retire::SopComplete) atomicAdd(sop_complete_count, 1u);
    if (w.current_list != nullptr) atomicAdd(first_succ_hits, 1u);
}

// Retire every tile of ONE list from one block, and report whether the
// completer walked away holding a successor.
__global__ void RetireOneListKernel(
    ScoreBoard* sb, const GraphProgram* graph, uint32_t list_idx,
    uint32_t n_tiles, uint32_t* handed_off)
{
    if (threadIdx.x != 0u) return;
    WorkerCtx w{};
    for (uint32_t i = 0u; i < n_tiles; i++) {
        tapid::graph::RetireJob(sb, graph, list_idx, w);
    }
    if (w.current_list != nullptr) atomicAdd(handed_off, 1u);
}

// Exactly-once on the frontier primitive itself: many CTAs try to retire the
// same ready bit, exactly one may win.
__global__ void FrontierRetireRaceKernel(ScoreBoard* sb, uint32_t list_idx,
                                         uint32_t* winners)
{
    if (threadIdx.x != 0u) return;
    if (tapid::graph::FrontierRetire(sb->graph.frontier, list_idx))
        atomicAdd(winners, 1u);
}

// S5 acquisition pressure: one CTA per production worker, with thread 0 of
// each CTA repeatedly claiming from the same ready frontier.  A bounded run of
// misses lets every CTA leave once the roots are exhausted without requiring a
// cooperative launch.
__global__ void AcquireJobsKernel(
    ScoreBoard* sb, const GraphProgram* graph, uint32_t* tile_hits,
    uint32_t* bad_claims)
{
    if (threadIdx.x != 0u) return;
    WorkerCtx w{};
    uint32_t misses = 0u;
    while (misses < 512u) {
        uint32_t list = 0u, tile = 0u;
        if (!tapid::graph::AcquireJob(
                sb, graph, blockIdx.x, w, &list, &tile)) {
            misses++;
            continue;
        }
        misses = 0u;
        if (list >= sb->graph.n_lists || tile >= MAX_JOBS_PER_STAGE ||
            tile >= sb->graph.lists[list].n_jobs_expected) {
            atomicAdd(bad_claims, 1u);
            continue;
        }
        atomicAdd(&tile_hits[list * MAX_JOBS_PER_STAGE + tile], 1u);
    }
}

// The work-first hand-off from RetireJob must be consumed without a duplicate
// frontier claim: finishing the only live root list hands its successor to the
// same worker, whose next AcquireJob returns successor tile zero.
__global__ void WorkFirstAcquireKernel(
    ScoreBoard* sb, const GraphProgram* graph, uint32_t* result)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    WorkerCtx w{};
    const uint32_t root_expected = sb->graph.lists[0].n_jobs_expected;
    for (uint32_t i = 0u; i < root_expected; i++) {
        uint32_t list = UINT32_MAX, tile = UINT32_MAX;
        if (!tapid::graph::AcquireJob(sb, graph, 0u, w, &list, &tile) ||
            list != 0u || tile != i) {
            result[0] = 1u;
            return;
        }
        tapid::graph::RetireJob(sb, graph, list, w);
    }
    uint32_t list = UINT32_MAX, tile = UINT32_MAX;
    if (!tapid::graph::AcquireJob(sb, graph, 0u, w, &list, &tile)) {
        result[0] = 2u;
        return;
    }
    result[1] = list;
    result[2] = tile;
}

// A WorkerCtx caches a pointer into one ScoreBoard's lists[].  Reusing that
// pointer while scanning another board must never claim from the first board
// or calculate a cross-allocation list index.
__global__ void CrossScoreBoardCtxKernel(
    ScoreBoard* first, ScoreBoard* second, const GraphProgram* graph,
    uint32_t* result)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    // The registered MLP happens to have one tile per row-group list.  Widen
    // these two isolated test lists so the first claim leaves a genuinely live
    // cached pointer; otherwise AcquireJob would discard it as exhausted before
    // the board switch and the stale-context hazard would not be exercised.
    first->graph.lists[0].n_jobs_expected = 2u;
    second->graph.lists[0].n_jobs_expected = 2u;
    WorkerCtx w{};
    uint32_t list = UINT32_MAX, tile = UINT32_MAX;
    result[0] = tapid::graph::AcquireJob(
                    first, graph, 0u, w, &list, &tile) ? 1u : 0u;
    result[1] = list;
    result[2] = tile;
    list = UINT32_MAX;
    tile = UINT32_MAX;
    result[3] = tapid::graph::AcquireJob(
                    second, graph, 0u, w, &list, &tile) ? 1u : 0u;
    result[4] = list;
    result[5] = tile;
}

// ---- host mirrors of the device state ------------------------------------

// DependencyList holds cuda::atomic and is therefore non-copyable; the readback
// flattens it into a plain view so the assertions stay ordinary host code.
struct ListView {
    uint32_t deps;
    uint32_t next_tile;
    uint32_t finished;
    uint32_t expected;
    uint16_t tmpl_id;
    const void* in[MAX_JOB_INPUTS];
    const void* out;
};

struct InstanceSnapshot {
    ListView lists[tapid::capacity::kMaxListsPerNode];
    uint32_t ready[tapid::graph::kFrontierWords];
    uint32_t summary[tapid::graph::kFrontierSummaryWords];
    uint32_t pc;
    uint32_t n_lists;
    int32_t  epoch_id;
    uint32_t n_jobs_expected;
    uint32_t n_jobs_finished;
};

InstanceSnapshot ReadInstance(ScoreBoard* d_sb)
{
    static ScoreBoard host_sb;   // hundreds of KB; keep it off the stack
    CUDA_OK(cudaMemcpy(&host_sb, d_sb, sizeof(ScoreBoard), cudaMemcpyDeviceToHost));
    InstanceSnapshot snap{};
    for (uint32_t i = 0u; i < tapid::capacity::kMaxListsPerNode; i++) {
        const DependencyList& L = host_sb.graph.lists[i];
        ListView& v = snap.lists[i];
        v.deps = L.deps.load(cuda::memory_order_relaxed);
        v.next_tile = L.next_tile.load(cuda::memory_order_relaxed);
        v.finished = L.n_jobs_finished.load(cuda::memory_order_relaxed);
        v.expected = L.n_jobs_expected;
        v.tmpl_id = L.tmpl_id;
        for (uint32_t k = 0u; k < (uint32_t)MAX_JOB_INPUTS; k++) v.in[k] = L.in[k];
        v.out = L.out;
    }
    for (uint32_t w = 0u; w < tapid::graph::kFrontierWords; w++)
        snap.ready[w] = host_sb.graph.frontier.ready[w].load(cuda::memory_order_relaxed);
    for (uint32_t w = 0u; w < tapid::graph::kFrontierSummaryWords; w++)
        snap.summary[w] = host_sb.graph.frontier.summary[w].load(cuda::memory_order_relaxed);
    snap.pc = host_sb.graph.pc;
    snap.n_lists = host_sb.graph.n_lists;
    snap.epoch_id = host_sb.graph.epoch_id;
    snap.n_jobs_expected =
        host_sb.graph.n_jobs_expected.load(cuda::memory_order_relaxed);
    snap.n_jobs_finished =
        host_sb.graph.n_jobs_finished.load(cuda::memory_order_relaxed);
    return snap;
}

// nullptr for "this stage names no such buffer", otherwise the coloured slab.
const void* SlabForSlot(DataBlock* const* slabs, uint16_t slot)
{
    return slot == tapid::graph::kInvalidSlabSlot ? nullptr : (const void*)slabs[slot];
}

bool ReadyBit(const InstanceSnapshot& snap, uint32_t idx)
{
    return (snap.ready[idx >> 5u] & (1u << (idx & 31u))) != 0u;
}

// Independent reimplementation of JobIssuer's issue-time planning: the
// compatibility geometry helper is asked for the ACTUAL batch shape, exactly
// as the legacy path does. Comparing the graph against this (not against the
// template it was built from) is what makes the shadow assertion meaningful.
uint32_t LegacyJobsForSop(const SOP& sop, uint32_t rows, uint32_t input_cols)
{
    uint32_t total = 0u;
    uint32_t cols = input_cols;
    tapid::StageTilePlan plans[MAX_PIPELINE_STAGES]{};
    for (uint32_t s = 0u; s < sop.n_stages; s++) {
        const tapid::KernelDescriptor* desc =
            tapid::HostWorkerDescriptorFor(sop.stage[s].func);
        assert(desc != nullptr);
        const uint32_t inner_k = sop.stage[s].params.gemm.tile_k != 0u
                                     ? sop.stage[s].params.gemm.tile_k : cols;
        const tapid::KernelExtent ext =
            tapid::ApplyDimRule(*desc, sop.stage[s].params, rows, inner_k);
        cols = ext.cols;
        const tapid::LegacyStageTileInput in{
            nullptr, &sop.stage[s], ext.rows, ext.cols,
            s == 0u ? nullptr : &plans[s - 1u],
            s == 0u ? nullptr : &sop.stage[s - 1u]};
        if (!tapid::graph::DefaultLegacyPlan(in, plans[s])) {
            plans[s] = tapid::StageTilePlan{};
        }
        total += plans[s].job_count;
    }
    return total;
}

GraphProgramHost BuildTwoLayerMlpGraph()
{
    ProgramUnroll unroll{};
    unroll.n_steps = 2u;
    unroll.entry_pc = 0u;
    unroll.staging[0] =
        Step{qwen27b_sopdev::kMlpNodeKind, 0u, 1u, 0u, 0u, {0u, 0u}};
    unroll.staging[1] = Step{qwen27b_sopdev::kMlpNodeKind, 1u, 1u,
                             STEP_FLAG_TERMINAL, 0u, {0u, 0u}};
    GraphProgramHost graph;
    assert(tapid::graph::BuildGraphProgram(
               unroll, kLegacyRows, (uint32_t)TOKEN_COL_CAP,
               &graph, (uint32_t)MAX_DEVICES) == GraphBuildStatus::Ok);
    assert(tapid::graph::GraphFitsDeviceEnvelope(graph));
    return graph;
}

// ---- device-side publication (mirrors DeviceAgent::UploadGraphProgram) ----

struct PublishedGraph {
    GraphProgram* d_header{nullptr};
    tapid::graph::GraphNodeTemplate* d_nodes{nullptr};
    ListTemplate* d_lists{nullptr};
    uint16_t* d_succ{nullptr};
};

PublishedGraph Publish(const GraphProgramHost& host)
{
    PublishedGraph out;
    CUDA_OK(cudaMalloc(&out.d_header, sizeof(GraphProgram)));
    CUDA_OK(cudaMemset(out.d_header, 0, sizeof(GraphProgram)));
    CUDA_OK(cudaMalloc(&out.d_nodes,
                       host.nodes.size() * sizeof(tapid::graph::GraphNodeTemplate)));
    CUDA_OK(cudaMalloc(&out.d_lists, host.lists.size() * sizeof(ListTemplate)));
    CUDA_OK(cudaMalloc(&out.d_succ, host.succ_pool.size() * sizeof(uint16_t)));
    CUDA_OK(cudaMemcpy(out.d_nodes, host.nodes.data(),
                       host.nodes.size() * sizeof(tapid::graph::GraphNodeTemplate),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(out.d_lists, host.lists.data(),
                       host.lists.size() * sizeof(ListTemplate),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(out.d_succ, host.succ_pool.data(),
                       host.succ_pool.size() * sizeof(uint16_t),
                       cudaMemcpyHostToDevice));
    GraphProgram header{};
    header.nodes = out.d_nodes;
    header.lists = out.d_lists;
    header.succ_pool = out.d_succ;
    header.n_nodes = (uint32_t)host.nodes.size();
    header.n_lists = (uint32_t)host.lists.size();
    header.n_edges = (uint32_t)host.succ_pool.size();
    header.entry_pc = host.entry_pc;
    CUDA_OK(cudaMemcpy(out.d_header, &header, sizeof(header),
                       cudaMemcpyHostToDevice));
    return out;
}

GraphBatchStats RunInitBatch(
    ScoreBoard* d_sb, const PublishedGraph& g, uint32_t pc, uint32_t rows,
    uint32_t input_cols, int32_t epoch, DataBlock** d_slabs, uint32_t n_slabs,
    GraphBatchStats* d_stats)
{
    InitBatchKernel<<<1, kThreads>>>(d_sb, g.d_header, pc, rows, input_cols,
                                     epoch, d_slabs, n_slabs, d_stats);
    CUDA_OK(cudaDeviceSynchronize());
    GraphBatchStats stats{};
    CUDA_OK(cudaMemcpy(&stats, d_stats, sizeof(stats), cudaMemcpyDeviceToHost));
    return stats;
}

// ---- tests ---------------------------------------------------------------

// 1. Transactional upload. A build that fails must not touch the destination,
//    and a graph outside the device envelope must be refused before any copy.
void TestTransactionalBuildAndEnvelope()
{
    GraphProgramHost live = BuildTwoLayerMlpGraph();
    const size_t live_nodes = live.nodes.size();
    const size_t live_lists = live.lists.size();

    ProgramUnroll bad{};
    bad.n_steps = 1u;
    bad.entry_pc = 0u;
    bad.staging[0] = Step{(BlockClass)200, 0u, 1u, 0u, 0u, {0u, 0u}};  // no SOP
    assert(tapid::graph::BuildGraphProgram(
               bad, kLegacyRows, (uint32_t)TOKEN_COL_CAP, &live,
               (uint32_t)MAX_DEVICES) == GraphBuildStatus::MissingSop);
    assert(live.nodes.size() == live_nodes);   // previous graph still intact
    assert(live.lists.size() == live_lists);

    // A stage that takes its width from the admitted block keeps a load-time
    // TOPOLOGY but not a load-time column-group count. It is marked, not
    // refused, and InitBatch resolves it against the runtime width.
    const Step any_step{qwen27b_sopdev::kMlpNodeKind, 0u, 0u, 0u, 0u, {0u, 0u}};
    SOP inherits{};
    inherits.n_stages = 1u;
    inherits.stage[0].func = kIdentityUniformOp;               // Identity rule
    inherits.stage[0].shape = StageShape::Uniform;
    inherits.stage[0].dep = StageDependency::RowStripe;
    inherits.stage[0].params = KernelParams{GemmParams{0u, 0u, 0u, 0u}};
    tapid::graph::NodeGraphStorage node{};
    assert(tapid::graph::BuildNodeGraph(
               any_step, inherits, kLegacyRows,
               (uint32_t)TOKEN_COL_CAP, &node, /*cols_static=*/false) ==
           GraphBuildStatus::Ok);
    assert((node.lists[0].flags & tapid::graph::kListColsFromInput) != 0u);
    // Built at TOKEN_COL_CAP, but the count follows the runtime width.
    assert(node.lists[0].plan.completion_cols ==
           (uint32_t)TOKEN_COL_CAP / (uint32_t)COL_DIM_PER_BLOCK);
    assert(tapid::graph::ListJobsExpected(node.lists[0], 4u, 8192u) ==
           8192u / (uint32_t)COL_DIM_PER_BLOCK);
    // A stage that declares its own width is a load-time constant and is not
    // marked, so the template's own count stands whatever the input width is.
    // The Identity rule reads its width from tile_k.
    inherits.stage[0].params = KernelParams{GemmParams{
        0u, qwen27b::kHidden, qwen27b::kHidden, 0u}};
    assert(tapid::graph::BuildNodeGraph(
               any_step, inherits, kLegacyRows,
               (uint32_t)TOKEN_COL_CAP, &node, /*cols_static=*/false) ==
           GraphBuildStatus::Ok);
    assert((node.lists[0].flags & tapid::graph::kListColsFromInput) == 0u);
    assert(tapid::graph::ListJobsExpected(node.lists[0], 4u, 8192u) ==
           qwen27b::kHidden / (uint32_t)COL_DIM_PER_BLOCK);

    GraphProgramHost empty;
    assert(!tapid::graph::GraphFitsDeviceEnvelope(empty));
    GraphProgramHost oversize = BuildTwoLayerMlpGraph();
    oversize.entry_pc = (uint32_t)oversize.nodes.size();   // out of range
    assert(!tapid::graph::GraphFitsDeviceEnvelope(oversize));
    CASE_OK("transactional build + device envelope + inherited-width marking");
}

// 3. Roots are published only after headers. Structural postcondition: every
//    set frontier bit names a list that is unblocked, has work, and carries a
//    resolved template id and output binding.
void AssertRootsAreFormed(
    const InstanceSnapshot& snap, uint32_t list_off, uint32_t list_count,
    uint32_t n_roots)
{
    uint32_t seen_roots = 0u;
    for (uint32_t i = 0u; i < tapid::capacity::kMaxListsPerNode; i++) {
        const bool ready = ReadyBit(snap, i);
        if (!ready) continue;
        assert(i < list_count);
        seen_roots++;
        const ListView& L = snap.lists[i];
        assert(L.deps == 0u);
        assert(L.expected > 0u);
        assert(L.tmpl_id == list_off + i);
        assert(L.next_tile == 0u);
        assert(L.finished == 0u);
    }
    assert(seen_roots == n_roots);
    // Summary bit w is set exactly when ready word w carries a bit.
    for (uint32_t w = 0u; w < tapid::graph::kFrontierWords; w++) {
        const bool summary_bit =
            (snap.summary[w >> 5u] & (1u << (w & 31u))) != 0u;
        assert(summary_bit == (snap.ready[w] != 0u));
    }
}

void TestInitBatchAcrossBatchShapes(
    ScoreBoard* d_sb, const PublishedGraph& g, const GraphProgramHost& host,
    DataBlock** d_slabs, DataBlock* const* h_slabs, GraphBatchStats* d_stats)
{
    const SOP* mlp = tapid::HostSopFor((uint16_t)qwen27b_sopdev::kMlpNodeKind);
    assert(mlp != nullptr);

    // Both nodes of the two-layer program, at four batch shapes.
    for (uint32_t pc = 0u; pc < 2u; pc++) {
        for (uint32_t rows : {kLegacyRows, 129u, 4u, 0u}) {
            // 2. Reset: dirty every field a batch must clear first.
            DirtyInstanceKernel<<<1, kThreads>>>(d_sb);
            CUDA_OK(cudaDeviceSynchronize());

            const GraphBatchStats stats = RunInitBatch(
                d_sb, g, pc, rows, qwen27b::kHidden, (int32_t)(100 + pc),
                d_slabs, (uint32_t)M_MAX, d_stats);
            assert(stats.status == GraphInitStatus::Ok);

            const InstanceSnapshot snap = ReadInstance(d_sb);
            const uint32_t list_off = host.nodes[pc].list_off;
            const uint32_t list_count = host.nodes[pc].list_count;
            assert(snap.pc == pc);
            assert(snap.n_lists == list_count);
            assert(snap.epoch_id == (int32_t)(100 + pc));
            assert(snap.n_jobs_finished == 0u);

            // 5. Exact accounting against the ACTUAL batch shape.
            const uint32_t legacy =
                LegacyJobsForSop(*mlp, rows, qwen27b::kHidden);
            assert(stats.n_jobs_expected == legacy);
            assert(snap.n_jobs_expected == legacy);

            // 2. Reset: everything past the live prefix is clean again.
            for (uint32_t i = list_count; i < tapid::capacity::kMaxListsPerNode; i++) {
                const ListView& L = snap.lists[i];
                assert(L.expected == 0u);
                assert(L.deps == 0u);
                assert(L.next_tile == 0u);
                assert(L.finished == 0u);
                assert(L.tmpl_id == tapid::graph::kInvalidTmplId);
                assert(L.out == nullptr);
                assert(!ReadyBit(snap, i));
            }

            // 4. Zero-job propagation: a row group past the batch has no jobs
            //    at ANY stage, and its successors were released at init — so
            //    the whole tail column of the node reaches deps == 0.
            const uint32_t groups = rows == 0u
                ? 0u
                : (rows + (uint32_t)ROW_DIM_PER_BLOCK - 1u) /
                      (uint32_t)ROW_DIM_PER_BLOCK;
            uint32_t zero_lists = 0u;
            for (uint32_t i = 0u; i < list_count; i++) {
                const ListTemplate& T = host.lists[list_off + i];
                const ListView& L = snap.lists[i];
                if (T.row_group >= groups) {
                    assert(L.expected == 0u);
                    assert(L.deps == 0u);
                    assert(!ReadyBit(snap, i));
                    zero_lists++;
                } else {
                    assert(L.expected > 0u);
                    // A live stage-0 list is a root; a live later stage still
                    // waits on its live predecessor.
                    assert(ReadyBit(snap, i) == (T.n_deps == 0u));
                }
                // S2: every header is EXACTLY the slab its template colours —
                // identity, not merely non-null. This is the property the
                // legacy ClaimReservedSink / ClaimScratchFromReserved pair
                // decided at runtime and the colouring now decides at load.
                assert(L.in[0] == SlabForSlot(h_slabs, T.input_slot));
                assert(L.out == SlabForSlot(h_slabs, T.output_slot));
                if ((uint32_t)MAX_JOB_INPUTS > 1u)
                    assert(L.in[1] == SlabForSlot(h_slabs, T.residual_slot));
            }
            assert(stats.n_zero_lists == zero_lists);
            assert(stats.n_roots == groups);

            AssertRootsAreFormed(snap, list_off, list_count, stats.n_roots);
            assert(stats.n_unbound_slots == 0u);
        }
    }
    CASE_OK("reset / roots-after-headers / zero-job cascade / accounting");
}

void TestPublishedGraphIsSelfConsistent(const PublishedGraph& g)
{
    uint32_t *d_ok = nullptr, *d_nodes = nullptr;
    CUDA_OK(cudaMalloc(&d_ok, sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_nodes, sizeof(uint32_t)));
    CUDA_OK(cudaMemset(d_ok, 0, sizeof(uint32_t)));
    ValidatePublishedGraphKernel<<<1, 32>>>(g.d_header, d_ok, d_nodes);
    CUDA_OK(cudaDeviceSynchronize());
    uint32_t ok = 0u, nodes = 0u;
    CUDA_OK(cudaMemcpy(&ok, d_ok, sizeof(ok), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&nodes, d_nodes, sizeof(nodes), cudaMemcpyDeviceToHost));
    assert(ok == 1u);
    assert(nodes == 2u);
    CUDA_OK(cudaFree(d_ok));
    CUDA_OK(cudaFree(d_nodes));
    g_cases_passed++;
    printf("  [ok] published header is self-consistent (%u nodes)\n", nodes);
}

void TestNoGraphAndBadPc(
    ScoreBoard* d_sb, const PublishedGraph& g, DataBlock** d_slabs,
    GraphBatchStats* d_stats)
{
    PublishedGraph none{};
    CUDA_OK(cudaMalloc(&none.d_header, sizeof(GraphProgram)));
    CUDA_OK(cudaMemset(none.d_header, 0, sizeof(GraphProgram)));
    GraphBatchStats stats = RunInitBatch(d_sb, none, 0u, 4u, qwen27b::kHidden,
                                         1, d_slabs, (uint32_t)M_MAX, d_stats);
    assert(stats.status == GraphInitStatus::NoGraph);
    CUDA_OK(cudaFree(none.d_header));

    stats = RunInitBatch(d_sb, g, 99u, 4u, qwen27b::kHidden, 1, d_slabs,
                         (uint32_t)M_MAX, d_stats);
    assert(stats.status == GraphInitStatus::PcOutOfRange);
    // The instance is still reset, so a stale batch can never be re-read.
    const InstanceSnapshot snap = ReadInstance(d_sb);
    assert(snap.n_lists == 0u && snap.pc == INVALID_PC);
    for (uint32_t w = 0u; w < tapid::graph::kFrontierWords; w++)
        assert(snap.ready[w] == 0u);
    CASE_OK("unpublished graph and out-of-range pc are refused cleanly");
}

// 6. Watchdog: progress, stall, leak, heartbeat, and a bounded read-only sweep.
void TestDeviceHealthWatchdog(ScoreBoard* d_sb, const PublishedGraph& g,
                              DataBlock** d_slabs, GraphBatchStats* d_stats)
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
    // group-realized instance, not the legacy per-tile lists.
    (void)g;
    (void)d_slabs;
    (void)d_stats;
    const SOP* mlp = tapid::HostSopFor((uint16_t)qwen27b_sopdev::kMlpNodeKind);
    assert(mlp != nullptr);
    const Step mlp_step{qwen27b_sopdev::kMlpNodeKind, 0u, 1u, STEP_FLAG_TERMINAL,
                        0u, {0u, 0u}};
    tapid::graph::GroupNodeStorage mlp_groups{};
    assert(tapid::graph::BuildNodeGroups(
               mlp_step, *mlp, (uint32_t)N_ROWS_BUFFER, qwen27b::kHidden,
               &mlp_groups, (uint32_t)MAX_DEVICES) == GraphBuildStatus::Ok);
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

// Retire every job of one node under contention and check the exactly-once
// properties RetireJob has to hold before S5 can delete the promoter.
void RetireWholeNode(
    ScoreBoard* d_sb, const PublishedGraph& g, const GraphProgramHost& host,
    uint32_t pc, uint32_t rows, DataBlock** d_slabs, GraphBatchStats* d_stats,
    uint32_t* out_sop_complete, uint32_t* out_first_succ)
{
    const GraphBatchStats stats = RunInitBatch(
        d_sb, g, pc, rows, qwen27b::kHidden, 42, d_slabs, (uint32_t)M_MAX,
        d_stats);
    assert(stats.status == GraphInitStatus::Ok);

    const InstanceSnapshot before = ReadInstance(d_sb);
    std::vector<uint32_t> jobs;
    for (uint32_t i = 0u; i < stats.n_lists; i++)
        for (uint32_t t = 0u; t < before.lists[i].expected; t++) jobs.push_back(i);
    assert((uint32_t)jobs.size() == stats.n_jobs_expected);

    uint32_t* d_jobs = nullptr;
    uint32_t* d_counts = nullptr;
    CUDA_OK(cudaMalloc(&d_jobs, jobs.size() * sizeof(uint32_t)));
    CUDA_OK(cudaMemcpy(d_jobs, jobs.data(), jobs.size() * sizeof(uint32_t),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d_counts, 2 * sizeof(uint32_t)));
    CUDA_OK(cudaMemset(d_counts, 0, 2 * sizeof(uint32_t)));

    RetireJobsKernel<<<(unsigned)jobs.size(), 32>>>(
        d_sb, g.d_header, d_jobs, (uint32_t)jobs.size(), d_counts, d_counts + 1);
    CUDA_OK(cudaDeviceSynchronize());

    uint32_t counts[2] = {0u, 0u};
    CUDA_OK(cudaMemcpy(counts, d_counts, sizeof(counts), cudaMemcpyDeviceToHost));
    *out_sop_complete = counts[0];
    *out_first_succ = counts[1];

    const InstanceSnapshot after = ReadInstance(d_sb);
    for (uint32_t i = 0u; i < stats.n_lists; i++) {
        // Every list finished exactly its own tiles, never one more.
        assert(after.lists[i].finished == before.lists[i].expected);
        // Every dependency was resolved exactly once — a double decrement
        // would wrap this counter, a missed one would leave it positive.
        assert(after.lists[i].deps == 0u);
        // Nothing clears a ready bit at S4, so every list that had work must
        // have been published: roots at init, the rest on their unlock.
        if (before.lists[i].expected > 0u) assert(ReadyBit(after, i));
    }
    assert(after.n_jobs_finished == stats.n_jobs_expected);
    CUDA_OK(cudaFree(d_counts));
    CUDA_OK(cudaFree(d_jobs));
}

// 7. RetireJob exactly-once: completion transition, dependency decrement,
//    successor publication, and zero / one / many successors.
void TestRetireJobExactlyOnce(
    ScoreBoard* d_sb, const PublishedGraph& g, const GraphProgramHost& host,
    DataBlock** d_slabs, GraphBatchStats* d_stats)
{
    // One successor per list (MLP is RowStripe), both nodes, small and full
    // batches — the full batch exercises eight independent row-group chains.
    for (uint32_t pc = 0u; pc < 2u; pc++) {
        for (uint32_t rows : {4u, kLegacyRows}) {
            uint32_t sop_complete = 0u, first_succ = 0u;
            RetireWholeNode(d_sb, g, host, pc, rows, d_slabs, d_stats,
                            &sop_complete, &first_succ);
            // A row-striped terminal stage has one terminal list per row group,
            // so "this list was terminal" would fire once per group. The node
            // is done exactly once.
            assert(sop_complete == 1u);
            // Work-first hand-off fires once per list that HAS a successor:
            // three stages, so two of the three per row group.
            const uint32_t groups = (rows + (uint32_t)ROW_DIM_PER_BLOCK - 1u) /
                                    (uint32_t)ROW_DIM_PER_BLOCK;
            assert(first_succ == 2u * groups);
        }
    }

    // Partial retirement must NOT unlock anything: the successor of a list with
    // work left keeps its dependency.
    {
        const GraphBatchStats stats = RunInitBatch(
            d_sb, g, 0u, 4u, qwen27b::kHidden, 43, d_slabs, (uint32_t)M_MAX,
            d_stats);
        const InstanceSnapshot before = ReadInstance(d_sb);
        assert(before.lists[0].expected >= 1u);
        std::vector<uint32_t> jobs(before.lists[0].expected - 1u, 0u);
        if (!jobs.empty()) {
            uint32_t* d_jobs = nullptr;
            uint32_t* d_counts = nullptr;
            CUDA_OK(cudaMalloc(&d_jobs, jobs.size() * sizeof(uint32_t)));
            CUDA_OK(cudaMemcpy(d_jobs, jobs.data(), jobs.size() * sizeof(uint32_t),
                               cudaMemcpyHostToDevice));
            CUDA_OK(cudaMalloc(&d_counts, 2 * sizeof(uint32_t)));
            CUDA_OK(cudaMemset(d_counts, 0, 2 * sizeof(uint32_t)));
            RetireJobsKernel<<<(unsigned)jobs.size(), 32>>>(
                d_sb, g.d_header, d_jobs, (uint32_t)jobs.size(), d_counts,
                d_counts + 1);
            CUDA_OK(cudaDeviceSynchronize());
            const InstanceSnapshot mid = ReadInstance(d_sb);
            const uint32_t succ = host.nodes[0].list_off;
            (void)succ;
            // Stage 1's row-group-0 list is the successor of stage 0's.
            const uint32_t s1 = host.nodes[0].list_count / 3u;
            assert(mid.lists[s1].deps == 1u);
            assert(!ReadyBit(mid, s1));
            CUDA_OK(cudaFree(d_counts));
            CUDA_OK(cudaFree(d_jobs));
        }
    }

    // Many successors: the same MLP node with a FullBarrier first stage wires
    // every stage-0 list to every stage-1 list, so one completion resolves
    // eight dependencies instead of one.
    {
        const SOP* mlp = tapid::HostSopFor((uint16_t)qwen27b_sopdev::kMlpNodeKind);
        SOP barrier = *mlp;
        barrier.stage[0].dep = StageDependency::FullBarrier;
        const Step step{qwen27b_sopdev::kMlpNodeKind, 0u, 1u, STEP_FLAG_TERMINAL,
                        0u, {0u, 0u}};
        tapid::graph::NodeGraphStorage node{};
        assert(tapid::graph::BuildNodeGraph(
                   step, barrier, kLegacyRows,
                   (uint32_t)TOKEN_COL_CAP, &node) == GraphBuildStatus::Ok);
        assert(tapid::graph::AssignStaticSlabs(barrier, &node,
                                               (uint32_t)MAX_DEVICES) ==
               tapid::graph::SlabColorStatus::Ok);
        assert(node.lists[0].n_succ == kLegacyRowGroups);

        GraphProgramHost bh;
        bh.entry_pc = 0u;
        bh.nodes.push_back(node.node);
        for (uint32_t i = 0u; i < node.node.list_count; i++)
            bh.lists.push_back(node.lists[i]);
        for (uint32_t i = 0u; i < node.node.succ_count; i++)
            bh.succ_pool.push_back(node.succ_pool[i]);
        const PublishedGraph bg = Publish(bh);

        // Completing ONE predecessor of a barrier must unlock nothing and hand
        // off nothing. This is the shape that broke GDN/FA on the sop gate:
        // adopting succ[0] unconditionally is right for a chain, where the one
        // predecessor IS the completer, and wrong the moment a list has several
        // — the first completer carried a still-blocked successor away and ran
        // it ahead of its remaining predecessors.
        {
            const GraphBatchStats st = RunInitBatch(
                d_sb, bg, 0u, kLegacyRows, qwen27b::kHidden, 51,
                d_slabs, (uint32_t)M_MAX, d_stats);
            assert(st.status == GraphInitStatus::Ok);
            const InstanceSnapshot pre = ReadInstance(d_sb);
            const uint32_t stage1 = kLegacyRowGroups;
            assert(pre.lists[stage1].deps == kLegacyRowGroups);

            uint32_t* d_handed = nullptr;
            CUDA_OK(cudaMalloc(&d_handed, sizeof(uint32_t)));
            CUDA_OK(cudaMemset(d_handed, 0, sizeof(uint32_t)));
            RetireOneListKernel<<<1, 32>>>(d_sb, bg.d_header, 0u,
                                           pre.lists[0].expected, d_handed);
            CUDA_OK(cudaDeviceSynchronize());
            uint32_t handed = 0u;
            CUDA_OK(cudaMemcpy(&handed, d_handed, sizeof(handed),
                               cudaMemcpyDeviceToHost));
            assert(handed == 0u);                     // nothing was unlocked
            const InstanceSnapshot mid = ReadInstance(d_sb);
            assert(mid.lists[stage1].deps == kLegacyRowGroups - 1u);
            assert(!ReadyBit(mid, stage1));           // and nothing published
            CUDA_OK(cudaFree(d_handed));
        }

        // A PARTIAL batch across the same barrier. This is the shape that hung
        // GDN and FA on the sop gate, and it needs both a barrier and a batch
        // that does not fill the carrier:
        //
        //   stage 0 -FullBarrier-> stage 1 -RowStripe-> stage 2, at 257 rows.
        //
        // Row groups 3..7 own no jobs at any stage. Groups 3..7 of stage 0 are
        // jobless AND unblocked, so any cascade retires them. Groups 3..7 of
        // stage 1 are jobless but still owe 3 deps to the LIVE stage-0 lists —
        // so a cascade gated on `deps == 0` skips them, and nothing else ever
        // retires them: when the live predecessors do finish, the jobless list
        // is pushed to the frontier, drained through AcquireJob's exhaustion
        // branch, and returns without RetireJob ever running on it. Its stage-2
        // successor waits forever. A jobless list therefore retires at init
        // whatever its deps say.
        {
            const uint32_t rows = 257u;
            const uint32_t groups = (rows + (uint32_t)ROW_DIM_PER_BLOCK - 1u) /
                                    (uint32_t)ROW_DIM_PER_BLOCK;
            const uint32_t G = kLegacyRowGroups;
            const GraphBatchStats st = RunInitBatch(
                d_sb, bg, 0u, rows, qwen27b::kHidden, 52, d_slabs,
                (uint32_t)M_MAX, d_stats);
            assert(st.status == GraphInitStatus::Ok);
            // Three stages x five dead row groups, every one of them retired.
            assert(st.n_zero_lists == 3u * (G - groups));
            assert(st.n_roots == groups);

            const InstanceSnapshot init = ReadInstance(d_sb);
            // The discriminator: stage 1's dead groups still owe deps to the
            // live stage-0 lists, and they released their stage-2 successors
            // anyway. Deps-gated, this is 1 and the batch never completes.
            for (uint32_t r = groups; r < G; r++) {
                assert(init.lists[G + r].expected == 0u);
                assert(init.lists[G + r].deps == groups);
                assert(init.lists[2u * G + r].deps == 0u);
                assert(!ReadyBit(init, 2u * G + r));
            }

            uint32_t sc = 0u, fs = 0u;
            RetireWholeNode(d_sb, bg, bh, 0u, rows, d_slabs, d_stats, &sc, &fs);
            assert(sc == 1u);
            // One barrier completer unlocks all three live stage-1 lists at
            // once; each of those unlocks its own stage-2 successor.
            assert(fs == 1u + groups);
        }

        uint32_t sop_complete = 0u, first_succ = 0u;
        RetireWholeNode(d_sb, bg, bh, 0u, kLegacyRows, d_slabs,
                        d_stats, &sop_complete, &first_succ);
        assert(sop_complete == 1u);
        // Only a completer that DROVE a dependency to zero hands off. Across
        // the barrier that is one completer unlocking all eight stage-1 lists
        // at once; stage 1 -> stage 2 is RowStripe, so each of its eight
        // completers unlocks its own successor. Stage 2 is terminal.
        assert(first_succ == 1u + kLegacyRowGroups);
        CUDA_OK(cudaFree(bg.d_header));
        CUDA_OK(cudaFree(bg.d_nodes));
        CUDA_OK(cudaFree(bg.d_lists));
        CUDA_OK(cudaFree(bg.d_succ));
    }

    // Exhausted-list retirement is exactly-once under contention.
    {
        RunInitBatch(d_sb, g, 0u, 4u, qwen27b::kHidden, 44, d_slabs,
                     (uint32_t)M_MAX, d_stats);
        uint32_t* d_win = nullptr;
        CUDA_OK(cudaMalloc(&d_win, sizeof(uint32_t)));
        CUDA_OK(cudaMemset(d_win, 0, sizeof(uint32_t)));
        FrontierRetireRaceKernel<<<64, 32>>>(d_sb, 0u, d_win);
        CUDA_OK(cudaDeviceSynchronize());
        uint32_t winners = 0u;
        CUDA_OK(cudaMemcpy(&winners, d_win, sizeof(winners), cudaMemcpyDeviceToHost));
        assert(winners == 1u);
        const InstanceSnapshot after = ReadInstance(d_sb);
        assert(!ReadyBit(after, 0u));
        CUDA_OK(cudaFree(d_win));
    }

    CASE_OK("RetireJob exactly-once: completion / deps / successors / retire");
}

// 8. AcquireJob under the same 88-CTA pressure as PersistentCore: every root
// tile is claimed exactly once, every exhausted root leaves the frontier, the
// completer consumes succ[0] work-first, and a context cannot cross boards.
void TestAcquireJobExactlyOnceAndCtxSafety(
    ScoreBoard* d_sb, const PublishedGraph& g, const GraphProgramHost& host,
    DataBlock** d_slabs, GraphBatchStats* d_stats)
{
    const GraphBatchStats full = RunInitBatch(
        d_sb, g, 0u, kLegacyRows, qwen27b::kHidden, 45,
        d_slabs, (uint32_t)M_MAX, d_stats);
    const InstanceSnapshot before = ReadInstance(d_sb);
    const size_t n_hits =
        (size_t)tapid::capacity::kMaxListsPerNode * (size_t)MAX_JOBS_PER_STAGE;
    uint32_t* d_hits = nullptr;
    uint32_t* d_bad = nullptr;
    CUDA_OK(cudaMalloc(&d_hits, n_hits * sizeof(uint32_t)));
    CUDA_OK(cudaMemset(d_hits, 0, n_hits * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_bad, sizeof(uint32_t)));
    CUDA_OK(cudaMemset(d_bad, 0, sizeof(uint32_t)));
    AcquireJobsKernel<<<kWorkerCtas, 32>>>(d_sb, g.d_header, d_hits, d_bad);
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<uint32_t> hits(n_hits);
    uint32_t bad = 0u;
    CUDA_OK(cudaMemcpy(hits.data(), d_hits, n_hits * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&bad, d_bad, sizeof(bad), cudaMemcpyDeviceToHost));
    assert(bad == 0u);
    const uint32_t node_off = host.nodes[0].list_off;
    for (uint32_t list = 0u; list < full.n_lists; list++) {
        const bool root = host.lists[node_off + list].n_deps == 0u;
        for (uint32_t tile = 0u; tile < before.lists[list].expected; tile++) {
            assert(hits[(size_t)list * MAX_JOBS_PER_STAGE + tile] ==
                   (root ? 1u : 0u));
        }
    }
    const InstanceSnapshot claimed = ReadInstance(d_sb);
    for (uint32_t list = 0u; list < full.n_lists; list++) {
        if (host.lists[node_off + list].n_deps == 0u)
            assert(!ReadyBit(claimed, list));
    }
    CUDA_OK(cudaFree(d_bad));
    CUDA_OK(cudaFree(d_hits));

    // One-row-group MLP: live list 0 hands off to the first stage-1 slot.  The
    // template retains the zero-job row-group suffix, so that slot is 8 rather
    // than 1 even for a four-row batch.
    RunInitBatch(d_sb, g, 0u, 4u, qwen27b::kHidden, 46, d_slabs,
                 (uint32_t)M_MAX, d_stats);
    uint32_t* d_result = nullptr;
    CUDA_OK(cudaMalloc(&d_result, 6u * sizeof(uint32_t)));
    CUDA_OK(cudaMemset(d_result, 0, 6u * sizeof(uint32_t)));
    WorkFirstAcquireKernel<<<1, 32>>>(d_sb, g.d_header, d_result);
    CUDA_OK(cudaDeviceSynchronize());
    uint32_t result[6]{};
    CUDA_OK(cudaMemcpy(result, d_result, sizeof(result), cudaMemcpyDeviceToHost));
    const uint32_t stage1_list = host.nodes[0].list_count / 3u;
    assert(result[0] == 0u && result[1] == stage1_list && result[2] == 0u);

    ScoreBoard* d_second = nullptr;
    CUDA_OK(cudaMalloc(&d_second, sizeof(ScoreBoard)));
    CUDA_OK(cudaMemset(d_second, 0, sizeof(ScoreBoard)));
    RunInitBatch(d_sb, g, 0u, 4u, qwen27b::kHidden, 47, d_slabs,
                 (uint32_t)M_MAX, d_stats);
    RunInitBatch(d_second, g, 0u, 4u, qwen27b::kHidden, 48, d_slabs,
                 (uint32_t)M_MAX, d_stats);
    CUDA_OK(cudaMemset(d_result, 0, 6u * sizeof(uint32_t)));
    CrossScoreBoardCtxKernel<<<1, 32>>>(
        d_sb, d_second, g.d_header, d_result);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(result, d_result, sizeof(result), cudaMemcpyDeviceToHost));
    assert(result[0] == 1u && result[1] == 0u && result[2] == 0u);
    assert(result[3] == 1u && result[4] == 0u && result[5] == 0u);
    const InstanceSnapshot first_after = ReadInstance(d_sb);
    const InstanceSnapshot second_after = ReadInstance(d_second);
    assert(first_after.lists[0].next_tile == 1u);
    assert(second_after.lists[0].next_tile == 1u);
    CUDA_OK(cudaFree(d_second));
    CUDA_OK(cudaFree(d_result));

    CASE_OK("AcquireJob: 88-CTA exactly-once / frontier / work-first / ctx safety");
}

}  // namespace

// 9. A list published while another CTA retires the last ready bit of the same
// word must stay visible to FrontierPop, which never reads a word whose summary
// bit is clear. Driven step by step on the host so the interleaving is exact:
// the old FrontierRetire cleared the summary bit from a ready snapshot taken
// before the publish, and the 1024-token prefill hung with the published list
// ready, deps 0, next_tile 0 and all 80 workers idle.
void TestFrontierPublishRacingLastRetireStaysVisible()
{
    using tapid::graph::GraphFrontier;
    using tapid::graph::kFrontierWords;
    const auto summary_bit = [](const GraphFrontier& f, uint32_t word) {
        return ((f.summary[word >> 5u].load(cuda::memory_order_relaxed) >>
                 (word & 31u)) & 1u) != 0u;
    };
    const auto covered = [&](const GraphFrontier& f) {
        for (uint32_t w = 0u; w < kFrontierWords; w++) {
            if (f.ready[w].load(cuda::memory_order_relaxed) != 0u &&
                !summary_bit(f, w))
                return false;
        }
        return true;
    };

    GraphFrontier f;
    for (uint32_t w = 0u; w < kFrontierWords; w++) tapid::graph::FrontierClearWord(f, w);

    for (uint32_t word = 0u; word < kFrontierWords; word++) {
        const uint32_t last = word * 32u + 6u;   // the word's only ready list
        const uint32_t late = word * 32u + 7u;   // unlocked mid-retire
        tapid::graph::FrontierPublish(f, last);
        // R exhausts `last`: its snapshot says the word is now empty ...
        const uint32_t prev = tapid::graph::FrontierClearReadyBit(f, last);
        assert(prev == (1u << 6u));
        // ... P's completion publishes `late` into the same word ...
        tapid::graph::FrontierPublish(f, late);
        // ... and only then does R act on its snapshot.
        tapid::graph::FrontierSettleEmptyWord(f, word);
        assert(tapid::graph::FrontierReady(f, late));
        assert(summary_bit(f, word));
        assert(covered(f));

        // A word that really is empty still loses its summary bit.
        assert(tapid::graph::FrontierRetire(f, late));
        assert(!summary_bit(f, word));
        assert(covered(f));
    }
    CASE_OK("frontier: a publish racing the last retire in its word stays visible");
}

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
    TestFrontierPublishRacingLastRetireStaysVisible();
    TestTransactionalBuildAndEnvelope();

    const GraphProgramHost host = BuildTwoLayerMlpGraph();
    const PublishedGraph g = Publish(host);
    TestPublishedGraphIsSelfConsistent(g);

    ScoreBoard* d_sb = nullptr;
    CUDA_OK(cudaMalloc(&d_sb, sizeof(ScoreBoard)));
    CUDA_OK(cudaMemset(d_sb, 0, sizeof(ScoreBoard)));
    GraphBatchStats* d_stats = nullptr;
    CUDA_OK(cudaMalloc(&d_stats, sizeof(GraphBatchStats)));

    // Distinct, non-null stand-ins for the M_MAX admitted work slabs. S1 only
    // has to route each coloured slot to the right slab; the blocks behind
    // them become real at S2.
    DataBlock* h_slabs[M_MAX];
    DataBlock* d_slab_storage = nullptr;
    CUDA_OK(cudaMalloc(&d_slab_storage, M_MAX * sizeof(DataBlock)));
    for (uint32_t i = 0u; i < (uint32_t)M_MAX; i++) h_slabs[i] = d_slab_storage + i;
    DataBlock** d_slabs = nullptr;
    CUDA_OK(cudaMalloc(&d_slabs, M_MAX * sizeof(DataBlock*)));
    CUDA_OK(cudaMemcpy(d_slabs, h_slabs, M_MAX * sizeof(DataBlock*),
                       cudaMemcpyHostToDevice));

    TestInitBatchAcrossBatchShapes(d_sb, g, host, d_slabs, h_slabs, d_stats);
    TestNoGraphAndBadPc(d_sb, g, d_slabs, d_stats);
    TestRetireJobExactlyOnce(d_sb, g, host, d_slabs, d_stats);
    TestAcquireJobExactlyOnceAndCtxSafety(d_sb, g, host, d_slabs, d_stats);
    TestDeviceHealthWatchdog(d_sb, g, d_slabs, d_stats);

    CUDA_OK(cudaFree(d_slabs));
    CUDA_OK(cudaFree(d_slab_storage));
    CUDA_OK(cudaFree(d_stats));
    CUDA_OK(cudaFree(d_sb));
    printf("graph_runtime_test: %u passed, 0 failed\n", g_cases_passed);
    return 0;
}
