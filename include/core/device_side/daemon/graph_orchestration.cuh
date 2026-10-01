#ifndef GRAPH_ORCHESTRATION_CUH
#define GRAPH_ORCHESTRATION_CUH

#include <cstdint>

#include <cuda/atomic>

#include "core/shared/buffer_types.cuh"
#include "core/shared/capacity.cuh"
#include "core/shared/graph_instance.cuh"
#include "tapid/stage_tiling.cuh"

namespace tapid::graph {

// Dynamic group graph capacity. The legacy graph remains available during the
// transition; this parallel surface is sized for the selected model carrier.
inline constexpr uint32_t kDynamicGroupCap = capacity::kListGroupCap;
inline constexpr uint32_t kDynamicMaxGroups = capacity::kMaxStagesPerNode;
inline constexpr uint32_t kDynamicMaxLists =
    kDynamicGroupCap * kDynamicMaxGroups;
inline constexpr uint32_t kDynamicFrontierWords =
    (kDynamicMaxLists + 31u) / 32u;
inline constexpr uint32_t kDynamicFrontierSummaryWords =
    (kDynamicFrontierWords + 31u) / 32u;

struct DynamicListState {
    cuda::atomic<uint32_t, cuda::thread_scope_device> deps;
    cuda::atomic<uint32_t, cuda::thread_scope_device> next_job;
    cuda::atomic<uint32_t, cuda::thread_scope_device> jobs_finished;
    uint32_t jobs_expected;
    uint32_t list_id;
    uint32_t group_id;
};

struct DynamicGroupState {
    uint32_t group_id;
    uint32_t list_base;
    uint32_t list_count;
    uint32_t rows;
    uint32_t cols;
    RuntimeStageShape shape;
    StageDirective stage;
};

struct DynamicFrontier {
    cuda::atomic<uint32_t, cuda::thread_scope_device>
        ready[kDynamicFrontierWords];
    cuda::atomic<uint32_t, cuda::thread_scope_device>
        summary[kDynamicFrontierSummaryWords];
};

struct DynamicGraphInstance {
    DynamicGroupState groups[kDynamicMaxGroups];
    DynamicListState lists[kDynamicMaxLists];
    DynamicFrontier frontier;
    uint32_t n_groups;
    uint32_t n_lists;
    uint32_t rows;
    uint32_t pc;
    int32_t epoch_id;
    uint16_t flags;
    uint16_t _pad;
    cuda::atomic<uint32_t, cuda::thread_scope_device> jobs_expected_total;
    cuda::atomic<uint32_t, cuda::thread_scope_device> jobs_finished_total;
};

struct DynamicJob {
    uint32_t group_idx;
    uint32_t list_idx;
    uint32_t job_idx;
    StageJobRect rect;
    StageDirective stage;
};

__host__ __device__ inline void DynamicFrontierClearList(
    DynamicFrontier& frontier, uint32_t list_idx)
{
    const uint32_t word = list_idx >> 5u;
    if (word >= kDynamicFrontierWords) return;
    const uint32_t bit = 1u << (list_idx & 31u);
    const uint32_t previous = frontier.ready[word].fetch_and(
        ~bit, cuda::memory_order_acq_rel);
    if ((previous & ~bit) == 0u) {
        frontier.summary[word >> 5u].fetch_and(
            ~(1u << (word & 31u)), cuda::memory_order_release);
        if (frontier.ready[word].load(cuda::memory_order_acquire) != 0u)
            frontier.summary[word >> 5u].fetch_or(
                1u << (word & 31u), cuda::memory_order_release);
    }
}

__host__ __device__ inline void DynamicFrontierPublish(
    DynamicFrontier& frontier, uint32_t list_idx)
{
    const uint32_t word = list_idx >> 5u;
    if (word >= kDynamicFrontierWords) return;
    frontier.ready[word].fetch_or(
        1u << (list_idx & 31u), cuda::memory_order_release);
    frontier.summary[word >> 5u].fetch_or(
        1u << (word & 31u), cuda::memory_order_release);
}

__host__ __device__ inline uint32_t DynamicFrontierPop(
    DynamicFrontier& frontier, uint32_t rotation)
{
    (void)rotation;
    for (uint32_t word = 0u; word < kDynamicFrontierWords; ++word) {
        const uint32_t summary = frontier.summary[word >> 5u].load(
            cuda::memory_order_acquire);
        if ((summary & (1u << (word & 31u))) == 0u) continue;
        const uint32_t ready = frontier.ready[word].load(
            cuda::memory_order_acquire);
        if (ready == 0u) continue;
        uint32_t first = 0u;
        while ((ready & (1u << first)) == 0u) ++first;
        return word * 32u + first;
    }
    return UINT32_MAX;
}

__host__ __device__ inline bool DeriveDynamicJob(
    const DynamicGraphInstance& graph, uint32_t group_idx,
    uint32_t list_idx, uint32_t job_idx, DynamicJob* out)
{
    if (out == nullptr || group_idx >= graph.n_groups ||
        list_idx >= graph.n_lists) return false;
    const DynamicGroupState& group = graph.groups[group_idx];
    if (list_idx < group.list_base ||
        list_idx >= group.list_base + group.list_count) return false;
    const uint32_t local_list = list_idx - group.list_base;
    if (!DecodeStageJob(group.shape, local_list, job_idx, &out->rect))
        return false;
    out->group_idx = group_idx;
    out->list_idx = list_idx;
    out->job_idx = job_idx;
    out->stage = group.stage;
    return true;
}

#ifdef TAPID_WO_MARKS
// W1 marks (measurement only): why a retire/acquire did what it did.
struct WoGraphInfo {
    uint32_t overshoot;   // Acquire: a ready bit was set but the list was exhausted
    uint32_t pub_lo;      // Retire: first successor list published (UINT32_MAX none)
    uint32_t pub_n;       // Retire: successor lists published
    uint64_t pub_ns;      // Retire: %globaltimer after the publish loop (0 = not
                          //   the list-completing job)
    uint64_t listdone_ns; // Retire: after the list's jobs_finished fetch_add
    uint64_t clear_ns;    // Retire: list-completing job, after ClearList
    uint64_t total_ns;    // Retire: after jobs_finished_total fetch_add
    uint32_t c_pop;       // Acquire: clock64 after Pop returned a list
    uint32_t c_fadd;      // Acquire: clock64 after next_job.fetch_add (job < expected)
};
#if defined(__CUDA_ARCH__)
#define TAPID_WO_STAMP(field)                                              \
    do {                                                                   \
        if (wo != nullptr) {                                               \
            uint64_t now_ = 0;                                             \
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_));       \
            wo->field = now_;                                              \
        }                                                                  \
    } while (0)
#else
#define TAPID_WO_STAMP(field) do { } while (0)
#endif
#endif

__host__ __device__ inline bool AcquireDynamicJob(
    DynamicGraphInstance& graph, uint32_t rotation, DynamicJob* out
#ifdef TAPID_WO_MARKS
    , WoGraphInfo* wo = nullptr
#endif
    )
{
    const uint32_t list_idx = DynamicFrontierPop(graph.frontier, rotation);
    if (list_idx == UINT32_MAX || list_idx >= graph.n_lists) return false;
#if defined(TAPID_WO_MARKS) && defined(__CUDA_ARCH__)
    if (wo != nullptr) wo->c_pop = (uint32_t)clock64();
#endif
    DynamicListState& list = graph.lists[list_idx];
    const uint32_t job = list.next_job.fetch_add(1u, cuda::memory_order_acq_rel);
    if (job >= list.jobs_expected) {
#ifdef TAPID_WO_MARKS
        if (wo != nullptr) wo->overshoot = 1u;
#endif
        if (job == list.jobs_expected)
            DynamicFrontierClearList(graph.frontier, list_idx);
        return false;
    }
#if defined(TAPID_WO_MARKS) && defined(__CUDA_ARCH__)
    if (wo != nullptr) wo->c_fadd = (uint32_t)clock64();
#endif
    return DeriveDynamicJob(graph, list.group_id, list_idx, job, out);
}

__host__ __device__ inline bool RetireDynamicJob(
    DynamicGraphInstance& graph, const DynamicJob& job
#ifdef TAPID_WO_MARKS
    , WoGraphInfo* wo = nullptr
#endif
    )
{
    DynamicListState& source = graph.lists[job.list_idx];
    const uint32_t previous = source.jobs_finished.fetch_add(
        1u, cuda::memory_order_release);
#ifdef TAPID_WO_MARKS
    TAPID_WO_STAMP(listdone_ns);
#endif
    const uint32_t next_idx = job.group_idx + 1u;
    // List completion transition: exactly one CTA per list gets here.
    if (previous + 1u == source.jobs_expected) {
        DynamicFrontierClearList(graph.frontier, job.list_idx);
#ifdef TAPID_WO_MARKS
        TAPID_WO_STAMP(clear_ns);
#endif
        const DynamicGroupState& current = graph.groups[job.group_idx];
        uint32_t src_beg = 0u, src_end = 0u;
        if (next_idx < graph.n_groups &&
            StageListRows(current.shape, job.list_idx - current.list_base,
                          &src_beg, &src_end)) {
            DynamicGroupState& next = graph.groups[next_idx];
            for (uint32_t local = 0u; local < next.list_count; ++local) {
                uint32_t dst_beg = 0u, dst_end = 0u;
                if (!StageListRows(next.shape, local, &dst_beg, &dst_end)) continue;
                bool overlaps = next.stage.dep == StageDependency::FullBarrier;
                if (!overlaps) {
                    overlaps = src_beg < dst_end && dst_beg < src_end;
                }
                if (!overlaps) continue;
                DynamicListState& successor = graph.lists[next.list_base + local];
                if (successor.deps.fetch_sub(1u, cuda::memory_order_acq_rel) == 1u &&
                    successor.jobs_expected != 0u) {
                    DynamicFrontierPublish(graph.frontier,
                                           next.list_base + local);
#ifdef TAPID_WO_MARKS
                    if (wo != nullptr) {
                        if (wo->pub_n == 0u) wo->pub_lo = next.list_base + local;
                        ++wo->pub_n;
                    }
#endif
                }
            }
        }
#ifdef TAPID_WO_MARKS
        TAPID_WO_STAMP(pub_ns);
#endif
    }
    // SOP completion is a node-level verdict. The CTA that finishes a list is
    // not necessarily the one whose job is the node's last: another job of the
    // same list can reach the total counter after it. So always evaluate the
    // verdict, and bump the total last, with release, so the CTA that observes
    // the final value has also observed every list-completion write above.
    const uint32_t total = graph.jobs_finished_total.fetch_add(
        1u, cuda::memory_order_release) + 1u;
#ifdef TAPID_WO_MARKS
    TAPID_WO_STAMP(total_ns);
#endif
    return total == graph.jobs_expected_total.load(cuda::memory_order_acquire);
}

// A template slot that names no logical buffer (a stage with no residual).
inline constexpr uint16_t kInvalidSlabSlot = 0xFFFFu;

// ListGroupTemplate::flags — a group is a root when its stage is the node's
// first, and terminal when its stage is the node's last.
inline constexpr uint16_t kListRootFlag = 1u << 0u;
inline constexpr uint16_t kListTerminalFlag = 1u << 1u;

// Immutable dynamic representation: one compact group per SOP stage. Runtime
// row-tile lists are realized inside the ScoreBoard-owned DynamicGraphInstance.
struct ListGroupTemplate {
    uint32_t group_id;
    uint32_t stage_idx;
    uint16_t input_slot;
    uint16_t output_slot;
    uint16_t residual_slot;
    uint16_t flags;
    uint32_t output_cols;
    StageDirective stage;
};

struct GroupNodeTemplate {
    uint32_t group_off;
    uint32_t group_count;
    uint16_t n_slabs;
    uint16_t n_fanout_slabs;
    uint16_t layer_idx;
    uint16_t node_kind;
    uint16_t flags;
    uint16_t _pad;
};

// Device ABI is a shallow immutable view. S1 owns the backing allocations and
// publishes this header transactionally with PipelineProgram. The runtime
// graph is group-authoritative: one immutable ListGroupTemplate per SOP stage,
// realized into per-tile lists inside each ScoreBoard's DynamicGraphInstance.
struct GraphProgram {
    uint32_t entry_pc;
    const GroupNodeTemplate* group_nodes;
    const ListGroupTemplate* groups;
    uint32_t n_group_nodes;
    uint32_t n_groups;
};

// The slab colours of one node: stage `s` reads in_slot[s] (and res_slot[s])
// and writes out_slot[s]; the last `n_fanout` colours are an unmasked
// fan-out's extra sinks.
struct NodeSlabSlots {
    bool     valid;
    uint32_t n_slabs;
    uint32_t n_stages;
    uint32_t n_fanout;
    uint16_t in_slot[MAX_PIPELINE_STAGES];
    uint16_t out_slot[MAX_PIPELINE_STAGES];
    uint16_t res_slot[MAX_PIPELINE_STAGES];
};

// Read node `pc`'s colours from its group templates. The production graph
// publishes no per-tile lists, so the groups are the only place they live.
__host__ __device__ inline bool ReadNodeSlabSlots(
    const GraphProgram* g, uint32_t pc, NodeSlabSlots& out)
{
    out.valid = false;
    out.n_slabs = 0u;
    out.n_stages = 0u;
    out.n_fanout = 0u;
    for (uint32_t i = 0u; i < MAX_PIPELINE_STAGES; i++) {
        out.in_slot[i] = kInvalidSlabSlot;
        out.out_slot[i] = kInvalidSlabSlot;
        out.res_slot[i] = kInvalidSlabSlot;
    }
    if (g == nullptr || g->group_nodes == nullptr || g->groups == nullptr ||
        pc >= g->n_group_nodes) {
        return false;
    }
    const GroupNodeTemplate& node = g->group_nodes[pc];
    if (node.group_count == 0u ||
        (uint64_t)node.group_off + node.group_count > (uint64_t)g->n_groups) {
        return false;
    }
    for (uint32_t i = 0u; i < node.group_count; i++) {
        const ListGroupTemplate& G = g->groups[node.group_off + i];
        if (G.stage_idx >= MAX_PIPELINE_STAGES) return false;
        if (G.stage_idx + 1u > out.n_stages) out.n_stages = G.stage_idx + 1u;
        out.in_slot[G.stage_idx] = G.input_slot;
        out.out_slot[G.stage_idx] = G.output_slot;
        out.res_slot[G.stage_idx] = G.residual_slot;
    }
    out.n_slabs = node.n_slabs;
    out.n_fanout = node.n_fanout_slabs;
    if (out.n_slabs == 0u || out.n_slabs > (uint32_t)M_MAX) return false;
    if (out.n_fanout >= out.n_slabs) return false;
    out.valid = true;
    return true;
}

// ---- S1: per-batch instantiation -----------------------------------------

// The dynamic initializer is the only runtime path: the retired per-tile CSR
// runtime (InitBatch / AcquireJob / RetireJob on GraphInstance) is gone.

enum class GraphInitStatus : uint8_t {
    Ok = 0,
    NoGraph,          // no graph published for this device
    PcOutOfRange,     // pc >= n_group_nodes: program and graph disagree
    ListCapacity,     // realized group/list count exceeds a capacity bound
};

// Written by thread 0 of the initializing CTA; valid after the initializer
// returns (it ends on a __syncthreads()).
struct GraphBatchStats {
    GraphInitStatus status;
    uint32_t n_lists;
    uint32_t n_jobs_expected;   // sum over lists — the shadow comparison value
    uint32_t n_roots;           // lists published to the frontier
    uint32_t n_zero_lists;      // lists retired at init by zero-job propagation
    uint32_t n_unbound_slots;   // header slots with no live ReservedSet slab
};

// ---- S3: bounded, read-only health sweep ---------------------------------
//
// Pure ordinary loads over the scoreboards; no CAS, no contended atomic, no
// lock, and a bound of n_sb x O(1) plus one node's list count for the first
// stalled board. It detects and reports; it never repairs. The recovery for a
// wedged persistent kernel is a restart, and a watchdog that tried to fix
// state would be one more thing that can itself wedge.
//
// Called by a SINGLE thread (JobIssuer thread 0) — one JobIssuer per device, so
// the tracker needs no synchronization.
__device__ void SampleHealth(
    ScoreBoard* const* sbs, uint32_t n_sb, uint64_t now_ns,
    uint32_t stall_report_ms, HealthTracker* tracker, DeviceHealth* out);

// ---- S5: per-node runtime, so a job can be DERIVED rather than stored -----
//
// Everything a Job carries is either per-STAGE (operands, weights, dtypes,
// strides, extents — JobIssuer resolves all of it once) or a pure function of
// the tile index (bounds and the completion/dependency keys). So one prototype
// plus one decode reproduces any job of a stage, and the queue that used to
// hold every stamped job is not needed to hold anything.
//
// This keeps the address-decode / mechanical-execute split intact: the issuer
// still resolves every pointer, the worker still only consumes.
struct StageRuntime {
    StageDirective stage;
    uint32_t rows;
    uint32_t cols;
    // The SOP tiling strategy's answer for this batch. The issuer calls the
    // strategy once; InitDynamicBatch derives the stage shape from this copy.
    tapid::TileChoice choice;
    // WorkerOP reduction contract copied with the runtime choice so dynamic
    // graph realization can revalidate partial RowReduce tiles without
    // changing StageDirective's fixed ABI.
    uint32_t reduction_width;
};

struct NodeRuntime {
    StageRuntime stage[MAX_PIPELINE_STAGES];
    Job proto[MAX_PIPELINE_STAGES];
    uint32_t n_stages;
    uint32_t _pad[3];
};

// Production dynamic initializer. The immutable graph contributes topology
// and shape declarations; NodeRuntime contributes the issue-time resolved
// extents. It is collective over the JobIssuer CTA.
__device__ void InitDynamicBatch(
    ScoreBoard* sb, const GraphProgram* graph, const NodeRuntime* rt,
    uint32_t pc, int32_t epoch_id, uint32_t tid, uint32_t stride,
    GraphBatchStats* stats);

}  // namespace tapid::graph

#endif  // GRAPH_ORCHESTRATION_CUH
