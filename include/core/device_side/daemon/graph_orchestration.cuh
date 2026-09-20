#ifndef GRAPH_ORCHESTRATION_CUH
#define GRAPH_ORCHESTRATION_CUH

#include <cstdint>

#include <cuda/atomic>

#include "core/shared/buffer_types.cuh"
#include "core/shared/capacity.cuh"
#include "core/shared/graph_instance.cuh"
#include "tapid/sop.cuh"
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

__host__ __device__ inline bool AcquireDynamicJob(
    DynamicGraphInstance& graph, uint32_t rotation, DynamicJob* out)
{
    const uint32_t list_idx = DynamicFrontierPop(graph.frontier, rotation);
    if (list_idx == UINT32_MAX || list_idx >= graph.n_lists) return false;
    DynamicListState& list = graph.lists[list_idx];
    const uint32_t job = list.next_job.fetch_add(1u, cuda::memory_order_acq_rel);
    if (job >= list.jobs_expected) {
        if (job == list.jobs_expected)
            DynamicFrontierClearList(graph.frontier, list_idx);
        return false;
    }
    return DeriveDynamicJob(graph, list.group_id, list_idx, job, out);
}

__host__ __device__ inline bool RetireDynamicJob(
    DynamicGraphInstance& graph, const DynamicJob& job)
{
    DynamicListState& source = graph.lists[job.list_idx];
    const uint32_t previous = source.jobs_finished.fetch_add(
        1u, cuda::memory_order_release);
    const uint32_t next_idx = job.group_idx + 1u;
    // List completion transition: exactly one CTA per list gets here.
    if (previous + 1u == source.jobs_expected) {
        DynamicFrontierClearList(graph.frontier, job.list_idx);
        const DynamicGroupState& current = graph.groups[job.group_idx];
        DynamicListState* first_unlocked = nullptr;
        // A row-striped Sequence stage is an ordered recurrence. Its next
        // chunk has one extra dependency on this list, in addition to the
        // normal previous-stage row overlap dependencies.
        const uint32_t current_list = job.list_idx - current.list_base;
        if (StageDirectiveShape(current.stage) == StageShape::Sequence &&
            current.stage.dep != StageDependency::FullBarrier &&
            current_list + 1u < current.list_count) {
            const uint32_t successor_idx = job.list_idx + 1u;
            DynamicListState& successor = graph.lists[successor_idx];
            if (successor.deps.fetch_sub(1u, cuda::memory_order_acq_rel) == 1u &&
                successor.jobs_expected != 0u) {
                DynamicFrontierPublish(graph.frontier, successor_idx);
                first_unlocked = &successor;
            }
        }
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
                    if (first_unlocked == nullptr) first_unlocked = &successor;
                }
            }
        }
    }
    // SOP completion is a node-level verdict. The CTA that finishes a list is
    // not necessarily the one whose job is the node's last: another job of the
    // same list can reach the total counter after it. So always evaluate the
    // verdict, and bump the total last, with release, so the CTA that observes
    // the final value has also observed every list-completion write above.
    const uint32_t total = graph.jobs_finished_total.fetch_add(
        1u, cuda::memory_order_release) + 1u;
    return total == graph.jobs_expected_total.load(cuda::memory_order_acquire);
}

// A ListTemplate slot that names no logical buffer (a stage with no residual).
inline constexpr uint16_t kInvalidSlabSlot = 0xFFFFu;

// ListTemplate::flags
inline constexpr uint16_t kListRootFlag = 1u << 0u;
inline constexpr uint16_t kListTerminalFlag = 1u << 1u;
// This stage's column width is inherited from the node's INPUT BLOCK rather
// than declared by the SOP, so its column-group count is only knowable at
// issue time. The topology is unaffected — a column group never creates a
// list — so this changes n_jobs_expected and nothing else. Exactly parallel
// to how row groups are resolved against the runtime row count.
inline constexpr uint16_t kListColsFromInput = 1u << 2u;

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

// Immutable, load-built description of one dependency list. Successors live in
// GraphProgram::succ_pool as a compact CSR range [succ_off, succ_off+n_succ).
struct ListTemplate {
    uint16_t tmpl_id;
    uint16_t stage_idx;
    uint16_t row_group;
    uint16_t col_group;
    uint16_t n_deps;
    uint16_t n_succ;
    uint32_t succ_off;
    uint16_t input_slot;
    uint16_t output_slot;
    uint16_t residual_slot;
    uint16_t flags;
    tapid::StageTilePlan plan;
};

// DependencyList / GraphFrontier / GraphInstance and the frontier primitives
// live in graph_instance.cuh — ScoreBoard embeds them, so they must not depend
// on this header's SOP/DataBlock surface. See that file for the split rationale.

// One unrolled program step owns contiguous template and successor ranges.
struct GraphNodeTemplate {
    uint32_t list_off;
    uint32_t list_count;
    uint32_t succ_off;
    uint32_t succ_count;
    uint16_t n_slabs;
    // Of those slabs, how many are the fan-out's EXTRA sinks (the primary sink
    // is the last stage's output_slot, and is not counted here). They are the
    // final `n_fanout_slabs` colours by construction — see AssignStaticSlabs.
    uint16_t n_fanout_slabs;
    uint16_t layer_idx;
    uint16_t node_kind;
    uint16_t flags;
};

// Device ABI is a shallow immutable view. S1 owns the backing allocations and
// publishes this header transactionally with PipelineProgram.
struct GraphProgram {
    const GraphNodeTemplate* nodes;
    const ListTemplate* lists;
    const uint16_t* succ_pool;
    uint32_t n_nodes;
    uint32_t n_lists;
    uint32_t n_edges;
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

struct WorkerCtx {
    DependencyList* current_list;
    // current_list points into one ScoreBoard's embedded lists[] arena.  A
    // persistent worker scans multiple boards, so the owner travels with the
    // cached pointer and AcquireJob can discard it before crossing arenas.
    ScoreBoard* current_sb;
    // ...and the board itself is recycled. A cached list survives InitBatch —
    // same address, same board, reset counters — so next_tile < expected reads
    // true again for the NEXT batch and the work-first path would continue on a
    // list that batch has not unlocked yet. The epoch is what makes the cache
    // stale at a batch boundary.
    int32_t current_epoch;
};

enum class Retire : uint8_t {
    Continue = 0,
    SopComplete = 1,
};


// ---- S1: per-batch instantiation -----------------------------------------

// Why InitBatch takes resolved slab pointers instead of the ReservedSet itself
// (design §4 shows `const ReservedSet&`): BlockRef -> DataBlock* resolution
// lives in the scheduler TU and needs d_config's pool tables. Handing in the
// already-resolved array keeps this TU free of the daemon surface, which is
// also what lets graph_runtime_test drive InitBatch without a live daemon.
// The information content is identical.

enum class GraphInitStatus : uint8_t {
    Ok = 0,
    NoGraph,          // no graph published for this device
    PcOutOfRange,     // pc >= n_nodes: program and graph disagree
    ListCapacity,     // node list_count > kMaxListsPerNode (build bug)
    EdgeOutOfRange,   // CSR successor outside its node's list range
    BackEdge,         // successor index <= source: cascade order broken
};

// Written by thread 0 of the initializing CTA; valid after InitBatch returns
// (it ends on a __syncthreads()).
struct GraphBatchStats {
    GraphInitStatus status;
    uint32_t n_lists;
    uint32_t n_jobs_expected;   // sum over lists — the shadow comparison value
    uint32_t n_roots;           // lists published to the frontier
    uint32_t n_zero_lists;      // lists retired at init by zero-job propagation
    uint32_t n_unbound_slots;   // header slots with no live ReservedSet slab
};

// Number of row groups a stage's plan actually covers at `rows`. The template
// is built at the carrier maximum (N_ROWS_BUFFER), so a smaller batch leaves a
// suffix of row groups with zero jobs rather than a differently shaped graph.
__host__ __device__ inline uint32_t ActiveRowGroups(
    const tapid::StageTilePlan& plan, uint32_t rows)
{
    if (plan.tile_rows == 0u || plan.completion_rows == 0u) return 0u;
    const uint32_t groups = (rows + plan.tile_rows - 1u) / plan.tile_rows;
    return groups < (uint32_t)plan.completion_rows
               ? groups : (uint32_t)plan.completion_rows;
}

// Column groups this list actually covers. Declared widths are load-time
// constants and the template already holds the answer; an inherited width is
// resolved against the node's runtime input width the same way rows are.
__host__ __device__ inline uint32_t ActiveColGroups(
    const ListTemplate& tmpl, uint32_t input_cols)
{
    if ((tmpl.flags & kListColsFromInput) == 0u)
        return (uint32_t)tmpl.plan.completion_cols;
    if (tmpl.plan.tile_cols == 0u) return 0u;
    return (input_cols + tmpl.plan.tile_cols - 1u) / tmpl.plan.tile_cols;
}

// Jobs this list owns: one tile per active column group while the row group is
// inside the batch, zero once the batch runs out of rows.
__host__ __device__ inline uint32_t ListJobsExpected(
    const ListTemplate& tmpl, uint32_t rows, uint32_t input_cols)
{
    return tmpl.row_group < ActiveRowGroups(tmpl.plan, rows)
               ? ActiveColGroups(tmpl, input_cols) : 0u;
}

// COLLECTIVE over the calling CTA: `tid`/`stride` must cover [0, blockDim) and
// every thread must reach the call (two internal __syncthreads()).
//
// Order is load-bearing (design §5): every list's n_jobs_expected, deps and
// header pointers are written and fenced BEFORE any dependency is released or
// any root bit is published, so a consumer that observes a frontier bit always
// observes a fully formed list.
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
    tapid::StageTilePlan plan;
    tapid::StageTilePlan prev_plan;
    tapid::TileStrategy strategy;
    StageDirective stage;
    StageDirective prev_stage;
    uint32_t rows;
    uint32_t cols;
    uint32_t has_prev;
    // The SOP tiling strategy's answer for this batch. The issuer calls the
    // strategy once; InitDynamicBatch derives the stage shape from this copy.
    tapid::TileChoice choice;
    // WorkerOP reduction contract copied with the runtime choice so dynamic
    // graph realization can revalidate partial RowReduce tiles without
    // changing StageDirective's fixed ABI.
    uint32_t reduction_width;
    // The strategy's own input, captured rather than read from d_config: it
    // keeps this TU free of the daemon surface, which is what lets the runtime
    // gate drive DeriveJob without a live daemon.
    BatchContext* batch_ctx;
};

struct NodeRuntime {
    StageRuntime stage[MAX_PIPELINE_STAGES];
    Job proto[MAX_PIPELINE_STAGES];
    uint32_t n_stages;
    uint32_t _pad[3];
};

// Rebuild the Job for (list, tile). `tile` is LOCAL to the list; the strategy
// decodes against the stage-global index, which is what the completion bitmaps
// and dependency keys are expressed in.
__device__ bool DeriveJob(
    ScoreBoard* sb, const GraphProgram* graph, const NodeRuntime* rt,
    uint32_t list_idx, uint32_t tile, Job* out);

// ---- S5: acquisition from the ready frontier ------------------------------
//
// fetch_frontier and fetch_one_job are ONE call. Split, the list a worker just
// popped can be drained by someone else before it claims a tile, and the worker
// has to loop back on its own. Merged, the graph does pop -> probe-exhausted ->
// claim -> derive internally, and `w.current_list` means a worker draining one
// list never touches the frontier at all.
//
// There is no separate "check dependencies" call: a list on the frontier is by
// definition unlocked, so an acquired tile is always runnable.
//
// Returns the claimed list and tile through `out_list` / `out_tile`; the caller
// derives the Job from the immutable template plus the list header.
__device__ bool AcquireJob(
    ScoreBoard* sb, const GraphProgram* graph, uint32_t worker_rotation,
    WorkerCtx& w, uint32_t* out_list, uint32_t* out_tile);

// ---- S4: completion-driven dependency resolution --------------------------
//
// The "finished" transition and the successor resolution are two halves of the
// SAME fetch_add verdict; splitting them into separate calls would give the
// second half a chance to be skipped or re-entered, and exactly-once dies with
// it. Exactly one CTA per list observes prev + 1 == expected and runs the
// successor walk.
//
// Called by a single thread of the completing worker CTA.
__device__ Retire RetireJob(
    ScoreBoard* sb, const GraphProgram* graph, uint32_t list_idx, WorkerCtx& w);

// (stage, row group) -> list index within this node. kInvalidTmplId when the
// batch has no graph instance or the pair is outside it.
__device__ __host__ inline uint32_t ListIndexFor(
    const GraphInstance& inst, uint32_t stage_idx, uint32_t row_group)
{
    if (inst.n_lists == 0u || stage_idx >= inst.stage_count) return kInvalidTmplId;
    const uint32_t idx = (uint32_t)inst.stage_list_off[stage_idx] + row_group;
    return idx < inst.n_lists ? idx : kInvalidTmplId;
}

__device__ void InitBatch(
    ScoreBoard* sb, const GraphProgram* graph, uint32_t pc, uint32_t rows,
    uint32_t input_cols, int32_t epoch_id, DataBlock* const* slabs,
    uint32_t n_slabs, uint32_t tid, uint32_t stride, GraphBatchStats* stats);

// Production dynamic initializer. The immutable graph contributes topology
// and shape declarations; NodeRuntime contributes the issue-time resolved
// extents. It is collective over the JobIssuer CTA.
__device__ void InitDynamicBatch(
    ScoreBoard* sb, const GraphProgram* graph, const NodeRuntime* rt,
    uint32_t pc, int32_t epoch_id, uint32_t tid, uint32_t stride,
    GraphBatchStats* stats);

}  // namespace tapid::graph

#endif  // GRAPH_ORCHESTRATION_CUH
