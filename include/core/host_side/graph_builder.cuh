#ifndef GRAPH_BUILDER_CUH
#define GRAPH_BUILDER_CUH

#include <cstdint>
#include <utility>
#include <vector>

#include "core/shared/capacity.cuh"
#include "core/device_side/daemon/graph_orchestration.cuh"
#include "core/shared/pipeline_validate.cuh"
#include "core/shared/sop_registry.cuh"
#include "tapid/stage_tiling.cuh"

namespace tapid::graph {

enum class GraphBuildStatus : uint8_t {
    Ok = 0,
    NullOutput,
    InvalidSop,
    InvalidProgram,
    MissingSop,
    MissingWorkerDescriptor,
    InvalidStageExtent,
    MissingStageGeometry,
    InvalidTilePlan,
    InvalidTopology,
    ShapeNotStatic,
    RowCapacityExceeded,
    StageCapacityExceeded,
    ListCapacityExceeded,
    EdgeCapacityExceeded,
    ShapeMismatch,
    InvalidDependency,
    CarrierCapacityExceeded,
    SharedMemoryCapacityExceeded,
    DuplicateSopTiling,
    TilingStrategyCountMismatch,
    TilingStrategyRejected,
    InvalidTileChoice,
    WorkerTileCapacityExceeded,
};

inline constexpr uint16_t kListRoot = kListRootFlag;
inline constexpr uint16_t kListTerminal = kListTerminalFlag;

// Fixed-capacity host staging for one Qwen node. BuildNodeGraph constructs a
// private candidate and publishes it only on success, so a rejected program
// cannot leave a partially usable topology behind.
struct NodeGraphStorage {
    GraphNodeTemplate node;
    ListTemplate lists[tapid::capacity::kMaxListsPerNode];
    uint16_t succ_pool[tapid::capacity::kMaxEdgesPerNode];
};

struct GroupNodeStorage {
    GroupNodeTemplate node;
    ListGroupTemplate groups[capacity::kMaxStagesPerNode];
    TileChoice choices[capacity::kMaxStagesPerNode];
};

struct GraphProgramHost {
    std::vector<GraphNodeTemplate> nodes;
    std::vector<ListTemplate> lists;
    std::vector<uint16_t> succ_pool;
    std::vector<GroupNodeTemplate> group_nodes;
    std::vector<ListGroupTemplate> groups;
    uint32_t entry_pc{INVALID_PC};

    GraphProgram View() const
    {
        return GraphProgram{
            nodes.empty() ? nullptr : nodes.data(),
            lists.empty() ? nullptr : lists.data(),
            succ_pool.empty() ? nullptr : succ_pool.data(),
            (uint32_t)nodes.size(), (uint32_t)lists.size(),
            (uint32_t)succ_pool.size(), entry_pc,
            group_nodes.empty() ? nullptr : group_nodes.data(),
            groups.empty() ? nullptr : groups.data(),
            (uint32_t)group_nodes.size(), (uint32_t)groups.size()};
    }
};

// True when ApplyDimRule takes this stage's output width from its own params
// instead of inheriting the incoming width. A stage that inherits is only
// load-time knowable if what it inherits already was.
inline bool StageDeclaresItsOwnWidth(
    const KernelDescriptor& desc, const StageDirective& stage)
{
    return desc.dim_rule == KernelDimRule::GemmLike
               ? stage.params.gemm.tile_n != 0u
               : stage.params.gemm.tile_k != 0u;
}

// `cols_static` carries whether the incoming width is a load-time constant. It
// starts FALSE at a program entry: that width is a property of the admitted
// DataBlock, not of the program. A stage that inherits it keeps a load-time
// TOPOLOGY (a column group never creates a list) but its column-group COUNT is
// only knowable at issue time, so its lists are marked kListColsFromInput and
// resolved in InitBatch, exactly as row groups are.
inline GraphBuildStatus ResolveStageExtent(
    const StageDirective& stage, uint32_t rows, uint32_t input_cols,
    KernelExtent* out, bool cols_static = true, bool* cols_static_out = nullptr)
{
    if (out == nullptr) return GraphBuildStatus::InvalidStageExtent;
    const KernelDescriptor* descriptor =
        HostWorkerDescriptorFor(stage.func);
    if (descriptor == nullptr)
        return GraphBuildStatus::MissingWorkerDescriptor;
    const uint32_t inner_k = stage.params.gemm.tile_k != 0u
        ? stage.params.gemm.tile_k : input_cols;
    const KernelExtent extent =
        ApplyDimRule(*descriptor, stage.params, rows, inner_k);
    if (extent.rows != rows || extent.cols == 0u || extent.inner_K == 0u ||
        extent.inner_K > input_cols || extent.cols > TOKEN_COL_CAP) {
        return GraphBuildStatus::InvalidStageExtent;
    }
    const bool out_static =
        cols_static || StageDeclaresItsOwnWidth(*descriptor, stage);
    if (cols_static_out != nullptr) *cols_static_out = out_static;
    *out = extent;
    return GraphBuildStatus::Ok;
}

inline bool ValidateStageTopology(
    const LegacyStageGeometry& geometry,
    const LegacyStageTileInput& input,
    const StageTilePlan& plan)
{
    RectTopologyValidator validator{};
    if (!BeginRectTopologyValidation(validator, plan)) return false;
    for (uint32_t tile_idx = 0u; tile_idx < plan.job_count; ++tile_idx) {
        DecodedTile tile{};
        if (!geometry.decode(input, plan, tile_idx, tile) ||
            tile.row_beg >= tile.row_end || tile.col_beg >= tile.col_end ||
            tile.row_end > input.rows || tile.col_end > input.cols ||
            !AddRectTopologyTile(validator, plan, tile)) {
            return false;
        }
        if (input.previous_plan != nullptr && input.previous_stage != nullptr &&
            !DependencyKeysInPlan(
                input.previous_stage->dep, *input.previous_plan, tile)) {
            return false;
        }
    }
    return FinishRectTopologyValidation(
        validator, plan, input.rows, input.cols);
}

// The static graph ABI is retained only for compatibility tests and old graph
// readers. Its geometry is now derived directly from the stage shape; active
// graph construction uses SopTiling below and has no second registry plane.
inline bool DefaultLegacyPlan(
    const LegacyStageTileInput& input, StageTilePlan& out)
{
    if (input.stage == nullptr) return false;
    uint32_t tile_rows = (uint32_t)ROW_DIM_PER_BLOCK;
    uint32_t tile_cols = (uint32_t)COL_DIM_PER_BLOCK;
    if (input.stage->shape == StageShape::RowReduce) {
        tile_cols = input.cols;
    } else if (input.stage->shape == StageShape::Sequence) {
        tile_rows = input.rows;
    } else if (input.stage->shape != StageShape::Uniform) {
        return false;
    }
    out = PlanRect2D(input.rows, input.cols, tile_rows, tile_cols);
    return out.job_count != 0u;
}

inline bool DefaultLegacyDecode(
    const LegacyStageTileInput& input, const StageTilePlan& plan,
    uint32_t tile_idx, DecodedTile& out)
{
    return DecodeRect2D(input.rows, input.cols, plan.tile_rows, plan.tile_cols,
                        plan, tile_idx, &out) &&
           ResolveRectDependencies(input.previous_plan, input.previous_stage,
                                   &out);
}

inline LegacyStageGeometry LegacyGeometryFor(const StageDirective& stage)
{
    (void)stage;
    return LegacyStageGeometry{DefaultLegacyPlan, DefaultLegacyDecode};
}

inline GraphBuildStatus BuildNodeGraph(
    const Step& step, const SOP& sop, uint32_t rows, uint32_t input_cols,
    NodeGraphStorage* out, bool cols_static = true,
    bool* cols_static_out = nullptr,   // `rows` is the carrier maximum; a SOP
                                       // that pins tile_m overrides it below
    uint32_t* out_cols = nullptr)      // width leaving this node
{
    if (out == nullptr) return GraphBuildStatus::NullOutput;
    if (sop.n_stages == 0u || sop.n_stages > MAX_PIPELINE_STAGES)
        return GraphBuildStatus::InvalidSop;
    if (sop.n_stages > tapid::capacity::kMaxStagesPerNode)
        return GraphBuildStatus::StageCapacityExceeded;

    NodeGraphStorage candidate{};
    candidate.node.layer_idx = step.layer_idx;
    candidate.node.node_kind = (uint16_t)step.node_kind;
    candidate.node.flags = step.flags;

    // A SOP may PIN its own row count through GemmParams::tile_m, in which case
    // its grid is fixed and the deployment carrier maximum is simply the wrong
    // shape to template it at. ApplyDimRule reads the same field, and
    // StageExtentFits already requires a batch to match it exactly, so building
    // the node at its declared rows is the only shape it can ever run.
    for (uint32_t i = 0u; i < sop.n_stages; ++i) {
        const uint32_t pinned = sop.stage[i].params.gemm.tile_m;
        if (pinned != 0u && (pinned & KERNEL_PARAM_METADATA_FLAG) == 0u) {
            rows = pinned;
            break;
        }
    }

    // A zero-row batch has no runnable lists, but remains a valid graph
    // instance so InitBatch can propagate completion without inventing tiles.
    if (rows == 0u) {
        if (cols_static_out != nullptr) *cols_static_out = cols_static;
        if (out_cols != nullptr) *out_cols = input_cols;
        *out = candidate;
        return GraphBuildStatus::Ok;
    }
    if (input_cols == 0u) return GraphBuildStatus::InvalidTilePlan;

    StageTilePlan plans[tapid::capacity::kMaxStagesPerNode]{};
    uint32_t stage_list_off[tapid::capacity::kMaxStagesPerNode]{};
    bool stage_cols_from_input[tapid::capacity::kMaxStagesPerNode]{};
    uint32_t logical_cols = input_cols;
    uint32_t list_count = 0u;

    for (uint32_t stage_idx = 0u; stage_idx < sop.n_stages; ++stage_idx) {
        const StageDirective& stage = sop.stage[stage_idx];
        KernelExtent extent{};
        const GraphBuildStatus extent_status = ResolveStageExtent(
            stage, rows, logical_cols, &extent, cols_static, &cols_static);
        if (extent_status != GraphBuildStatus::Ok) return extent_status;
        stage_cols_from_input[stage_idx] = !cols_static;
        logical_cols = extent.cols;
        const LegacyStageGeometry geometry = LegacyGeometryFor(stage);
        const LegacyStageTileInput input{
            nullptr, &stage, rows, logical_cols,
            stage_idx == 0u ? nullptr : &plans[stage_idx - 1u],
            stage_idx == 0u ? nullptr : &sop.stage[stage_idx - 1u]};
        if (geometry.plan == nullptr || geometry.decode == nullptr ||
            !geometry.plan(input, plans[stage_idx]) ||
            plans[stage_idx].job_count == 0u ||
            plans[stage_idx].completion_rows == 0u ||
            plans[stage_idx].completion_cols == 0u) {
            return GraphBuildStatus::InvalidTilePlan;
        }
        // The capacity that actually matters is the row-group count, which is
        // what sizes DependencyList[] and the frontier bitmap. A strategy is
        // free to tile rows more finely than ROW_DIM_PER_BLOCK as long as the
        // node's grid still fits — rejecting on tile_rows alone turned a
        // legitimate 64-row drop-in strategy into a graphless program.
        if (plans[stage_idx].completion_rows > tapid::capacity::kListGroupCap) {
            return GraphBuildStatus::RowCapacityExceeded;
        }
        if (!ValidateStageTopology(geometry, input, plans[stage_idx]))
            return GraphBuildStatus::InvalidTopology;
        // An inherited width is resolved at issue time as
        // ceil(actual_cols / tile_cols), which is only right when tile_cols is
        // itself independent of the width the template was built at. The two
        // in-tree shapes qualify: a fixed COL_DIM_PER_BLOCK tile, and a
        // full-width tile (which always yields exactly one column group).
        // Anything else has no load-time template and is refused outright.
        if (stage_cols_from_input[stage_idx] &&
            plans[stage_idx].tile_cols != (uint16_t)COL_DIM_PER_BLOCK &&
            plans[stage_idx].tile_cols != (uint16_t)logical_cols) {
            return GraphBuildStatus::ShapeNotStatic;
        }

        stage_list_off[stage_idx] = list_count;
        const uint32_t next_count =
            list_count + plans[stage_idx].completion_rows;
        if (next_count > tapid::capacity::kMaxListsPerNode)
            return GraphBuildStatus::ListCapacityExceeded;

        for (uint32_t row = 0u; row < plans[stage_idx].completion_rows; ++row) {
            ListTemplate& list = candidate.lists[list_count];
            list.tmpl_id = (uint16_t)list_count;
            list.stage_idx = (uint16_t)stage_idx;
            list.row_group = (uint16_t)row;
            list.col_group = 0u;
            list.input_slot = kInvalidSlabSlot;
            list.output_slot = kInvalidSlabSlot;
            list.residual_slot = kInvalidSlabSlot;
            list.flags = stage_idx == 0u ? kListRoot : 0u;
            if (stage_idx + 1u == sop.n_stages) list.flags |= kListTerminal;
            if (stage_cols_from_input[stage_idx])
                list.flags |= kListColsFromInput;
            list.plan = plans[stage_idx];
            ++list_count;
        }
    }

    uint32_t edge_count = 0u;
    for (uint32_t stage_idx = 0u; stage_idx + 1u < sop.n_stages;
         ++stage_idx) {
        const StageTilePlan& previous = plans[stage_idx];
        const StageTilePlan& current = plans[stage_idx + 1u];
        const uint32_t previous_off = stage_list_off[stage_idx];
        const uint32_t current_off = stage_list_off[stage_idx + 1u];
        const StageDependency dep = sop.stage[stage_idx].dep;

        for (uint32_t src_row = 0u; src_row < previous.completion_rows;
             ++src_row) {
            ListTemplate& source = candidate.lists[previous_off + src_row];
            source.succ_off = edge_count;
            for (uint32_t dst_row = 0u; dst_row < current.completion_rows;
                 ++dst_row) {
                bool connected = dep == StageDependency::FullBarrier;
                if (!connected) {
                    const uint32_t dst_beg = dst_row * current.tile_rows;
                    const uint32_t dst_end =
                        (dst_beg + current.tile_rows < rows)
                            ? dst_beg + current.tile_rows : rows;
                    const uint32_t mapped = dst_beg / previous.tile_rows;
                    connected = mapped == src_row &&
                        dst_end <= (mapped + 1u) * previous.tile_rows;
                }
                if (!connected) continue;
                if (edge_count >= tapid::capacity::kMaxEdgesPerNode)
                    return GraphBuildStatus::EdgeCapacityExceeded;
                candidate.succ_pool[edge_count++] =
                    (uint16_t)(current_off + dst_row);
                ++source.n_succ;
                ++candidate.lists[current_off + dst_row].n_deps;
            }
        }
    }
    if (sop.n_stages != 0u) {
        const uint32_t terminal_off = stage_list_off[sop.n_stages - 1u];
        for (uint32_t row = 0u;
             row < plans[sop.n_stages - 1u].completion_rows; ++row) {
            candidate.lists[terminal_off + row].succ_off = edge_count;
        }
    }

    if (cols_static_out != nullptr) *cols_static_out = cols_static;
    if (out_cols != nullptr) *out_cols = logical_cols;
    candidate.node.list_off = 0u;
    candidate.node.list_count = list_count;
    candidate.node.succ_off = 0u;
    candidate.node.succ_count = edge_count;
    *out = candidate;
    return GraphBuildStatus::Ok;
}

struct LogicalBufferRange {
    uint16_t definition;
    uint16_t last_consumer;
    bool dedicated;
};

// Work slabs this node's FAN-OUT takes from the local ledger, including the
// primary sink. Only an unmasked BulkByDevice takes more than one: a masked
// route's destinations are receiver ring capacity claimed on the peer, so they
// are not this node's slabs at all, and every other rule has exactly one sink.
//
// `n_devices` is the launched topology, which is what bounds the runtime claim
// too (issue #63). The host knows it at set_program time and it is the same
// number on every card.
__host__ __device__ inline uint32_t SopLocalSinkSlabs(
    const SOP& sop, uint32_t n_devices)
{
    if (sop.fanout != FanoutRule::BulkByDevice) return 1u;
    if (sop.stage[0].params.gemm.split_k != 0u) return 1u;   // masked
    if (n_devices == 0u) return 1u;
    const uint32_t declared = sop.combine_rule.expected_static != 0u
                                  ? (uint32_t)sop.combine_rule.expected_static
                                  : n_devices;
    const uint32_t n = declared < n_devices ? declared : n_devices;
    return n == 0u ? 1u : n;
}

enum class SlabColorStatus : uint8_t {
    Ok = 0,
    NullOutput,
    ReadBeforeWrite,
    MissingWorkerDescriptor,
    CapacityExceeded,
};

inline bool ClosedIntervalsOverlap(
    const LogicalBufferRange& a, const LogicalBufferRange& b)
{
    return !(a.last_consumer < b.definition ||
             b.last_consumer < a.definition);
}

inline SlabColorStatus ColorSlabIntervals(
    const LogicalBufferRange* ranges, uint32_t n_ranges,
    uint16_t* slots, uint16_t* n_slabs)
{
    if (ranges == nullptr || slots == nullptr || n_slabs == nullptr)
        return SlabColorStatus::NullOutput;
    if (n_ranges > UINT16_MAX) return SlabColorStatus::CapacityExceeded;

    uint16_t used = 0u;
    for (uint32_t i = 0u; i < n_ranges; ++i) {
        if (ranges[i].definition > ranges[i].last_consumer)
            return SlabColorStatus::ReadBeforeWrite;
        if (ranges[i].dedicated) {
            slots[i] = used++;
            continue;
        }
        uint16_t slot = 0u;
        for (;; ++slot) {
            bool conflict = false;
            for (uint32_t prior = 0u; prior < i; ++prior) {
                if (slots[prior] == slot &&
                    (ranges[prior].dedicated ||
                     ClosedIntervalsOverlap(ranges[prior], ranges[i]))) {
                    conflict = true;
                    break;
                }
            }
            if (!conflict) break;
            if (slot == UINT16_MAX) return SlabColorStatus::CapacityExceeded;
        }
        slots[i] = slot;
        if ((uint32_t)slot + 1u > used) used = (uint16_t)(slot + 1u);
    }
    *n_slabs = used;
    return SlabColorStatus::Ok;
}

// `n_devices` sizes the fan-out sink set; pass the launched topology.
inline SlabColorStatus AssignStaticSlabs(
    const SOP& sop, NodeGraphStorage* graph, uint32_t n_devices)
{
    if (graph == nullptr) return SlabColorStatus::NullOutput;
    if (sop.n_stages == 0u || sop.n_stages > tapid::capacity::kMaxStagesPerNode)
        return SlabColorStatus::CapacityExceeded;
    const uint32_t extra_sinks = SopLocalSinkSlabs(sop, n_devices) - 1u;
    if (extra_sinks + 1u > (uint32_t)MAX_DEVICES)
        return SlabColorStatus::CapacityExceeded;

    const KernelDescriptor* desc[tapid::capacity::kMaxStagesPerNode]{};
    uint16_t source_last_consumer = 0u;
    for (uint32_t stage = 0u; stage < sop.n_stages; ++stage) {
        desc[stage] = HostWorkerDescriptorFor(sop.stage[stage].func);
        if (desc[stage] == nullptr)
            return SlabColorStatus::MissingWorkerDescriptor;
        if (stage != 0u && desc[stage]->n_inputs > 1u)
            source_last_consumer = (uint16_t)stage;
    }

    // source + one output per stage + the fan-out's extra sinks. Every sink is
    // a DEDICATED range: its lifetime continues into CleanupTail, so it cannot
    // alias scratch. The extra sinks are appended last and every dedicated
    // range takes `used++`, so they occupy exactly the final `extra_sinks`
    // colours — which is how the runtime finds them from `n_fanout_slabs`
    // alone, and what graph_builder_test pins.
    LogicalBufferRange ranges[tapid::capacity::kMaxStagesPerNode + 1u + (uint32_t)MAX_DEVICES]{};
    uint16_t slots[tapid::capacity::kMaxStagesPerNode + 1u + (uint32_t)MAX_DEVICES]{};
    const uint32_t n_ranges = (uint32_t)sop.n_stages + 1u + extra_sinks;
    ranges[0] = LogicalBufferRange{0u, source_last_consumer, false};
    for (uint32_t stage = 0u; stage + 1u < sop.n_stages; ++stage) {
        ranges[1u + stage] = LogicalBufferRange{
            (uint16_t)stage, (uint16_t)(stage + 1u), false};
    }
    ranges[sop.n_stages] = LogicalBufferRange{
        (uint16_t)(sop.n_stages - 1u), sop.n_stages, true};
    for (uint32_t e = 0u; e < extra_sinks; ++e) {
        ranges[sop.n_stages + 1u + e] = LogicalBufferRange{
            (uint16_t)(sop.n_stages - 1u), sop.n_stages, true};
    }

    uint16_t n_slabs = 0u;
    const SlabColorStatus color =
        ColorSlabIntervals(ranges, n_ranges, slots, &n_slabs);
    if (color != SlabColorStatus::Ok) return color;

    for (uint32_t list_idx = 0u; list_idx < graph->node.list_count; ++list_idx) {
        ListTemplate& list = graph->lists[list_idx];
        const uint32_t stage = list.stage_idx;
        list.input_slot = slots[stage == 0u ? 0u : stage];
        list.output_slot = slots[stage + 1u];
        list.residual_slot =
            stage != 0u && desc[stage]->n_inputs > 1u
                ? slots[0] : kInvalidSlabSlot;
    }
    // The runtime binds colours out of a ReservedSet whose linear capacity is
    // M_MAX, and ReadGraphNodeSlots refuses a wider table. Refusing HERE makes
    // that a load-time rejection (set_program returns InvalidPayload) instead of
    // an issuer that treats every attempt as block pressure and retries for
    // ever. Registration's block-set cap is the same bound reached from the
    // declared side; this is the bound reached from the colouring's side, and
    // the colouring is what actually binds.
    if ((uint32_t)n_slabs > (uint32_t)M_MAX) return SlabColorStatus::CapacityExceeded;
    graph->node.n_slabs = n_slabs;
    graph->node.n_fanout_slabs = (uint16_t)extra_sinks;
    return SlabColorStatus::Ok;
}

inline GraphBuildStatus ValidateGroupStageContract(
    const StageDirective& stage, const KernelDescriptor& desc)
{
    if (stage.dep != StageDependency::TileLocal &&
        stage.dep != StageDependency::RowStripe &&
        stage.dep != StageDependency::FullBarrier) {
        return GraphBuildStatus::InvalidDependency;
    }
    if (StageDirectiveShape(stage) != desc.shape)
        return GraphBuildStatus::ShapeMismatch;
    if (desc.smem_bytes > capacity::kWorkerSmemBytes)
        return GraphBuildStatus::SharedMemoryCapacityExceeded;
    if (desc.n_inputs > MAX_JOB_INPUTS || desc.n_weights > MAX_JOB_WEIGHTS)
        return GraphBuildStatus::InvalidSop;
    return GraphBuildStatus::Ok;
}

inline GraphBuildStatus ResolveHostSopTiling(
    const Step& step, const SOP& sop, SopTiling* fallback,
    const SopTiling** out)
{
    if (fallback == nullptr || out == nullptr)
        return GraphBuildStatus::InvalidSop;
    const uint16_t id = (uint16_t)step.node_kind;
    if (HostSopTilingDuplicate(id))
        return GraphBuildStatus::DuplicateSopTiling;
    const SopTiling* tiling = HostSopTilingFor(id);
    if (tiling == nullptr) {
        *fallback = DefaultSopTiling(sop.n_stages);
        tiling = fallback;
    }
    *out = tiling;
    return GraphBuildStatus::Ok;
}

inline GraphBuildStatus ValidateSopTilingShape(
    const SOP& sop, const SopTiling& tiling)
{
    if (tiling.n_stages != sop.n_stages)
        return GraphBuildStatus::TilingStrategyCountMismatch;
    for (uint32_t stage = 0u; stage < sop.n_stages; ++stage) {
        if (tiling.stage[stage] == nullptr)
            return GraphBuildStatus::TilingStrategyRejected;
    }
    return GraphBuildStatus::Ok;
}

inline GraphBuildStatus ResolveSopChoicesAtRows(
    const SOP& sop, const SopTiling& tiling, uint32_t rows,
    uint32_t input_cols, TileChoice* choices, uint32_t* out_cols = nullptr)
{
    for (uint32_t i = 0u; i < sop.n_stages; ++i) {
        const uint32_t pinned = sop.stage[i].params.gemm.tile_m;
        if (pinned != 0u && (pinned & KERNEL_PARAM_METADATA_FLAG) == 0u) {
            rows = pinned;
            break;
        }
    }
    uint32_t logical_cols = input_cols;
    for (uint32_t stage_idx = 0u; stage_idx < sop.n_stages; ++stage_idx) {
        const StageDirective& stage = sop.stage[stage_idx];
        const KernelDescriptor* desc = HostWorkerDescriptorFor(stage.func);
        if (desc == nullptr) return GraphBuildStatus::MissingWorkerDescriptor;
        const GraphBuildStatus contract =
            ValidateGroupStageContract(stage, *desc);
        if (contract != GraphBuildStatus::Ok) return contract;
        KernelExtent extent{};
        const GraphBuildStatus extent_status = ResolveStageExtent(
            stage, rows, logical_cols, &extent);
        if (extent_status != GraphBuildStatus::Ok) return extent_status;
        logical_cols = extent.cols;
        const TileQuery query{
            StageDirectiveShape(stage), stage.dep, extent.rows, extent.cols,
            extent.inner_K, (uint32_t)N_WORKERS_PER_DEVICE};
        TileChoice choice{};
        if (!tiling.stage[stage_idx](query, &choice))
            return GraphBuildStatus::TilingStrategyRejected;
        const RuntimeStageShape shape = ResolveStageShape(
            query.shape, query.dep, query.rows, query.cols, choice,
            desc->reduction_width);
        if (!shape.valid) return GraphBuildStatus::InvalidTileChoice;
        if (!TileChoiceFitsWorker(*desc, choice, query.rows, query.cols))
            return GraphBuildStatus::WorkerTileCapacityExceeded;
        if (choices != nullptr) choices[stage_idx] = choice;
    }
    if (out_cols != nullptr) *out_cols = logical_cols;
    return GraphBuildStatus::Ok;
}

inline GraphBuildStatus ValidateSopTilingSweep(
    const SOP& sop, const SopTiling& tiling, uint32_t input_cols)
{
    for (uint32_t rows = 0u; rows <= capacity::kMaxTokens; ++rows) {
        const GraphBuildStatus status = ResolveSopChoicesAtRows(
            sop, tiling, rows, input_cols, nullptr);
        if (status != GraphBuildStatus::Ok) return status;
    }
    return GraphBuildStatus::Ok;
}

// Builds one node's group templates under an explicit tiling policy.  The
// registered path below resolves the policy by node_kind; a set_pipeline
// descriptor has no SOP identity and passes the SDK default directly.
inline GraphBuildStatus BuildNodeGroupsWithTiling(
    const Step& step, const SOP& sop, const SopTiling& tiling,
    uint32_t rows, uint32_t input_cols,
    GroupNodeStorage* out, uint32_t n_devices,
    uint32_t* out_cols = nullptr)
{
    if (out == nullptr) return GraphBuildStatus::NullOutput;
    if (sop.n_stages == 0u || sop.n_stages > MAX_PIPELINE_STAGES)
        return GraphBuildStatus::InvalidSop;
    if (sop.n_stages > capacity::kMaxStagesPerNode)
        return GraphBuildStatus::StageCapacityExceeded;
    if (rows > capacity::kMaxTokens)
        return GraphBuildStatus::CarrierCapacityExceeded;
    if (input_cols == 0u || input_cols > (uint32_t)TOKEN_COL_CAP)
        return GraphBuildStatus::InvalidStageExtent;

    const GraphBuildStatus tiling_status = ValidateSopTilingShape(sop, tiling);
    if (tiling_status != GraphBuildStatus::Ok) return tiling_status;
    const GraphBuildStatus sweep_status = ValidateSopTilingSweep(
        sop, tiling, input_cols);
    if (sweep_status != GraphBuildStatus::Ok) return sweep_status;

    for (uint32_t i = 0u; i < sop.n_stages; ++i) {
        const uint32_t pinned = sop.stage[i].params.gemm.tile_m;
        if (pinned != 0u && (pinned & KERNEL_PARAM_METADATA_FLAG) == 0u) {
            rows = pinned;
            break;
        }
    }
    if (rows > capacity::kMaxTokens)
        return GraphBuildStatus::CarrierCapacityExceeded;

    GroupNodeStorage candidate{};
    candidate.node.group_count = sop.n_stages;
    candidate.node.layer_idx = step.layer_idx;
    candidate.node.node_kind = (uint16_t)step.node_kind;
    candidate.node.flags = step.flags;

    NodeGraphStorage slab_graph{};
    slab_graph.node.list_count = sop.n_stages;
    uint32_t logical_cols = input_cols;
    TileChoice actual_choices[capacity::kMaxStagesPerNode]{};
    const GraphBuildStatus actual_status = ResolveSopChoicesAtRows(
        sop, tiling, rows, input_cols, actual_choices);
    if (actual_status != GraphBuildStatus::Ok) return actual_status;
    for (uint32_t stage_idx = 0u; stage_idx < sop.n_stages; ++stage_idx) {
        const StageDirective& stage = sop.stage[stage_idx];
        const KernelDescriptor* desc = HostWorkerDescriptorFor(stage.func);
        if (desc == nullptr) return GraphBuildStatus::MissingWorkerDescriptor;
        const GraphBuildStatus contract =
            ValidateGroupStageContract(stage, *desc);
        if (contract != GraphBuildStatus::Ok) return contract;

        KernelExtent extent{};
        const GraphBuildStatus extent_status = ResolveStageExtent(
            stage, rows, logical_cols, &extent);
        if (extent_status != GraphBuildStatus::Ok) return extent_status;
        logical_cols = extent.cols;
        if (!ResolveStageShape(
                 StageDirectiveShape(stage), stage.dep, rows, logical_cols,
                 actual_choices[stage_idx], desc->reduction_width).valid) {
            return GraphBuildStatus::ListCapacityExceeded;
        }

        ListGroupTemplate& group = candidate.groups[stage_idx];
        group.group_id = stage_idx;
        group.stage_idx = stage_idx;
        group.flags = stage_idx == 0u ? kListRoot : 0u;
        if (stage_idx + 1u == sop.n_stages) group.flags |= kListTerminal;
        group.output_cols = logical_cols;
        group.stage = stage;
        candidate.choices[stage_idx] = actual_choices[stage_idx];
        slab_graph.lists[stage_idx].stage_idx = (uint16_t)stage_idx;
    }

    const SlabColorStatus slab_status =
        AssignStaticSlabs(sop, &slab_graph, n_devices);
    if (slab_status != SlabColorStatus::Ok)
        return GraphBuildStatus::InvalidSop;
    candidate.node.n_slabs = slab_graph.node.n_slabs;
    candidate.node.n_fanout_slabs = slab_graph.node.n_fanout_slabs;
    for (uint32_t stage_idx = 0u; stage_idx < sop.n_stages; ++stage_idx) {
        candidate.groups[stage_idx].input_slot =
            slab_graph.lists[stage_idx].input_slot;
        candidate.groups[stage_idx].output_slot =
            slab_graph.lists[stage_idx].output_slot;
        candidate.groups[stage_idx].residual_slot =
            slab_graph.lists[stage_idx].residual_slot;
    }

    if (out_cols != nullptr) *out_cols = logical_cols;
    *out = candidate;
    return GraphBuildStatus::Ok;
}

inline GraphBuildStatus BuildNodeGroups(
    const Step& step, const SOP& sop, uint32_t rows, uint32_t input_cols,
    GroupNodeStorage* out, uint32_t n_devices,
    uint32_t* out_cols = nullptr)
{
    if (out == nullptr) return GraphBuildStatus::NullOutput;
    SopTiling default_tiling{};
    const SopTiling* tiling = nullptr;
    const GraphBuildStatus tiling_status = ResolveHostSopTiling(
        step, sop, &default_tiling, &tiling);
    if (tiling_status != GraphBuildStatus::Ok) return tiling_status;
    return BuildNodeGroupsWithTiling(
        step, sop, *tiling, rows, input_cols, out, n_devices, out_cols);
}

enum class DynamicInitStatus : uint8_t {
    Ok = 0,
    NullOutput,
    GroupCapacity,
    ListCapacity,
    InvalidShape,
};

inline void DynamicFrontierClear(DynamicFrontier& frontier)
{
    for (uint32_t i = 0u; i < kDynamicFrontierWords; ++i)
        frontier.ready[i].store(0u, cuda::memory_order_relaxed);
    for (uint32_t i = 0u; i < kDynamicFrontierSummaryWords; ++i)
        frontier.summary[i].store(0u, cuda::memory_order_relaxed);
}

inline DynamicInitStatus InitializeDynamicGraph(
    const GroupNodeStorage& program, uint32_t rows, uint32_t input_cols,
    DynamicGraphInstance* out)
{
    if (out == nullptr) return DynamicInitStatus::NullOutput;
    if (program.node.group_count > kDynamicMaxGroups)
        return DynamicInitStatus::GroupCapacity;
    if (rows > capacity::kMaxTokens)
        return DynamicInitStatus::InvalidShape;

    DynamicGraphInstance& candidate = *out;
    candidate.n_groups = program.node.group_count;
    candidate.n_lists = 0u;
    candidate.rows = rows;
    candidate.pc = 0u;
    candidate.epoch_id = 0;
    candidate.flags = 0u;
    DynamicFrontierClear(candidate.frontier);
    candidate.jobs_expected_total.store(0u, cuda::memory_order_relaxed);
    candidate.jobs_finished_total.store(0u, cuda::memory_order_relaxed);
    for (uint32_t i = 0u; i < kDynamicMaxLists; ++i) {
        candidate.lists[i].deps.store(0u, cuda::memory_order_relaxed);
        candidate.lists[i].next_job.store(0u, cuda::memory_order_relaxed);
        candidate.lists[i].jobs_finished.store(0u, cuda::memory_order_relaxed);
        candidate.lists[i].jobs_expected = 0u;
        candidate.lists[i].list_id = i;
        candidate.lists[i].group_id = 0u;
    }

    for (uint32_t group_idx = 0u; group_idx < candidate.n_groups; ++group_idx) {
        const ListGroupTemplate& tmpl = program.groups[group_idx];
        const KernelDescriptor* desc = HostWorkerDescriptorFor(tmpl.stage.func);
        if (desc == nullptr) return DynamicInitStatus::InvalidShape;
        const uint32_t width = tmpl.output_cols;
        const RuntimeStageShape shape = ResolveStageShape(
            StageDirectiveShape(tmpl.stage), tmpl.stage.dep, rows, width,
            program.choices[group_idx], desc->reduction_width);
        if (!shape.valid) return DynamicInitStatus::InvalidShape;
        DynamicGroupState& group = candidate.groups[group_idx];
        group.group_id = tmpl.group_id;
        group.list_base = candidate.n_lists;
        group.list_count = shape.lists_used;
        group.rows = rows;
        group.cols = width;
        group.shape = shape;
        group.stage = tmpl.stage;
        if (candidate.n_lists + group.list_count > kDynamicMaxLists)
            return DynamicInitStatus::ListCapacity;
        for (uint32_t list = 0u; list < group.list_count; ++list) {
            DynamicListState& state = candidate.lists[group.list_base + list];
            state.group_id = group.group_id;
            state.jobs_expected = JobsInStageList(shape, list);
            candidate.jobs_expected_total.fetch_add(
                state.jobs_expected, cuda::memory_order_relaxed);
            ++candidate.n_lists;
        }
    }

    // Derive adjacent-group dependency counts from row-range overlap. No CSR
    // edge list is materialized, and each count is independent of job count.
    for (uint32_t group_idx = 1u; group_idx < candidate.n_groups; ++group_idx) {
        const DynamicGroupState& previous = candidate.groups[group_idx - 1u];
        const DynamicGroupState& current = candidate.groups[group_idx];
        for (uint32_t dst = 0u; dst < current.list_count; ++dst) {
            uint32_t dst_beg = 0u, dst_end = 0u;
            if (!StageListRows(current.shape, dst, &dst_beg, &dst_end))
                return DynamicInitStatus::InvalidShape;
            uint32_t deps = 0u;
            for (uint32_t src = 0u; src < previous.list_count; ++src) {
                if (current.stage.dep == StageDependency::FullBarrier) {
                    ++deps;
                    continue;
                }
                uint32_t src_beg = 0u, src_end = 0u;
                if (!StageListRows(previous.shape, src, &src_beg, &src_end))
                    return DynamicInitStatus::InvalidShape;
                if (src_beg < dst_end && dst_beg < src_end) ++deps;
            }
            candidate.lists[current.list_base + dst].deps.store(
                deps, cuda::memory_order_relaxed);
        }
    }
    for (uint32_t list = 0u; list < candidate.groups[0].list_count; ++list)
        DynamicFrontierPublish(candidate.frontier, list);

    return DynamicInitStatus::Ok;
}

// Device-side capacity envelope for a published graph. DeviceAgent allocates
// the arenas at this size once, for the daemon's lifetime, so a republish never
// reallocates under a running persistent kernel. Checked BEFORE any device
// write: a graph that does not fit is rejected with the old one still live.
inline constexpr size_t kDeviceGraphNodeCap = (size_t)MAX_PROGRAM_STEPS;
inline constexpr size_t kDeviceGraphListCap =
    kDeviceGraphNodeCap * (size_t)tapid::capacity::kMaxListsPerNode;
inline constexpr size_t kDeviceGraphEdgeCap =
    kDeviceGraphNodeCap * (size_t)tapid::capacity::kMaxEdgesPerNode;
inline constexpr size_t kDeviceGraphGroupCap =
    kDeviceGraphNodeCap * (size_t)capacity::kMaxStagesPerNode;

inline bool GraphFitsDeviceEnvelope(const GraphProgramHost& host)
{
    return !host.nodes.empty() &&
           host.nodes.size() <= kDeviceGraphNodeCap &&
           host.lists.size() <= kDeviceGraphListCap &&
           host.succ_pool.size() <= kDeviceGraphEdgeCap &&
           host.group_nodes.size() == host.nodes.size() &&
           host.groups.size() <= kDeviceGraphGroupCap &&
           host.entry_pc < host.nodes.size();
}

// Production graph construction. The scheduler publishes only the immutable
// group templates; per-tile CSR is not part of the runtime graph authority.
inline GraphBuildStatus BuildDynamicGraphProgram(
    const ProgramUnroll& unroll, uint32_t rows, uint32_t input_cols,
    GraphProgramHost* out, uint32_t n_devices)
{
    if (out == nullptr) return GraphBuildStatus::NullOutput;
    if (unroll.n_steps == 0u || unroll.n_steps > MAX_PROGRAM_STEPS ||
        unroll.entry_pc >= unroll.n_steps) {
        return GraphBuildStatus::InvalidProgram;
    }

    GraphProgramHost candidate;
    candidate.entry_pc = unroll.entry_pc;
    candidate.nodes.reserve(unroll.n_steps);
    candidate.group_nodes.reserve(unroll.n_steps);
    uint32_t logical_cols = input_cols;
    // The width entering pc 0 belongs to the admitted block, not to the
    // program. A node that only passes it through therefore has no load-time
    // tile plan, and the whole program is refused a graph rather than given a
    // template built at the wrong width.

    for (uint32_t pc = 0u; pc < unroll.n_steps; ++pc) {
        const Step& step = unroll.staging[pc];
        const SOP* sop = HostSopFor((uint16_t)step.node_kind);
        if (sop == nullptr) return GraphBuildStatus::MissingSop;

        GroupNodeStorage group_node{};
        uint32_t group_out_cols = logical_cols;
        const GraphBuildStatus group_status = BuildNodeGroups(
            step, *sop, rows, logical_cols, &group_node, n_devices,
            &group_out_cols);
        if (group_status != GraphBuildStatus::Ok) return group_status;
        const uint32_t node_out_cols = group_out_cols;

        GraphNodeTemplate node{};
        node.layer_idx = step.layer_idx;
        node.node_kind = (uint16_t)step.node_kind;
        node.flags = step.flags;
        node.n_slabs = group_node.node.n_slabs;
        node.n_fanout_slabs = group_node.node.n_fanout_slabs;
        candidate.nodes.push_back(node);

        group_node.node.group_off = (uint32_t)candidate.groups.size();
        candidate.group_nodes.push_back(group_node.node);
        for (uint32_t i = 0u; i < group_node.node.group_count; ++i) {
            ListGroupTemplate group = group_node.groups[i];
            group.group_id = (uint32_t)candidate.groups.size();
            candidate.groups.push_back(group);
        }

        // The width leaving this node comes from the node itself. Re-resolving
        // the stages here with the caller's `rows` was a second, subtly
        // different copy of the same walk: a SOP that pins its own row count
        // built fine inside BuildNodeGraph and was then rejected out here.
        logical_cols = node_out_cols;
        if (group_out_cols != node_out_cols)
            return GraphBuildStatus::InvalidStageExtent;
    }

    *out = std::move(candidate);
    return GraphBuildStatus::Ok;
}

// Compatibility builder retained for the graph ABI tests and legacy readers.
// Production callers must use BuildDynamicGraphProgram above.
inline GraphBuildStatus BuildGraphProgram(
    const ProgramUnroll& unroll, uint32_t rows, uint32_t input_cols,
    GraphProgramHost* out, uint32_t n_devices)
{
    if (out == nullptr) return GraphBuildStatus::NullOutput;
    if (unroll.n_steps == 0u || unroll.n_steps > MAX_PROGRAM_STEPS ||
        unroll.entry_pc >= unroll.n_steps) {
        return GraphBuildStatus::InvalidProgram;
    }

    GraphProgramHost candidate;
    candidate.entry_pc = unroll.entry_pc;
    candidate.nodes.reserve(unroll.n_steps);
    candidate.group_nodes.reserve(unroll.n_steps);
    bool cols_static = false;
    uint32_t logical_cols = input_cols;
    for (uint32_t pc = 0u; pc < unroll.n_steps; ++pc) {
        const Step& step = unroll.staging[pc];
        const SOP* sop = HostSopFor((uint16_t)step.node_kind);
        if (sop == nullptr) return GraphBuildStatus::MissingSop;

        NodeGraphStorage node{};
        uint32_t node_out_cols = logical_cols;
        const GraphBuildStatus status = BuildNodeGraph(
            step, *sop, rows, logical_cols, &node, cols_static, &cols_static,
            &node_out_cols);
        if (status != GraphBuildStatus::Ok) return status;
        if (AssignStaticSlabs(*sop, &node, n_devices) != SlabColorStatus::Ok)
            return GraphBuildStatus::InvalidSop;

        GroupNodeStorage group_node{};
        uint32_t group_out_cols = logical_cols;
        const GraphBuildStatus group_status = BuildNodeGroups(
            step, *sop, rows, logical_cols, &group_node, n_devices,
            &group_out_cols);
        if (group_status != GraphBuildStatus::Ok) return group_status;
        if (group_out_cols != node_out_cols)
            return GraphBuildStatus::InvalidStageExtent;

        const uint32_t list_base = (uint32_t)candidate.lists.size();
        const uint32_t edge_base = (uint32_t)candidate.succ_pool.size();
        node.node.list_off = list_base;
        node.node.succ_off = edge_base;
        candidate.nodes.push_back(node.node);

        group_node.node.group_off = (uint32_t)candidate.groups.size();
        candidate.group_nodes.push_back(group_node.node);
        for (uint32_t i = 0u; i < group_node.node.group_count; ++i) {
            ListGroupTemplate group = group_node.groups[i];
            group.group_id = (uint32_t)candidate.groups.size();
            candidate.groups.push_back(group);
        }
        for (uint32_t i = 0u; i < node.node.list_count; ++i) {
            ListTemplate list = node.lists[i];
            list.tmpl_id = (uint16_t)(list_base + list.tmpl_id);
            list.succ_off += edge_base;
            candidate.lists.push_back(list);
        }
        for (uint32_t i = 0u; i < node.node.succ_count; ++i)
            candidate.succ_pool.push_back((uint16_t)(list_base + node.succ_pool[i]));
        logical_cols = node_out_cols;
    }

    *out = std::move(candidate);
    return GraphBuildStatus::Ok;
}

}  // namespace tapid::graph

#endif  // GRAPH_BUILDER_CUH
