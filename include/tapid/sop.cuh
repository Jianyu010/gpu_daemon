#ifndef TAPID_SOP_CUH
#define TAPID_SOP_CUH

// ====================================================================
// tapid/sop.cuh — public Job Handling SDK surface (Step 6 §2.2, pulled
// forward by Step 3).
//
// A developer TU includes ONLY tapid/*.cuh, defines a static SOP
// descriptor, and registers it with REGISTER_SOP. It must NOT include
// private scheduler / scoreboard / queue / pool headers; private table
// population is an implementation detail behind the macro.
//
// Bring-up note: the SOP descriptor types currently live in the shared
// ABI header (buffer_types.cuh — the IMPLEMENT_step3 §1 "private-
// compatible location"); Step 6 may carve them into a tapid-owned types
// header without changing this authoring surface.
// ====================================================================

#include "config.cuh"
#include "buffer_types.cuh"   // shared ABI: SOP, StageDirective, BlockClass, strategy enums
#include "tapid/registry.cuh"

namespace tapid {

struct StageTilePlan {
    uint32_t job_count;
    uint16_t completion_rows;
    uint16_t completion_cols;
    uint16_t tile_rows;
    uint16_t tile_cols;
    uint16_t n_k_slices;   // 0 or 1 = no K-split, S>1 = split K into S slices
};

struct DecodedTile {
    uint32_t row_beg;
    uint32_t row_end;
    uint32_t col_beg;
    uint32_t col_end;
    uint16_t completion_row;
    uint16_t completion_col;
    uint32_t dependency_tile;
    uint16_t dependency_row;
    uint16_t dependency_col;
    uint16_t k_slice;      // 0..S-1, only valid when plan.n_k_slices > 1
};

struct TileStrategyInput {
    const BatchContext* batch;
    const StageDirective* stage;
    uint32_t rows;
    uint32_t cols;
    const StageTilePlan* previous_plan;
    const StageDirective* previous_stage;
};

using PlanTilesFn = bool (*)(const TileStrategyInput&, StageTilePlan&);
using DecodeTileFn = bool (*)(const TileStrategyInput&, const StageTilePlan&,
                              uint32_t, DecodedTile&);

struct TileStrategy {
    PlanTilesFn plan;
    DecodeTileFn decode;
};

// Preflight state for the scoreboard's rectangular completion contract. The
// A normal plan has one producer Job per advertised (row_group, col_group)
// cell. A split-K plan has n_k_slices producers per cell; k_slice is part of
// the uniqueness key while the rectangular completion axes remain unchanged.
struct RectTopologyValidator {
    uint32_t seen[(MAX_JOBS_PER_STAGE + 31u) / 32u];
    uint32_t row_beg[MAX_COMPLETION_ROW_GROUPS];
    uint32_t row_end[MAX_COMPLETION_ROW_GROUPS];
    uint32_t col_beg[MAX_COMPLETION_COL_GROUPS];
    uint32_t col_end[MAX_COMPLETION_COL_GROUPS];
};

__host__ __device__ inline bool BeginRectTopologyValidation(
    RectTopologyValidator& v, const StageTilePlan& plan)
{
    const uint64_t cells =
        (uint64_t)plan.completion_rows * plan.completion_cols;
    const uint32_t slices = plan.n_k_slices == 0u ? 1u : plan.n_k_slices;
    if (plan.job_count == 0u || cells * slices != plan.job_count ||
        plan.job_count > MAX_JOBS_PER_STAGE ||
        plan.completion_rows == 0u ||
        plan.completion_rows > MAX_COMPLETION_ROW_GROUPS ||
        plan.completion_cols == 0u ||
        plan.completion_cols > MAX_COMPLETION_COL_GROUPS) {
        return false;
    }
    const uint32_t words = (plan.job_count + 31u) / 32u;
    for (uint32_t i = 0u; i < words; i++) v.seen[i] = 0u;
    for (uint32_t i = 0u; i < plan.completion_rows; i++) {
        v.row_beg[i] = 0xFFFFFFFFu;
        v.row_end[i] = 0u;
    }
    for (uint32_t i = 0u; i < plan.completion_cols; i++) {
        v.col_beg[i] = 0xFFFFFFFFu;
        v.col_end[i] = 0u;
    }
    return true;
}

__host__ __device__ inline bool AddRectTopologyTile(
    RectTopologyValidator& v, const StageTilePlan& plan,
    const DecodedTile& tile)
{
    if (tile.completion_row >= plan.completion_rows ||
        tile.completion_col >= plan.completion_cols ||
        tile.k_slice >= (plan.n_k_slices == 0u ? 1u : plan.n_k_slices)) {
        return false;
    }
    const uint32_t cells =
        (uint32_t)plan.completion_rows * plan.completion_cols;
    const uint32_t cell = tile.k_slice * cells +
        (uint32_t)tile.completion_row * plan.completion_cols +
        tile.completion_col;
    const uint32_t mask = 1u << (cell & 31u);
    if ((v.seen[cell >> 5u] & mask) != 0u) return false;
    v.seen[cell >> 5u] |= mask;

    const uint32_t r = tile.completion_row;
    if (v.row_beg[r] == 0xFFFFFFFFu) {
        v.row_beg[r] = tile.row_beg;
        v.row_end[r] = tile.row_end;
    } else if (v.row_beg[r] != tile.row_beg || v.row_end[r] != tile.row_end) {
        return false;
    }
    const uint32_t c = tile.completion_col;
    if (v.col_beg[c] == 0xFFFFFFFFu) {
        v.col_beg[c] = tile.col_beg;
        v.col_end[c] = tile.col_end;
    } else if (v.col_beg[c] != tile.col_beg || v.col_end[c] != tile.col_end) {
        return false;
    }
    return true;
}

__host__ __device__ inline bool FinishRectTopologyValidation(
    const RectTopologyValidator& v, const StageTilePlan& plan,
    uint32_t rows, uint32_t cols)
{
    uint32_t next = 0u;
    for (uint32_t r = 0u; r < plan.completion_rows; r++) {
        if (v.row_beg[r] != next || v.row_end[r] <= v.row_beg[r]) return false;
        next = v.row_end[r];
    }
    if (next != rows) return false;
    next = 0u;
    for (uint32_t c = 0u; c < plan.completion_cols; c++) {
        if (v.col_beg[c] != next || v.col_end[c] <= v.col_beg[c]) return false;
        next = v.col_end[c];
    }
    return next == cols;
}

__host__ __device__ inline StageTilePlan PlanRect2D(
    uint32_t rows, uint32_t cols, uint32_t tile_rows, uint32_t tile_cols)
{
    if (rows == 0u || cols == 0u || tile_rows == 0u || tile_cols == 0u)
        return StageTilePlan{};
    const uint32_t row_groups = (rows + tile_rows - 1u) / tile_rows;
    const uint32_t col_groups = (cols + tile_cols - 1u) / tile_cols;
    const uint64_t jobs = (uint64_t)row_groups * col_groups;
    if (row_groups > 0xFFFFu || col_groups > 0xFFFFu ||
        tile_rows > 0xFFFFu || tile_cols > 0xFFFFu ||
        jobs > 0xFFFFFFFFull)
        return StageTilePlan{};
    return StageTilePlan{(uint32_t)jobs,
                         (uint16_t)row_groups, (uint16_t)col_groups,
                         (uint16_t)tile_rows, (uint16_t)tile_cols, 1u};
}

// Issue #143 Phase 1: split-K plan. Same 2D tiling as PlanRect2D, but K is
// split into n_slices segments. job_count = row_groups * col_groups * n_slices.
__host__ __device__ inline StageTilePlan PlanSplitK2D(
    uint32_t rows, uint32_t cols, uint32_t tile_rows, uint32_t tile_cols,
    uint16_t n_slices)
{
    if (rows == 0u || cols == 0u || tile_rows == 0u || tile_cols == 0u ||
        n_slices == 0u)
        return StageTilePlan{};
    const uint32_t row_groups = (rows + tile_rows - 1u) / tile_rows;
    const uint32_t col_groups = (cols + tile_cols - 1u) / tile_cols;
    const uint64_t base_jobs = (uint64_t)row_groups * col_groups;
    const uint64_t jobs = base_jobs * n_slices;
    if (row_groups > 0xFFFFu || col_groups > 0xFFFFu ||
        tile_rows > 0xFFFFu || tile_cols > 0xFFFFu ||
        jobs > 0xFFFFFFFFull)
        return StageTilePlan{};
    return StageTilePlan{(uint32_t)jobs,
                         (uint16_t)row_groups, (uint16_t)col_groups,
                         (uint16_t)tile_rows, (uint16_t)tile_cols,
                         n_slices};
}

__host__ __device__ inline bool DecodeRect2D(
    uint32_t rows, uint32_t cols, uint32_t tile_rows, uint32_t tile_cols,
    const StageTilePlan& plan, uint32_t tile_idx, DecodedTile* out)
{
    if (out == nullptr || tile_idx >= plan.job_count ||
        plan.completion_cols == 0u || tile_rows == 0u || tile_cols == 0u)
        return false;
    const uint32_t row_group = tile_idx / plan.completion_cols;
    const uint32_t col_group = tile_idx % plan.completion_cols;
    out->row_beg = row_group * tile_rows;
    const uint32_t row_limit = out->row_beg + tile_rows;
    out->row_end = row_limit < rows ? row_limit : rows;
    out->col_beg = col_group * tile_cols;
    const uint32_t col_limit = out->col_beg + tile_cols;
    out->col_end = col_limit < cols ? col_limit : cols;
    out->completion_row = (uint16_t)row_group;
    out->completion_col = (uint16_t)col_group;
    out->dependency_tile = tile_idx;
    out->dependency_row = (uint16_t)row_group;
    out->dependency_col = (uint16_t)col_group;
    out->k_slice = 0u;
    return out->row_beg < out->row_end && out->col_beg < out->col_end;
}

// Issue #143 Phase 1: split-K decode. Tile index encodes both the 2D position
// and the K-slice: tile_idx = k_slice * base_jobs + base_tile_idx. All S
// slices for the same output tile share the same dependency_tile (the base
// tile from the previous stage), so the dependency resolver sees one entry
// per output tile, not S.
__host__ __device__ inline bool DecodeSplitK2D(
    uint32_t rows, uint32_t cols, uint32_t tile_rows, uint32_t tile_cols,
    const StageTilePlan& plan, uint32_t tile_idx, DecodedTile* out)
{
    if (out == nullptr || tile_idx >= plan.job_count ||
        plan.completion_cols == 0u || plan.n_k_slices == 0u ||
        tile_rows == 0u || tile_cols == 0u)
        return false;
    const uint32_t base_jobs =
        (uint32_t)plan.completion_rows * plan.completion_cols;
    const uint32_t base_tile = tile_idx % base_jobs;
    const uint32_t k_slice  = tile_idx / base_jobs;
    const uint32_t row_group = base_tile / plan.completion_cols;
    const uint32_t col_group = base_tile % plan.completion_cols;
    out->row_beg = row_group * tile_rows;
    const uint32_t row_limit = out->row_beg + tile_rows;
    out->row_end = row_limit < rows ? row_limit : rows;
    out->col_beg = col_group * tile_cols;
    const uint32_t col_limit = out->col_beg + tile_cols;
    out->col_end = col_limit < cols ? col_limit : cols;
    out->completion_row = (uint16_t)row_group;
    out->completion_col = (uint16_t)col_group;
    // All S slices for this output tile depend on the SAME previous-stage tile.
    out->dependency_tile = base_tile;
    out->dependency_row = (uint16_t)row_group;
    out->dependency_col = (uint16_t)col_group;
    out->k_slice = (uint16_t)k_slice;
    return out->row_beg < out->row_end && out->col_beg < out->col_end;
}

__host__ __device__ inline bool ResolveRectDependencies(
    const StageTilePlan* previous, const StageDirective* previous_stage,
    DecodedTile* tile)
{
    if (previous == nullptr || previous_stage == nullptr || tile == nullptr)
        return true;
    if (previous->tile_rows == 0u || previous->tile_cols == 0u ||
        previous->completion_cols == 0u)
        return false;

    if (previous_stage->dep == StageDependency::FullBarrier) {
        tile->dependency_row = 0u;
        tile->dependency_col = 0u;
        tile->dependency_tile = 0u;
        return true;
    }

    const uint32_t dep_row = tile->row_beg / previous->tile_rows;
    if (dep_row >= previous->completion_rows) return false;
    const bool row_contained =
        tile->row_end <= (dep_row + 1u) * previous->tile_rows;
    tile->dependency_row = (uint16_t)dep_row;

    if (previous_stage->dep == StageDependency::RowStripe) {
        tile->dependency_col = 0u;
        tile->dependency_tile = dep_row * previous->completion_cols;
        return row_contained;
    }

    const uint32_t dep_col = tile->col_beg / previous->tile_cols;
    if (dep_col >= previous->completion_cols) return false;
    const bool col_contained =
        tile->col_end <= (dep_col + 1u) * previous->tile_cols;
    tile->dependency_col = (uint16_t)dep_col;
    tile->dependency_tile = dep_row * previous->completion_cols + dep_col;

    switch (previous_stage->dep) {
        case StageDependency::TileLocal:
            return row_contained && col_contained;
        case StageDependency::CrossStripe:
            return row_contained && col_contained;
        default:
            return false;
    }
}

__host__ __device__ inline bool DependencyKeysInPlan(
    StageDependency dep, const StageTilePlan& previous,
    const DecodedTile& tile)
{
    switch (dep) {
        case StageDependency::FullBarrier:
            return true;
        case StageDependency::RowStripe:
            return tile.dependency_row < previous.completion_rows;
        case StageDependency::TileLocal:
        case StageDependency::CrossStripe:
            return tile.dependency_tile < previous.job_count &&
                   tile.dependency_row < previous.completion_rows &&
                   tile.dependency_col < previous.completion_cols;
        default:
            return false;
    }
}

}  // namespace tapid

// REGISTER_TILE_STRATEGY(tag, directive_id, plan_fn, decode_fn)
//
// Strategies are compiled device code selected per StageDirective. The SOP
// chooses the directive; JobIssuer only invokes the registered plan/decode pair.
#define REGISTER_TILE_STRATEGY(tag, directive_id, plan_fn, decode_fn)                    \
    __device__ ::tapid::TileStrategy _tapid_tile_strategy_dev_##tag{                    \
        (plan_fn), (decode_fn)};                                                         \
    static bool _tapid_tile_strategy_fetch_##tag(void* out, size_t bytes) {              \
        return cudaMemcpyFromSymbol(out, _tapid_tile_strategy_dev_##tag, bytes) ==       \
               cudaSuccess;                                                              \
    }                                                                                    \
    static const ::tapid::TileStrategy _tapid_tile_strategy_desc_##tag{nullptr, nullptr};\
    static ::tapid::Registrar _tapid_tile_strategy_reg_##tag{                            \
        ::tapid::Plane::TileStrategy, (uint16_t)(directive_id),                          \
        &_tapid_tile_strategy_desc_##tag, sizeof(::tapid::TileStrategy),                 \
        &_tapid_tile_strategy_fetch_##tag, #tag}

// REGISTER_SOP(tag, node_kind, desc)
//   tag       — unique C identifier for this registration (macro name-mangling only)
//   node_kind — the BlockClass this SOP issues for (SopFor key)
//   desc      — a static/namespace-scope SOP descriptor (pure data, D3.1)
//
// The descriptor is host-mirrored at static-init (load-time budget/validation
// reads it) and uploaded into the device SopFor table by tapid::InitRegistries().
// Registering an SOP never edits JobIssuer: the generic driver reads the
// descriptor, then invokes the independently registered strategy selected by
// each StageDirective.
#define REGISTER_SOP(tag, node_kind, desc)                                        \
    static ::tapid::Registrar _tapid_sop_reg_##tag{                              \
        ::tapid::Plane::Sop, (uint16_t)(node_kind), &(desc), sizeof(SOP),         \
        nullptr, #tag}

#endif  // TAPID_SOP_CUH
