#ifndef TAPID_STAGE_TILING_CUH
#define TAPID_STAGE_TILING_CUH

#include <cstdint>

#include "core/shared/buffer_types.cuh"
#include "core/shared/capacity.cuh"
#include "tapid/tiling.cuh"

namespace tapid {

struct StageJobRect {
    uint32_t row_beg;
    uint32_t row_end;
    uint32_t col_beg;
    uint32_t col_end;
};

// RuntimeStageShape deliberately records both row_tiles (the tiling
// strategy's row partition) and lists_used (the dependency layout). FullBarrier retains all
// row tiles and their jobs, but collapses them into one completion list.
struct RuntimeStageShape {
    uint32_t rows;
    uint32_t cols;
    uint32_t tile_rows;
    uint32_t row_tiles;
    uint32_t lists_used;
    uint32_t tile_cols;
    uint32_t jobs_per_row_tile;
    uint32_t total_jobs;
    bool valid;
};

__host__ __device__ constexpr uint32_t CeilDivU32(
    uint32_t value, uint32_t divisor)
{
    return divisor == 0u
        ? 0u
        : (uint32_t)(((uint64_t)value + divisor - 1u) / divisor);
}

// Shared RowReduce width rule: a RowReduce tile may split the row's columns
// only in units of reduction_width. Zero (legacy full-width contract) or a
// width that exceeds the whole row (reduced-size fixtures) both require a
// full-width tile. This is the single source of truth used by both
// TileChoiceFitsWorker and ResolveStageShape.
__host__ __device__ constexpr bool ReductionWidthFits(
    uint32_t reduction_width, uint32_t cols, uint32_t tile_cols)
{
    if (reduction_width == 0u) return tile_cols == cols;
    if (reduction_width > cols) return tile_cols == cols;
    return tile_cols % reduction_width == 0u;
}

__host__ __device__ constexpr RuntimeStageShape ResolveStageShape(
    StageShape shape, StageDependency dep, uint32_t rows, uint32_t cols,
    TileChoice choice, uint32_t reduction_width = 0u)
{
    RuntimeStageShape out{};
    out.rows = rows;
    out.cols = cols;

    if (rows > capacity::kMaxTokens || cols == 0u ||
        cols > (uint32_t)TOKEN_COL_CAP ||
        (uint8_t)shape > (uint8_t)StageShape::Sequence) {
        return out;
    }
    if (rows == 0u) {
        out.valid = true;
        return out;
    }

    if (choice.tile_rows == 0u || choice.tile_cols == 0u ||
        (shape == StageShape::RowReduce &&
         !ReductionWidthFits(reduction_width, cols, choice.tile_cols)) ||
        (shape == StageShape::Sequence && choice.tile_rows != rows)) {
        return out;
    }

    out.tile_rows = choice.tile_rows;
    out.tile_cols = choice.tile_cols;
    out.row_tiles = CeilDivU32(rows, out.tile_rows);
    out.jobs_per_row_tile = CeilDivU32(cols, out.tile_cols);

    const uint64_t total =
        (uint64_t)out.row_tiles * out.jobs_per_row_tile;
    if (out.row_tiles == 0u ||
        out.row_tiles > capacity::kListGroupCap ||
        total > (uint64_t)MAX_JOBS_PER_STAGE || total > UINT16_MAX) {
        return RuntimeStageShape{};
    }
    out.total_jobs = (uint32_t)total;
    out.lists_used =
        (shape == StageShape::Sequence || dep == StageDependency::FullBarrier)
            ? 1u : out.row_tiles;
    out.valid = true;
    return out;
}

__host__ __device__ constexpr uint32_t JobsInStageList(
    const RuntimeStageShape& shape, uint32_t list_in_group)
{
    if (!shape.valid || list_in_group >= shape.lists_used)
        return 0u;
    return shape.lists_used == 1u
        ? shape.total_jobs : shape.jobs_per_row_tile;
}

// The rows a completion list covers: its row tile, or every row when the
// group collapses into one list (FullBarrier or Sequence). Dependency edges
// between adjacent groups are list-to-list row overlaps, so they must use this
// range — a collapsed list's first (or last-finished) job covers one row tile.
__host__ __device__ constexpr bool StageListRows(
    const RuntimeStageShape& shape, uint32_t list_in_group,
    uint32_t* row_beg, uint32_t* row_end)
{
    if (row_beg == nullptr || row_end == nullptr || !shape.valid ||
        list_in_group >= shape.lists_used) {
        return false;
    }
    if (shape.lists_used == 1u) {
        *row_beg = 0u;
        *row_end = shape.rows;
        return true;
    }
    const uint64_t beg64 = (uint64_t)list_in_group * shape.tile_rows;
    if (beg64 >= shape.rows) return false;
    *row_beg = (uint32_t)beg64;
    *row_end = (uint32_t)(beg64 + shape.tile_rows < shape.rows
        ? beg64 + shape.tile_rows : shape.rows);
    return true;
}

__host__ __device__ constexpr bool DecodeStageJob(
    const RuntimeStageShape& shape, uint32_t list_in_group,
    uint32_t job_in_list, StageJobRect* out)
{
    if (out == nullptr || !shape.valid ||
        list_in_group >= shape.lists_used ||
        job_in_list >= JobsInStageList(shape, list_in_group) ||
        shape.jobs_per_row_tile == 0u) {
        return false;
    }

    const bool collapsed = shape.lists_used == 1u;
    const uint32_t row_tile = collapsed
        ? job_in_list / shape.jobs_per_row_tile : list_in_group;
    const uint32_t col_tile = collapsed
        ? job_in_list % shape.jobs_per_row_tile : job_in_list;
    if (row_tile >= shape.row_tiles) return false;

    const uint64_t row_beg64 = (uint64_t)row_tile * shape.tile_rows;
    const uint64_t col_beg64 = (uint64_t)col_tile * shape.tile_cols;
    if (row_beg64 >= shape.rows || col_beg64 >= shape.cols) return false;

    out->row_beg = (uint32_t)row_beg64;
    out->row_end = (uint32_t)(row_beg64 + shape.tile_rows < shape.rows
        ? row_beg64 + shape.tile_rows : shape.rows);
    out->col_beg = (uint32_t)col_beg64;
    out->col_end = (uint32_t)(col_beg64 + shape.tile_cols < shape.cols
        ? col_beg64 + shape.tile_cols : shape.cols);
    return true;
}

}  // namespace tapid

#endif  // TAPID_STAGE_TILING_CUH
