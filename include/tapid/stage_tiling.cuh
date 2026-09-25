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
    uint32_t segment_index;
    uint32_t expert_id;
    uint32_t job_id;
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
    RowSegmentView row_segments;
    bool segment_rows;
    bool valid;
};

__host__ __device__ constexpr uint32_t CeilDivU32(
    uint32_t value, uint32_t divisor)
{
    return divisor == 0u
        ? 0u
        : (uint32_t)(((uint64_t)value + divisor - 1u) / divisor);
}

// Convert a row-sorted route sidecar into contiguous expert segments.
__host__ __device__ inline bool BuildRowSegments(
    const DestRoute* routes, uint32_t rows, RowSegment* out,
    uint32_t out_capacity, uint32_t* out_count)
{
    if (out_count == nullptr) return false;
    *out_count = 0u;
    if (rows == 0u) return true;
    if (routes == nullptr || out == nullptr || out_capacity == 0u ||
        rows > capacity::kMaxTokens) return false;

    uint32_t previous = routes[0].expert_id;
    if (previous > (uint32_t)MAX_EXPERTS_PER_LAYER + 1u) return false;
    uint32_t count = 1u;
    out[0] = RowSegment{0u, 1u, previous};
    for (uint32_t row = 1u; row < rows; ++row) {
        const uint32_t expert = routes[row].expert_id;
        if (expert > (uint32_t)MAX_EXPERTS_PER_LAYER + 1u ||
            expert < previous) return false;
        if (expert == previous) {
            out[count - 1u].row_end = row + 1u;
        } else {
            if (count >= out_capacity || count >= kMaxExpertSegments)
                return false;
            out[count++] = RowSegment{row, row + 1u, expert};
            previous = expert;
        }
    }
    *out_count = count;
    return true;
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
    TileChoice choice, uint32_t reduction_width = 0u,
    RowSegmentView row_segments = {})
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
    out.jobs_per_row_tile = CeilDivU32(cols, out.tile_cols);

    // A segment-rows stage buckets its row tiles into at most kListGroupCap
    // completion lists no matter how many expert segments a batch routes to, so
    // the ordinary-rectangle fallback below (whose lists_used == row_tiles) must
    // never place ITS kListGroupCap bound on it. Load-time templating has no
    // per-batch route sidecar: it validates the WORST-CASE job count a valid
    // contiguous segment partition can produce — every segment length-1 except
    // one bulk segment, capped at kMaxExpertSegments. The issue-time path
    // re-resolves this shape with the real segment view, so the shape returned
    // here is validation-only (the load-time template stores no per-tile lists).
    if (choice.segment_rows &&
        (row_segments.data == nullptr || row_segments.count == 0u)) {
        const uint64_t worst_tiles =
            rows > kMaxExpertSegments
                ? (uint64_t)(kMaxExpertSegments - 1u) +
                      CeilDivU32(rows - (kMaxExpertSegments - 1u),
                                 out.tile_rows)
                : rows;
        const uint64_t total = worst_tiles * out.jobs_per_row_tile;
        if (total == 0u || total > UINT16_MAX ||
            total > (uint64_t)MAX_JOBS_PER_STAGE) {
            return RuntimeStageShape{};
        }
        out.row_tiles = (uint32_t)worst_tiles;
        out.total_jobs = (uint32_t)total;
        out.lists_used = 1u;
        out.valid = true;
        return out;
    }

    // Load-time graph validation has no per-batch route sidecar. It validates
    // the ordinary rectangle there; runtime issue supplies the segment view.
    if (choice.segment_rows && row_segments.data != nullptr &&
        row_segments.count != 0u) {
        if (shape != StageShape::Uniform ||
            row_segments.count > kMaxExpertSegments) return RuntimeStageShape{};
        uint32_t covered_rows = 0u;
        uint32_t previous_expert = 0u;
        uint64_t row_tiles = 0u;
        uint64_t total_jobs = 0u;
        for (uint32_t i = 0u; i < row_segments.count; ++i) {
            const RowSegment& segment = row_segments.data[i];
            if (segment.row_beg != covered_rows ||
                segment.row_end <= segment.row_beg ||
                segment.row_end > rows ||
                segment.expert_id > (uint32_t)MAX_EXPERTS_PER_LAYER + 1u ||
                (i != 0u && segment.expert_id <= previous_expert)) {
                return RuntimeStageShape{};
            }
            const uint32_t segment_tiles =
                CeilDivU32(segment.row_end - segment.row_beg, out.tile_rows);
            row_tiles += segment_tiles;
            total_jobs += (uint64_t)segment_tiles * out.jobs_per_row_tile;
            if (row_tiles > UINT32_MAX ||
                total_jobs > (uint64_t)MAX_JOBS_PER_STAGE ||
                total_jobs > UINT16_MAX) return RuntimeStageShape{};
            covered_rows = segment.row_end;
            previous_expert = segment.expert_id;
        }
        if (covered_rows != rows || total_jobs == 0u)
            return RuntimeStageShape{};
        out.row_tiles = (uint32_t)row_tiles;
        out.total_jobs = (uint32_t)total_jobs;
        out.lists_used = row_segments.count < capacity::kListGroupCap
                             ? row_segments.count
                             : capacity::kListGroupCap;
        out.row_segments = row_segments;
        out.segment_rows = true;
        out.valid = out.lists_used != 0u;
        return out;
    }

    out.row_tiles = CeilDivU32(rows, out.tile_rows);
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
    if (!shape.segment_rows) {
        return shape.lists_used == 1u
            ? shape.total_jobs : shape.jobs_per_row_tile;
    }
    uint64_t jobs = 0u;
    for (uint32_t i = list_in_group; i < shape.row_segments.count;
         i += shape.lists_used) {
        const RowSegment& segment = shape.row_segments.data[i];
        const uint32_t row_tiles =
            CeilDivU32(segment.row_end - segment.row_beg, shape.tile_rows);
        jobs += (uint64_t)row_tiles * shape.jobs_per_row_tile;
    }
    return jobs > UINT32_MAX ? 0u : (uint32_t)jobs;
}

__host__ __device__ constexpr bool StageListRows(
    const RuntimeStageShape& shape, uint32_t list_in_group,
    uint32_t* row_beg, uint32_t* row_end)
{
    if (row_beg == nullptr || row_end == nullptr || !shape.valid ||
        list_in_group >= shape.lists_used) {
        return false;
    }
    if (shape.segment_rows || shape.lists_used == 1u) {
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

    if (shape.segment_rows) {
        uint32_t remaining = job_in_list;
        uint32_t global_job_base = 0u;
        for (uint32_t segment_idx = 0u;
             segment_idx < shape.row_segments.count; ++segment_idx) {
            const RowSegment& segment = shape.row_segments.data[segment_idx];
            const uint32_t segment_row_tiles =
                CeilDivU32(segment.row_end - segment.row_beg, shape.tile_rows);
            const uint32_t segment_jobs =
                segment_row_tiles * shape.jobs_per_row_tile;
            if (segment_idx % shape.lists_used == list_in_group) {
                if (remaining < segment_jobs) {
                    const uint32_t row_tile =
                        remaining / shape.jobs_per_row_tile;
                    const uint32_t col_tile =
                        remaining % shape.jobs_per_row_tile;
                    const uint32_t row_beg =
                        segment.row_beg + row_tile * shape.tile_rows;
                    const uint32_t col_beg = col_tile * shape.tile_cols;
                    out->row_beg = row_beg;
                    out->row_end =
                        row_beg + shape.tile_rows < segment.row_end
                            ? row_beg + shape.tile_rows : segment.row_end;
                    out->col_beg = col_beg;
                    out->col_end =
                        col_beg + shape.tile_cols < shape.cols
                            ? col_beg + shape.tile_cols : shape.cols;
                    out->segment_index = segment_idx;
                    out->expert_id = segment.expert_id;
                    out->job_id = global_job_base + remaining;
                    return out->col_beg < out->col_end;
                }
                remaining -= segment_jobs;
            }
            global_job_base += segment_jobs;
        }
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
    out->segment_index = UINT32_MAX;
    out->expert_id = UINT32_MAX;
    out->job_id = collapsed
        ? job_in_list
        : list_in_group * shape.jobs_per_row_tile + job_in_list;
    return true;
}

}  // namespace tapid

#endif  // TAPID_STAGE_TILING_CUH
