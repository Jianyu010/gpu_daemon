#ifndef TESTS_QWEN27B_SOPS_QWEN_TILING_CUH
#define TESTS_QWEN27B_SOPS_QWEN_TILING_CUH

#include "tapid/tiling.cuh"
#include "tapid/stage_tiling.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"

namespace qwen27b_sopdev {

inline constexpr uint32_t kGdnScanChunkRows = 32u;
inline constexpr uint32_t kGdnScanTileCols = 128u;

// GDN's recurrence stays sequential within a row chunk; the body hands the
// final [NV,DV,DK] state to the next chunk through the output slab tail. Keep
// the largest production state within that physical tail and respect both
// the list-group and stage-job envelopes.
__host__ __device__ inline bool GdnScanTiling(
    const tapid::TileQuery& q, tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u || q.shape != StageShape::Sequence)
        return false;

    constexpr uint64_t kMaxStateWords =
        (uint64_t)qwen27b::kLinValueHeads *
        qwen27b::kLinValueHeadDim * qwen27b::kLinKeyHeadDim +
        qwen27b::kLinValueHeads;
    const uint32_t tile_cols = q.cols < kGdnScanTileCols
        ? q.cols : kGdnScanTileCols;
    const uint32_t col_tiles = tapid::CeilDivU32(q.cols, tile_cols);
    const uint32_t rows_for_lists =
        tapid::CeilDivU32(q.rows, tapid::capacity::kListGroupCap);
    const uint32_t jobs_per_row_budget =
        col_tiles == 0u ? 0u : (uint32_t)MAX_JOBS_PER_STAGE / col_tiles;
    const uint32_t rows_for_jobs =
        jobs_per_row_budget == 0u
            ? q.rows
            : tapid::CeilDivU32(q.rows, jobs_per_row_budget);
    uint32_t tile_rows = q.rows < kGdnScanChunkRows
        ? q.rows : kGdnScanChunkRows;
    if (tile_rows < rows_for_lists) tile_rows = rows_for_lists;
    if (tile_rows < rows_for_jobs) tile_rows = rows_for_jobs;
    if (tile_rows == 0u) tile_rows = 1u;

    // The sidecar is addressed in bytes and must hold FP32 state even when
    // the logical output storage is BF16. The fallback is a legal full-row
    // plan for unusually wide/custom outputs that leave too little tail.
    const uint64_t tail_elements =
        q.cols < TOKEN_COL_CAP
            ? (uint64_t)(TOKEN_COL_CAP - q.cols) * N_ROWS_BUFFER : 0u;
    if (tail_elements < 2u * kMaxStateWords) tile_rows = q.rows;
    *out = tapid::TileChoice{tile_rows, tile_cols};
    return true;
}

// PR #169's D1 policy, retained explicitly for Qwen non-GEMM stages so the
// Step-A A/B changes only GEMM-family geometry.
__host__ __device__ inline bool D1Tiling(
    const tapid::TileQuery& q, tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u) return false;
    uint32_t tile_rows = q.rows == 0u
        ? 1u : tapid::CeilDivU32(q.rows, tapid::capacity::kListGroupCap);
    uint32_t tile_cols = q.cols < 256u ? q.cols : 256u;
    if (q.shape == StageShape::RowReduce) tile_cols = q.cols;
    if (q.shape == StageShape::Sequence) tile_rows = q.rows;
    *out = tapid::TileChoice{tile_rows, tile_cols};
    return true;
}

// PR2: the measured non-GEMM bodies are overhead-bound when every token is a
// separate job. Eight rows keep the pointwise working set small while making
// the body work dominate the fixed acquire/decode/retire path.
__host__ __device__ inline uint32_t PointwiseRows(uint32_t rows)
{
    if (rows == 0u) return 1u;
    const uint32_t preferred = rows < 8u ? rows : 8u;
    const uint32_t capacity_floor =
        tapid::CeilDivU32(rows, tapid::capacity::kListGroupCap);
    return preferred < capacity_floor ? capacity_floor : preferred;
}

__host__ __device__ inline bool PointwiseTiling(
    const tapid::TileQuery& q, tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u || q.shape != StageShape::Uniform)
        return false;
    *out = tapid::TileChoice{PointwiseRows(q.rows), 256u};
    return true;
}

__host__ __device__ inline bool ReductionTiling(
    const tapid::TileQuery& q, uint32_t reduction_unit,
    tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u || reduction_unit == 0u ||
        q.shape != StageShape::RowReduce ||
        (q.cols > reduction_unit && q.cols % reduction_unit != 0u))
        return false;
    // Split a per-head reduction stage on reduction-unit boundaries so it is
    // not forced into one full-width job per layer. At few tokens, PointwiseRows
    // collapses the row dimension and the full-width column tile leaves the stage
    // with a single job per layer, serialising all layers.
    const uint32_t tile_cols =
        (q.cols > reduction_unit) ? reduction_unit : q.cols;
    *out = tapid::TileChoice{PointwiseRows(q.rows), tile_cols};
    return true;
}

__host__ __device__ inline bool GdnConvTiling(
    const tapid::TileQuery& q, tapid::TileChoice* out)
{
    return PointwiseTiling(q, out);
}

__host__ __device__ inline bool GdnScanPrepTiling(
    const tapid::TileQuery& q, tapid::TileChoice* out)
{
    return PointwiseTiling(q, out);
}

__host__ __device__ inline bool GdnGateNormTiling(
    const tapid::TileQuery& q, tapid::TileChoice* out)
{
    return ReductionTiling(q, qwen27b::kLinValueHeadDim, out);
}

__host__ __device__ inline bool QkNormTiling(
    const tapid::TileQuery& q, tapid::TileChoice* out)
{
    // QkNormRopeBody has two passes. Pass 1 computes inv_rms for EVERY head over
    // the whole input row regardless of the tile's column range, so a one-head
    // (kHeadDim = 256) split re-runs the entire pass 1 once per 256-column tile
    // (14336 / 256 = 56 tiles). 8 * kHeadDim = 2048 keeps the split
    // (14336 / 2048 = 7 tiles) while cutting that redundancy 8x. GdnGateNormBody
    // has no such problem: it indexes by absolute column and recomputes the
    // per-head sum_sq from the full input row per element, so GdnGateNormTiling
    // keeps its unit at kLinValueHeadDim (128).
    return ReductionTiling(q, 8u * qwen27b::kHeadDim, out);
}

struct GemmTimesUs10 {
    uint16_t r1, r2, r4, r8, r13, r16, r128c128;
};

__host__ __device__ inline uint32_t ThinTimeUs10(
    const GemmTimesUs10& t, uint32_t rows)
{
    if (rows <= 1u) return t.r1;
    if (rows <= 2u) return t.r2;
    if (rows <= 4u) return t.r4;
    if (rows <= 8u) return t.r8;
    if (rows <= 13u) return t.r13;
    return t.r16;
}

__host__ __device__ inline bool CostDrivenGemmTiling(
    const tapid::TileQuery& q, const GemmTimesUs10& times,
    tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u || q.n_workers == 0u ||
        q.shape != StageShape::Uniform) return false;
    if (q.rows == 0u) {
        *out = tapid::TileChoice{1u, 256u};
        return true;
    }

    constexpr uint32_t kThinRows[] = {1u, 2u, 4u, 8u, 16u};
    uint64_t best_cost = UINT64_MAX;
    tapid::TileChoice best{};
    for (uint32_t i = 0u; i < 5u; ++i) {
        const uint32_t tm = kThinRows[i];
        const uint32_t row_tiles = tapid::CeilDivU32(q.rows, tm);
        if (row_tiles > tapid::capacity::kListGroupCap) continue;
        const uint64_t jobs = (uint64_t)row_tiles *
            tapid::CeilDivU32(q.cols, 256u);
        const uint64_t waves = (jobs + q.n_workers - 1u) / q.n_workers;
        const uint32_t realized_rows = q.rows < tm ? q.rows : tm;
        const uint64_t cost = waves * ThinTimeUs10(times, realized_rows);
        if (cost < best_cost) {
            best_cost = cost;
            best = tapid::TileChoice{tm, 256u};
        }
    }

    const uint32_t row_tiles = tapid::CeilDivU32(q.rows, 128u);
    if (row_tiles <= tapid::capacity::kListGroupCap) {
        const uint64_t jobs = (uint64_t)row_tiles *
            tapid::CeilDivU32(q.cols, 128u);
        const uint64_t waves = (jobs + q.n_workers - 1u) / q.n_workers;
        const uint64_t cost = waves * times.r128c128;
        if (cost < best_cost) {
            best_cost = cost;
            best = tapid::TileChoice{128u, 128u};
        }
    }
    if (best_cost == UINT64_MAX) return false;
    *out = best;
    return true;
}

// Per-job body cost of the PR #169 bodies in tenths of a microsecond:
// thin jobs at rows 1/2/4/8/13/16 x 256 cols, then the staged 128 x 128 job.
// Median of three rounds of `op_body_bench` on L20X (2026-09-18), one job per
// worker for every column tile of one row tile, BF16 weights, F32 activations.
#define QWEN_GEMM_TILING_FN(name, ...)                                           \
    __host__ __device__ inline bool name(                                       \
        const tapid::TileQuery& q, tapid::TileChoice* out) {                    \
        return CostDrivenGemmTiling(q, GemmTimesUs10{__VA_ARGS__}, out);        \
    }
QWEN_GEMM_TILING_FN(GateUpTiling,
                    2093u, 2394u, 2935u, 3858u, 7091u, 7103u, 17971u)
QWEN_GEMM_TILING_FN(DownTiling,
                    3708u, 5357u, 7515u, 11595u, 33072u, 33227u, 37725u)
QWEN_GEMM_TILING_FN(GdnInputTiling,
                    1498u, 1772u, 2597u, 4071u, 10761u, 10768u, 26007u)
QWEN_GEMM_TILING_FN(OutProjTiling,
                    1506u, 2020u, 2732u, 4038u, 12570u, 12608u, 22201u)
QWEN_GEMM_TILING_FN(QkvTiling,
                    1765u, 2093u, 2447u, 4077u, 12028u, 12053u, 26018u)
QWEN_GEMM_TILING_FN(FaOutTiling,
                    1515u, 1998u, 2957u, 4753u, 13454u, 13494u, 22065u)
#undef QWEN_GEMM_TILING_FN

}  // namespace qwen27b_sopdev

#endif
