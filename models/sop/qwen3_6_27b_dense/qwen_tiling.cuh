#ifndef TESTS_QWEN27B_SOPS_QWEN_TILING_CUH
#define TESTS_QWEN27B_SOPS_QWEN_TILING_CUH

#include "tapid/tiling.cuh"
#include "tapid/stage_tiling.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/workerop/common/thin_gemm.cuh"

namespace qwen27b_sopdev {

// GDN scan: keep full rows (the recurrence is sequential in row order) and
// narrow the column tile to one value head. DV is 128 (kLinValueHeadDim), so
// a 256-wide tile packed two value heads into a single job and halved the
// heavy-tile parallelism; 128 columns gives exactly one value head per job.
__host__ __device__ inline bool GdnScanTiling(
    const tapid::TileQuery& q, tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u || q.shape != StageShape::Sequence)
        return false;
    const uint32_t tile_cols =
        q.cols < qwen27b::kLinValueHeadDim ? q.cols : qwen27b::kLinValueHeadDim;
    *out = tapid::TileChoice{q.rows, tile_cols};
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

// Embed (review 1.3): elementwise gather+copy over [rows x kHidden] — same
// shape logic as the other pointwise stages (few rows per job, 256-wide
// column tiles).
__host__ __device__ inline bool EmbedTiling(
    const tapid::TileQuery& q, tapid::TileChoice* out)
{
    return PointwiseTiling(q, out);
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

// LmHead: output column pair 2s/2s+1 carries weight sub-block s's fused
// (max, argmax), so a job's column span is 2x its sub-block count. Rows that
// fit the thin per-column kernel (<= 32 at 128 columns) take one row tile and
// one sub-block per job (kLmHeadSubBlocks jobs); larger rows take the staged
// 128-row tile with the per-job sub-block span widened just enough to keep
// the stage's job count inside kMaxJobsPerStage.
__host__ __device__ inline bool LmHeadTiling(
    const tapid::TileQuery& q, tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u || q.shape != StageShape::Uniform)
        return false;
    if (q.rows != 0u && q.rows <= 32u) {
        *out = tapid::TileChoice{q.rows, 2u};
        return true;
    }
    const uint32_t tile_rows = q.rows == 0u ? 1u
        : (q.rows < 128u ? q.rows : 128u);
    const uint32_t row_tiles = tapid::CeilDivU32(q.rows, tile_rows);
    uint32_t col_jobs = tapid::capacity::kMaxJobsPerStage /
                        (row_tiles == 0u ? 1u : row_tiles);
    if (col_jobs > qwen27b::kLmHeadSubBlocks)
        col_jobs = qwen27b::kLmHeadSubBlocks;
    if (col_jobs == 0u) col_jobs = 1u;
    const uint32_t span = tapid::CeilDivU32(qwen27b::kLmHeadSubBlocks, col_jobs);
    *out = tapid::TileChoice{tile_rows, 2u * span};
    return true;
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
    uint32_t unit = 8u * qwen27b::kHeadDim;
    while (unit > qwen27b::kHeadDim && q.cols % unit != 0u)
        unit /= 2u;
    return ReductionTiling(q, unit, out);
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

// Small-batch H2: at rows <= kThinStagedMaxRows a staged thin job of <= 64
// columns streams ~2.3x faster than a thin 256-column job, so a narrow stage is
// split into ~n_workers column tiles (multiple of 8) and every worker streams. The
// shape check uses two weights (the largest slot any Qwen GEMM body stages).
__host__ __device__ inline bool StagedThinGemmTiling(
    const tapid::TileQuery& q, tapid::TileChoice* out)
{
    if (q.rows == 0u || q.rows > tapid::kThinStagedMaxRows ||
        q.n_workers == 0u || q.cols % 8u != 0u) return false;
    uint32_t c = tapid::CeilDivU32(q.cols, q.n_workers);
    c = (c + 7u) & ~7u;
    // Only narrow stages (down / out_proj: N = 5120 -> 48 columns) gain; wider
    // ones (gate_up, qkv, gdn_input) keep the cost-table thin tiling.
    if (c > tapid::kThinStagedMaxCols) return false;
    if (!tapid::ThinStagedShapeOk(2u, q.rows, c, q.inner_k)) return false;
    *out = tapid::TileChoice{q.rows, c};
    return true;
}

__host__ __device__ inline bool CostDrivenGemmTiling(
    const tapid::TileQuery& q, const GemmTimesUs10& times,
    tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u || q.n_workers == 0u ||
        q.shape != StageShape::Uniform) return false;
    if (StagedThinGemmTiling(q, out)) return true;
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
// NOTE (2026-09-22): the six tables above are the 2026-09-18 numbers, NOT the
// post-#178 re-measurement. The re-measurement itself is sound and is kept in
// docs/results/2026-09-21-issue172-gemm-cost-table-remeasure.md, but feeding it
// into this header made things WORSE, measured A/B at the shipping 120-worker
// setting (bit-identical rel_rms, n=4 per cell, order rotated):
//     4 tok +0.01%   32 tok +1.94%   64 tok +20.66%   1024 tok +0.30%
// At 64 tokens three ops flipped decision and all three lost:
//     gdn_input_proj  jobs 24960 ->  6192   body +34.8%
//     out_proj_accum  jobs  7680 -> 15360   body +31.3%
//     qkv_proj        jobs  7168 ->  1792   body +35.5%
// Note the flips go in BOTH directions (two toward staged, one toward thinner),
// so this is not "the new staged price is too cheap" - it is the cost model
// failing to rank either way. Two structural reasons, both in
// CostDrivenGemmTiling rather than in these numbers:
//   1. r128c128 is a single M-independent price for the staged 128x128 tile.
//      At M < 128 the tile pads its rows, so its real cost per unit of useful
//      work is much higher than the full-tile measurement says.
//   2. cost = waves * ThinTimeUs10(...) with waves = ceil(jobs / n_workers),
//      so every crossover moves with kWorkersPerDevice. The same table that
//      won at 80 workers loses at 120: 64 tok was -5.07% at 80 and is +20.66%
//      at 120. A table measured for one worker count does not transfer.
// Until the model is M-aware, updating these numbers in isolation is not safe.
// Tracked in issue #184.
#undef QWEN_GEMM_TILING_FN

}  // namespace qwen27b_sopdev

#endif
