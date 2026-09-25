#include <cstdio>
#include <vector>

#include "core/shared/buffer_types.cuh"
#include "models/workerop/common/expert_ffn.cuh"
#include "models/workerop/qwen3_6_27b_dense/fa_prefill_e2e.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/sop/qwen3_6_27b_dense/qwen_tiling.cuh"
#include "tapid/sop.cuh"
#include "tapid/stage_tiling.cuh"
#include "tapid/worker_op.cuh"

namespace {

int failures = 0;

void Check(const char* name, bool ok)
{
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", name);
    failures += ok ? 0 : 1;
}

}  // namespace

int main()
{
    float sentinel = 1.0f;

    struct GeometryCase {
        uint32_t rows;
        uint32_t tile_rows;
        uint32_t row_tiles;
    };
    constexpr GeometryCase geometry_cases[] = {
        {0u, 0u, 0u},       {1u, 128u, 1u},      {4u, 128u, 1u},
        {128u, 128u, 1u},   {129u, 128u, 2u},    {1024u, 128u, 8u},
        {4096u, 128u, 32u}, {10240u, 128u, 80u},
    };
    for (const GeometryCase& expected : geometry_cases) {
        const tapid::TileChoice choice{128u, 128u};
        const tapid::RuntimeStageShape actual = tapid::ResolveStageShape(
            StageShape::Uniform, StageDependency::RowStripe,
            expected.rows, 17408u, choice);
        Check("core derives geometry from the supplied TileChoice",
              actual.valid && actual.tile_rows == expected.tile_rows &&
                  actual.row_tiles == expected.row_tiles &&
                  actual.lists_used == expected.row_tiles);
    }

    tapid::TileChoice default_uniform{};
    tapid::TileChoice default_reduce{};
    tapid::TileChoice default_sequence{};
    Check("SDK default strategy preserves 128x128 Uniform geometry",
          tapid::DefaultStageTiling(
              tapid::TileQuery{StageShape::Uniform, StageDependency::RowStripe,
                               81u, 17408u, 5120u, tapid::capacity::kWorkersPerDevice},
              &default_uniform) &&
              default_uniform.tile_rows == 128u &&
              default_uniform.tile_cols == 128u);
    tapid::TileChoice wide_default{};
    const tapid::TileQuery wide_query{StageShape::Uniform, StageDependency::RowStripe,
        tapid::capacity::kMaxTokens, (uint32_t)TOKEN_COL_CAP,
        (uint32_t)TOKEN_COL_CAP, tapid::capacity::kWorkersPerDevice};
    const bool wide_choice_ok = tapid::DefaultStageTiling(wide_query, &wide_default);
    const tapid::RuntimeStageShape wide_shape = tapid::ResolveStageShape(
        wide_query.shape, wide_query.dep, wide_query.rows, wide_query.cols, wide_default);
    // kMaxJobsPerStage is 16384 (raised for issue #188's wide 122B stages), so
    // the widest in-capacity Uniform stage (kMaxTokens x TOKEN_COL_CAP at
    // 128 columns = 80 * 162 = 12960 jobs) fits without widening. The 256-wide
    // fallback stays pinned by the synthetic over-envelope query below; if a
    // future cap raise makes that query fit at 128 columns, this test fails and
    // forces the envelope contract to be re-examined.
    const uint64_t envelope_jobs =
        (((uint64_t)tapid::capacity::kMaxTokens + 127u) / 128u) *
        (((uint64_t)TOKEN_COL_CAP + 127u) / 128u);
    Check("SDK default keeps 128 columns while the envelope fits the job count",
          wide_choice_ok && default_uniform.tile_cols == 128u &&
              wide_default.tile_rows == 128u && wide_default.tile_cols == 128u &&
              wide_shape.valid &&
              wide_shape.total_jobs == envelope_jobs &&
              envelope_jobs <= tapid::capacity::kMaxJobsPerStage);
    tapid::TileChoice over_envelope_default{};
    const tapid::TileQuery over_envelope_query{
        StageShape::Uniform, StageDependency::RowStripe,
        tapid::capacity::kMaxTokens, 2u * (uint32_t)TOKEN_COL_CAP,
        2u * (uint32_t)TOKEN_COL_CAP, tapid::capacity::kWorkersPerDevice};
    Check("SDK default widens columns once the job count exceeds the envelope",
          tapid::DefaultStageTiling(over_envelope_query, &over_envelope_default) &&
              over_envelope_default.tile_rows == 128u &&
              over_envelope_default.tile_cols == 256u);
    Check("SDK default strategy makes RowReduce full width",
          tapid::DefaultStageTiling(
              tapid::TileQuery{StageShape::RowReduce, StageDependency::RowStripe,
                               81u, 17408u, 17408u, tapid::capacity::kWorkersPerDevice},
              &default_reduce) &&
              default_reduce.tile_rows == 128u &&
              default_reduce.tile_cols == 17408u);
    Check("SDK default strategy makes Sequence span all rows",
          tapid::DefaultStageTiling(
              tapid::TileQuery{StageShape::Sequence, StageDependency::RowStripe,
                               81u, 6144u, 6144u, tapid::capacity::kWorkersPerDevice},
              &default_sequence) &&
              default_sequence.tile_rows == 81u &&
              default_sequence.tile_cols == 128u);

    const tapid::RuntimeStageShape uniform = tapid::ResolveStageShape(
        StageShape::Uniform, StageDependency::RowStripe, 81u, 17408u,
        tapid::TileChoice{16u, 256u});
    Check("Uniform uses the strategy's rectangular job",
          uniform.valid && uniform.tile_rows == 16u &&
              uniform.row_tiles == 6u && uniform.tile_cols == 256u &&
              uniform.jobs_per_row_tile == 68u &&
              uniform.total_jobs == 6u * 68u);

    const tapid::RuntimeStageShape reduced = tapid::ResolveStageShape(
        StageShape::RowReduce, StageDependency::RowStripe, 81u, 17408u,
        tapid::TileChoice{16u, 17408u});
    Check("RowReduce owns one full-width job per chosen row tile",
          reduced.valid && reduced.tile_cols == 17408u &&
              reduced.jobs_per_row_tile == 1u &&
              reduced.total_jobs == 6u && reduced.lists_used == 6u);

    tapid::KernelDescriptor head_reduction{};
    head_reduction.shape = StageShape::RowReduce;
    head_reduction.reduction_width = 128u;
    const tapid::RuntimeStageShape split_reduce = tapid::ResolveStageShape(
        StageShape::RowReduce, StageDependency::RowStripe, 8u, 6144u,
        tapid::TileChoice{4u, 256u}, 128u);
    Check("descriptor reduction width admits aligned partial RowReduce tiles",
          split_reduce.valid && split_reduce.jobs_per_row_tile == 24u &&
              tapid::TileChoiceFitsWorker(
                  head_reduction, tapid::TileChoice{4u, 256u}, 8u, 6144u));
    Check("descriptor reduction width rejects a partial reduction unit",
          !tapid::TileChoiceFitsWorker(
              head_reduction, tapid::TileChoice{4u, 192u}, 8u, 6144u));
    tapid::KernelDescriptor full_reduction{};
    full_reduction.shape = StageShape::RowReduce;
    Check("legacy RowReduce descriptors remain full width",
          !tapid::TileChoiceFitsWorker(
              full_reduction, tapid::TileChoice{4u, 256u}, 8u, 6144u));

    for (uint32_t rows : {4u, 32u, 64u}) {
        tapid::TileChoice conv{};
        tapid::TileChoice prep{};
        tapid::TileChoice gate{};
        tapid::TileChoice qk{};
        const bool choices_ok =
            qwen27b_sopdev::GdnConvTiling(
                tapid::TileQuery{StageShape::Uniform,
                                 StageDependency::FullBarrier,
                                 rows, 16480u, 16480u, 80u}, &conv) &&
            qwen27b_sopdev::GdnScanPrepTiling(
                tapid::TileQuery{StageShape::Uniform,
                                 StageDependency::FullBarrier,
                                 rows, 16484u, 16480u, 80u}, &prep) &&
            qwen27b_sopdev::GdnGateNormTiling(
                tapid::TileQuery{StageShape::RowReduce,
                                 StageDependency::RowStripe,
                                 rows, 6144u, 12288u, 80u}, &gate) &&
            qwen27b_sopdev::QkNormTiling(
                tapid::TileQuery{StageShape::RowReduce,
                                 StageDependency::FullBarrier,
                                 rows, 14336u, 14336u, 80u}, &qk);
        Check("Qwen non-GEMM policies return legal choices",
              choices_ok && conv.tile_cols == 256u && prep.tile_cols == 256u &&
                  conv.tile_rows <= 8u && prep.tile_rows <= 8u &&
                  gate.tile_cols == qwen27b::kLinValueHeadDim &&
                  qk.tile_cols == 8u * qwen27b::kHeadDim &&
                  gate.tile_rows <= 8u && qk.tile_rows <= 8u);
    }

    const tapid::RuntimeStageShape sequence = tapid::ResolveStageShape(
        StageShape::Sequence, StageDependency::RowStripe, 81u, 17408u,
        tapid::TileChoice{81u, 128u});
    Check("Sequence owns one row-spanning list",
          sequence.valid && sequence.tile_rows == 81u &&
              sequence.row_tiles == 1u && sequence.lists_used == 1u &&
              sequence.jobs_per_row_tile == 136u &&
              sequence.total_jobs == 136u);

    const tapid::RuntimeStageShape barrier = tapid::ResolveStageShape(
        StageShape::Uniform, StageDependency::FullBarrier, 81u, 513u,
        tapid::TileChoice{16u, 256u});
    tapid::StageJobRect barrier_last{};
    Check("FullBarrier collapses chosen row tiles into one list",
          barrier.valid && barrier.row_tiles == 6u &&
              barrier.lists_used == 1u &&
              tapid::JobsInStageList(barrier, 0u) == 18u &&
              tapid::DecodeStageJob(barrier, 0u, 17u, &barrier_last) &&
              barrier_last.row_beg == 80u && barrier_last.row_end == 81u &&
              barrier_last.col_beg == 512u && barrier_last.col_end == 513u);

    tapid::StageJobRect ragged{};
    Check("row-local decode returns exact ragged rectangle",
          tapid::DecodeStageJob(uniform, 5u, 67u, &ragged) &&
              ragged.row_beg == 80u && ragged.row_end == 81u &&
              ragged.col_beg == 17152u && ragged.col_end == 17408u);
    Check("decode rejects out-of-range list and job indices",
          !tapid::DecodeStageJob(uniform, 6u, 0u, &ragged) &&
              !tapid::DecodeStageJob(uniform, 0u, 68u, &ragged));

    Check("shape arithmetic rejects configured capacity overflow",
          !tapid::ResolveStageShape(
               StageShape::Uniform, StageDependency::RowStripe,
               tapid::capacity::kMaxTokens + 1u, 1u,
               tapid::TileChoice{128u, 128u}).valid &&
              !tapid::ResolveStageShape(
               StageShape::Uniform, StageDependency::RowStripe,
               1u, (uint32_t)TOKEN_COL_CAP + 1u,
               tapid::TileChoice{128u, 128u}).valid);
    Check("shape arithmetic rejects zero tile extents",
          !tapid::ResolveStageShape(
               StageShape::Uniform, StageDependency::RowStripe,
               1u, 128u, tapid::TileChoice{0u, 128u}).valid &&
              !tapid::ResolveStageShape(
               StageShape::Uniform, StageDependency::RowStripe,
               1u, 128u, tapid::TileChoice{1u, 0u}).valid);
    Check("RowReduce rejects a partial-width choice",
          !tapid::ResolveStageShape(
               StageShape::RowReduce, StageDependency::RowStripe,
               8u, 5120u, tapid::TileChoice{8u, 256u}).valid);
    // Arbitrary partial-row Sequence: tile_rows (7) != rows (8) must be
    // rejected regardless of the list cap, so these literals are not the cap.
    Check("Sequence rejects a partial-row choice",
          !tapid::ResolveStageShape(
               StageShape::Sequence, StageDependency::RowStripe,
               8u, 5120u, tapid::TileChoice{7u, 128u}).valid);
    Check("row-tiled strategy rejects more than the list cap",
          !tapid::ResolveStageShape(
               StageShape::Uniform, StageDependency::RowStripe,
               tapid::capacity::kListGroupCap + 1u, 5120u,
               tapid::TileChoice{1u, 256u}).valid);

    // C-EP3: row segments may outnumber the scheduler's per-group list cap.
    std::vector<DestRoute> route_rows(tapid::kMaxExpertSegments);
    for (uint32_t i = 0; i < route_rows.size(); ++i)
        route_rows[i].expert_id = i;
    std::vector<tapid::RowSegment> segments(tapid::kMaxExpertSegments);
    uint32_t n_segments = 0u;
    const bool segments_built = tapid::BuildRowSegments(
        route_rows.data(), (uint32_t)route_rows.size(),
        segments.data(), (uint32_t)segments.size(), &n_segments);
    Check("sorted DestRoute rows become bounded expert segments",
          segments_built && n_segments == tapid::kMaxExpertSegments &&
              segments[0].row_beg == 0u &&
              segments[257].row_end == 258u &&
              segments[257].expert_id == 257u);

    const tapid::TileChoice segment_choice{128u, 128u, true};
    const tapid::RuntimeStageShape segment_shape = tapid::ResolveStageShape(
        StageShape::Uniform, StageDependency::FullBarrier,
        258u, 256u, segment_choice, 0u,
        tapid::RowSegmentView{segments.data(), n_segments});
    uint32_t decoded_jobs = 0u;
    bool segment_decode_ok = segment_shape.valid &&
        segment_shape.row_tiles == 258u && segment_shape.lists_used == 120u &&
        segment_shape.total_jobs == 516u;
    std::vector<uint8_t> seen_segments(258u, 0u);
    std::vector<uint8_t> seen_job_ids(segment_shape.total_jobs, 0u);
    for (uint32_t list = 0u; segment_decode_ok &&
         list < segment_shape.lists_used; ++list) {
        const uint32_t n_jobs = tapid::JobsInStageList(segment_shape, list);
        for (uint32_t job = 0u; job < n_jobs; ++job) {
            tapid::StageJobRect rect{};
            if (!tapid::DecodeStageJob(segment_shape, list, job, &rect) ||
                rect.segment_index >= n_segments ||
                rect.expert_id != segments[rect.segment_index].expert_id ||
                rect.row_beg < segments[rect.segment_index].row_beg ||
                rect.row_end > segments[rect.segment_index].row_end ||
                rect.row_end <= rect.row_beg ||
                rect.job_id >= segment_shape.total_jobs ||
                seen_job_ids[rect.job_id] != 0u) {
                segment_decode_ok = false;
                break;
            }
            seen_segments[rect.segment_index] = 1u;
            seen_job_ids[rect.job_id] = 1u;
            ++decoded_jobs;
        }
    }
    uint32_t row_beg = 0u, row_end = 0u;
    segment_decode_ok = segment_decode_ok &&
        decoded_jobs == segment_shape.total_jobs &&
        tapid::StageListRows(segment_shape, 119u, &row_beg, &row_end) &&
        row_beg == 0u && row_end == 258u;
    for (uint8_t seen : seen_segments) segment_decode_ok &= seen != 0u;
    for (uint8_t seen : seen_job_ids) segment_decode_ok &= seen != 0u;
    Check("258 expert segments fit 120 lists and decode into isolated, unique jobs",
          segment_decode_ok);

    DestRoute grouped_routes[6]{};
    const uint32_t grouped_ids[6] = {7u, 7u, 8u, 8u, 8u, 9u};
    for (uint32_t i = 0; i < 6u; ++i)
        grouped_routes[i].expert_id = grouped_ids[i];
    tapid::RowSegment grouped_segments[3]{};
    uint32_t n_grouped = 0u;
    const bool grouped_ok = tapid::BuildRowSegments(
        grouped_routes, 6u, grouped_segments, 3u, &n_grouped);
    Check("segment scan coalesces adjacent rows with the same expert id",
          grouped_ok && n_grouped == 3u &&
              grouped_segments[0].row_beg == 0u &&
              grouped_segments[0].row_end == 2u &&
              grouped_segments[1].row_beg == 2u &&
              grouped_segments[1].row_end == 5u &&
              grouped_segments[2].row_beg == 5u &&
              grouped_segments[2].row_end == 6u);

    DestRoute unsorted_routes[3]{};
    unsorted_routes[0].expert_id = 1u;
    unsorted_routes[1].expert_id = 2u;
    unsorted_routes[2].expert_id = 1u;
    tapid::RowSegment one_segment[1]{};
    uint32_t n_unsorted = 0u;
    Check("segment scan rejects unsorted expert ids and undersized output",
          !tapid::BuildRowSegments(
               unsorted_routes, 3u, segments.data(),
               (uint32_t)segments.size(), &n_unsorted) &&
          !tapid::BuildRowSegments(
               route_rows.data(), (uint32_t)route_rows.size(),
               one_segment, 1u, &n_unsorted));

    Check("null data rejected",
          ValidateTensorShape(nullptr, 1u, 1u, 1u) ==
              TensorShapeStatus::NullData);
    Check("zero rows rejected",
          ValidateTensorShape(&sentinel, 1u, 0u, 1u) ==
              TensorShapeStatus::ZeroExtent);
    Check("zero columns rejected",
          ValidateTensorShape(&sentinel, 1u, 1u, 0u) ==
              TensorShapeStatus::ZeroExtent);
    Check("element mismatch rejected",
          ValidateTensorShape(&sentinel, 7u, 2u, 4u) ==
              TensorShapeStatus::ElementCountMismatch);
    Check("row capacity is independent",
          ValidateTensorShape(&sentinel,
                              ((size_t)N_ROWS_BUFFER + 1u),
                              (uint32_t)N_ROWS_BUFFER + 1u, 1u) ==
              TensorShapeStatus::RowCapacityExceeded);
    Check("column capacity is independent",
          ValidateTensorShape(&sentinel,
                              ((size_t)TOKEN_COL_CAP + 1u), 1u,
                              (uint32_t)TOKEN_COL_CAP + 1u) ==
              TensorShapeStatus::ColumnCapacityExceeded);
    Check("exact allocation capacity accepted",
          ValidateTensorShape(&sentinel,
                              (size_t)N_ROWS_BUFFER * TOKEN_COL_CAP,
                              (uint32_t)N_ROWS_BUFFER,
                              (uint32_t)TOKEN_COL_CAP) ==
              TensorShapeStatus::Ok);
    Check("ragged active shape accepted",
          ValidateTensorShape(&sentinel, 129u * 257u, 129u, 257u) ==
              TensorShapeStatus::Ok);

    tapid::KernelDescriptor gemm_desc{};
    gemm_desc.dim_rule = tapid::KernelDimRule::GemmLike;
    gemm_desc.weight_layout = tapid::WeightLayoutRule::ExpertMatrix;
    gemm_desc.max_job_rows = 128u;
    gemm_desc.max_job_cols = 256u;
    gemm_desc.max_job_elems = 16384u;
    Check("WorkerOP bounds accept a legal GEMM rectangle",
          tapid::TileChoiceFitsWorker(
              gemm_desc, tapid::TileChoice{64u, 256u}, 64u, 5120u));
    Check("WorkerOP bounds reject rows, columns, and area independently",
          !tapid::TileChoiceFitsWorker(
              gemm_desc, tapid::TileChoice{129u, 128u}, 129u, 5120u) &&
              !tapid::TileChoiceFitsWorker(
              gemm_desc, tapid::TileChoice{64u, 257u}, 64u, 5120u) &&
              !tapid::TileChoiceFitsWorker(
              gemm_desc, tapid::TileChoice{128u, 256u}, 128u, 5120u));
    Check("runtime stage extent fits allocation caps",
          tapid::StageExtentFits(
              gemm_desc, tapid::KernelExtent{129u, 257u, 80u},
              129u, 80u, (uint32_t)N_ROWS_BUFFER, (uint32_t)TOKEN_COL_CAP));
    Check("row-expanding stage is rejected by current ABI",
          !tapid::StageExtentFits(
              gemm_desc, tapid::KernelExtent{130u, 257u, 80u},
              129u, 80u, (uint32_t)N_ROWS_BUFFER, (uint32_t)TOKEN_COL_CAP));
    Check("stage exceeding DataBlock column cap is rejected",
          !tapid::StageExtentFits(
              gemm_desc, tapid::KernelExtent{129u, (uint32_t)TOKEN_COL_CAP + 1u, 80u},
              129u, 80u, (uint32_t)N_ROWS_BUFFER, (uint32_t)TOKEN_COL_CAP));
    Check("stage inner dimension cannot exceed its input width",
          !tapid::StageExtentFits(
              gemm_desc, tapid::KernelExtent{129u, 257u, 81u},
              129u, 80u, (uint32_t)N_ROWS_BUFFER, (uint32_t)TOKEN_COL_CAP));

    // FA-specific e2e invariants, independent of the retired per-tile geometry.
    Check("FA body retains a 16-row register chunk inside each scheduled tile",
          qwen27b::fa_e2e::kQueryRowsPerChunk == 16u);

    Check("FA blocked K/V fits under the existing persistent reservation",
          qwen27b::fa_e2e::FullAttnSmemBytes(qwen27b::kHeadDim) ==
                  16u * 1024u &&
              WORKER_OP_MAX_SMEM_BYTES == EXPERT_FFN_GATEUP_SMEM_BYTES);

    Check("FA causal skip rejects a key block wholly above the tile diagonal",
          qwen27b::fa_e2e::CausalTileKeyCount(32u, 32u, 16u) == 0u);
    Check("FA causal skip clips a diagonal key block once per query row",
          qwen27b::fa_e2e::CausalRowKeyCount(19u, 16u, 16u) == 4u);
    Check("FA causal skip retains a key block wholly below the diagonal",
          qwen27b::fa_e2e::CausalRowKeyCount(40u, 16u, 16u) == 16u);

    std::printf("runtime_shape_test: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
