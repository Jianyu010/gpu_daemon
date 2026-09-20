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
                               81u, 17408u, 5120u, 80u},
              &default_uniform) &&
              default_uniform.tile_rows == 128u &&
              default_uniform.tile_cols == 128u);
    Check("SDK default strategy makes RowReduce full width",
          tapid::DefaultStageTiling(
              tapid::TileQuery{StageShape::RowReduce, StageDependency::RowStripe,
                               81u, 17408u, 17408u, 80u},
              &default_reduce) &&
              default_reduce.tile_rows == 128u &&
              default_reduce.tile_cols == 17408u);
    Check("SDK default strategy makes Sequence span all rows",
          tapid::DefaultStageTiling(
              tapid::TileQuery{StageShape::Sequence, StageDependency::RowStripe,
                               81u, 6144u, 6144u, 80u},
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
    const tapid::RuntimeStageShape chunked_sequence =
        tapid::ResolveStageShape(
            StageShape::Sequence, StageDependency::RowStripe,
            81u, 5120u, tapid::TileChoice{80u, 128u});
    Check("Sequence accepts row chunks in ordered row lists",
          chunked_sequence.valid && chunked_sequence.row_tiles == 2u &&
              chunked_sequence.lists_used == 2u &&
              chunked_sequence.total_jobs == 80u);
    Check("row-tiled strategy rejects more than the list cap",
          !tapid::ResolveStageShape(
               StageShape::Uniform, StageDependency::RowStripe,
               81u, 5120u, tapid::TileChoice{1u, 256u}).valid);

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

    const tapid::StageTilePlan square = tapid::PlanRect2D(129u, 257u, 128u, 128u);
    const tapid::StageTilePlan wide = tapid::PlanRect2D(129u, 257u, 64u, 256u);
    Check("128x128 strategy derives six jobs",
          square.job_count == 6u && square.completion_rows == 2u &&
              square.completion_cols == 3u);
    Check("64x256 strategy derives six differently grouped jobs",
          wide.job_count == 6u && wide.completion_rows == 3u &&
              wide.completion_cols == 2u);

    const tapid::StageTilePlan fa_production =
        qwen27b::fa_e2e::PlanFullHeadAttention(
            1024u,
            qwen27b::fa_e2e::Dims{qwen27b::kNumQHeads,
                                  qwen27b::kNumKVHeads,
                                  qwen27b::kHeadDim});
    Check("FA plan owns one full head per 128-row job",
          fa_production.job_count == 192u &&
              fa_production.completion_rows == 8u &&
              fa_production.completion_cols == qwen27b::kNumQHeads &&
              fa_production.tile_rows == 128u &&
              fa_production.tile_cols == qwen27b::kHeadDim);

    tapid::DecodedTile fa_head{};
    Check("FA decode preserves exact head boundaries",
          qwen27b::fa_e2e::DecodeFullHeadAttention(
              1024u,
              qwen27b::fa_e2e::Dims{qwen27b::kNumQHeads,
                                    qwen27b::kNumKVHeads,
                                    qwen27b::kHeadDim},
              fa_production, 25u, &fa_head) &&
              fa_head.row_beg == 128u && fa_head.row_end == 256u &&
              fa_head.col_beg == qwen27b::kHeadDim &&
              fa_head.col_end == 2u * qwen27b::kHeadDim);

    Check("FA body retains a 16-row register chunk inside each scheduled tile",
          qwen27b::fa_e2e::kQueryRowsPerChunk == 16u);

    Check("FA blocked K/V fits under the existing persistent reservation",
          qwen27b::fa_e2e::FullAttnSmemBytes(qwen27b::kHeadDim) ==
                  16u * 1024u &&
              WORKER_OP_MAX_SMEM_BYTES == EXPERT_FFN_GATEUP_SMEM_BYTES);

    StageDirective fa_stage{};
    fa_stage.dep = qwen27b::fa_e2e::kFullAttnOutputDependency;
    tapid::DecodedTile out_proj_tile{};
    out_proj_tile.row_beg = 0u;
    out_proj_tile.row_end = 128u;
    out_proj_tile.col_beg = 0u;
    out_proj_tile.col_end = 128u;
    Check("FA completion edge admits a 128-row output-projection consumer",
          fa_stage.dep == StageDependency::RowStripe &&
              tapid::ResolveRectDependencies(
                  &fa_production, &fa_stage, &out_proj_tile));

    Check("FA causal skip rejects a key block wholly above the tile diagonal",
          qwen27b::fa_e2e::CausalTileKeyCount(32u, 32u, 16u) == 0u);
    Check("FA causal skip clips a diagonal key block once per query row",
          qwen27b::fa_e2e::CausalRowKeyCount(19u, 16u, 16u) == 4u);
    Check("FA causal skip retains a key block wholly below the diagonal",
          qwen27b::fa_e2e::CausalRowKeyCount(40u, 16u, 16u) == 16u);

    tapid::DecodedTile last{};
    Check("wide strategy decodes ragged final bounds",
          tapid::DecodeRect2D(129u, 257u, 64u, 256u, wide, 5u, &last) &&
              last.row_beg == 128u && last.row_end == 129u &&
              last.col_beg == 256u && last.col_end == 257u &&
              last.completion_row == 2u && last.completion_col == 1u);

    tapid::RectTopologyValidator topology{};
    bool topology_ok = tapid::BeginRectTopologyValidation(topology, wide);
    for (uint32_t i = 0u; topology_ok && i < wide.job_count; i++) {
        tapid::DecodedTile tile{};
        topology_ok = tapid::DecodeRect2D(
                          129u, 257u, 64u, 256u, wide, i, &tile) &&
                      tapid::AddRectTopologyTile(topology, wide, tile);
    }
    Check("decoded jobs exactly cover the advertised completion rectangle",
          topology_ok && tapid::FinishRectTopologyValidation(
                             topology, wide, 129u, 257u));

    tapid::RectTopologyValidator duplicate_topology{};
    tapid::DecodedTile first{};
    tapid::DecodeRect2D(129u, 257u, 64u, 256u, wide, 0u, &first);
    Check("duplicate completion cells are rejected",
          tapid::BeginRectTopologyValidation(duplicate_topology, wide) &&
              tapid::AddRectTopologyTile(duplicate_topology, wide, first) &&
              !tapid::AddRectTopologyTile(duplicate_topology, wide, first));

    tapid::RectTopologyValidator gap_topology{};
    bool gap_added = tapid::BeginRectTopologyValidation(gap_topology, wide);
    for (uint32_t i = 0u; gap_added && i < wide.job_count; i++) {
        tapid::DecodedTile tile{};
        gap_added = tapid::DecodeRect2D(
                        129u, 257u, 64u, 256u, wide, i, &tile);
        if (tile.completion_col == 1u) tile.col_beg = 255u;
        gap_added = gap_added &&
                    tapid::AddRectTopologyTile(gap_topology, wide, tile);
    }
    Check("overlapping or gapped completion partitions are rejected",
          gap_added && !tapid::FinishRectTopologyValidation(
                           gap_topology, wide, 129u, 257u));

    StageDirective previous_stage{};
    previous_stage.dep = StageDependency::RowStripe;
    tapid::DecodedTile dependent{};
    const bool dependency_decoded =
        tapid::DecodeRect2D(129u, 257u, 64u, 256u, wide, 4u, &dependent) &&
        tapid::ResolveRectDependencies(&square, &previous_stage, &dependent);
    Check("dependency keys map into the previous strategy plan",
          dependency_decoded && dependent.dependency_row == 1u &&
              dependent.dependency_col == 0u && dependent.dependency_tile == 3u);

    const tapid::StageTilePlan too_tall =
        tapid::PlanRect2D(256u, 257u, 256u, 128u);
    tapid::DecodedTile crossing{};
    const bool crossing_decoded =
        tapid::DecodeRect2D(256u, 257u, 256u, 128u, too_tall, 0u, &crossing);
    Check("incompatible cross-plan row dependency is rejected",
          crossing_decoded &&
              !tapid::ResolveRectDependencies(&square, &previous_stage, &crossing));

    tapid::DecodedTile widened{};
    widened.row_beg = 0u;
    widened.row_end = 64u;
    widened.col_beg = 256u;
    widened.col_end = 512u;
    Check("RowStripe dependency ignores widened column groups",
          tapid::ResolveRectDependencies(&square, &previous_stage, &widened) &&
              tapid::DependencyKeysInPlan(previous_stage.dep, square, widened));

    previous_stage.dep = StageDependency::FullBarrier;
    tapid::DecodedTile reshaped{};
    reshaped.row_beg = 0u;
    reshaped.row_end = 129u;
    reshaped.col_beg = 0u;
    reshaped.col_end = 1024u;
    Check("FullBarrier dependency ignores tile axes after shape changes",
          tapid::ResolveRectDependencies(&square, &previous_stage, &reshaped) &&
              tapid::DependencyKeysInPlan(previous_stage.dep, square, reshaped));

    std::printf("runtime_shape_test: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
