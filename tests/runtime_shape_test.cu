#include <cstdio>
#include <vector>

#include "buffer_types.cuh"
#include "tapid/sop.cuh"
#include "tapid/weights.cuh"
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

    const tapid::StageTilePlan split =
        tapid::PlanSplitK2D(4u, 5120u, 128u, 128u, 8u);
    Check("split-K strategy multiplies only the job axis",
          split.job_count == 320u && split.completion_rows == 1u &&
              split.completion_cols == 40u && split.n_k_slices == 8u);
    tapid::DecodedTile split_first{}, split_second_slice{}, split_last{};
    Check("split-K decode preserves output coordinates and exposes slice id",
          tapid::DecodeSplitK2D(4u, 5120u, 128u, 128u,
                                split, 0u, &split_first) &&
              tapid::DecodeSplitK2D(4u, 5120u, 128u, 128u,
                                    split, 40u, &split_second_slice) &&
              tapid::DecodeSplitK2D(4u, 5120u, 128u, 128u,
                                    split, 319u, &split_last) &&
              split_first.col_beg == 0u && split_first.k_slice == 0u &&
              split_second_slice.col_beg == 0u &&
              split_second_slice.k_slice == 1u &&
              split_last.col_beg == 4992u && split_last.col_end == 5120u &&
              split_last.k_slice == 7u && split_last.dependency_tile == 39u);

    const uint32_t packed_split_roles = tapid::PackSplitK(
        tapid::PackDenseWeightRoles(WeightRole::MlpDown), 8u);
    StageDirective split_weight_stage{};
    split_weight_stage.params.weights.weight_roles = packed_split_roles;
    Check("split-K packing preserves dense weight roles",
          tapid::UnpackSplitK(packed_split_roles) == 8u &&
              tapid::DenseWeightStageRoleSlot(split_weight_stage, 0u) ==
                  (uint32_t)WeightRole::MlpDown);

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
