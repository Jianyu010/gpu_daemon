// Qwen3.6-27B dense MLP vertical slice:
//   RmsNorm(x) -> GateUpSwiGLU(Wg, Wu) -> DownAccum(Wd, residual=x)

#include "mlp_sop.cuh"
#include "tapid/weights.cuh"

namespace {

constexpr uint32_t kMlpM = 8u;
constexpr uint32_t kMlpDModel = 16u;
constexpr uint32_t kMlpDFfn = 32u;
constexpr uint32_t kGdnE2eM = 257u;
constexpr uint32_t kGdnE2eDModel = 128u;
constexpr uint32_t kGdnE2eDFfn = 256u;

__device__ bool MlpFullRowPlan(
    const tapid::TileStrategyInput& input, tapid::StageTilePlan& out)
{
    out = tapid::PlanRect2D(
        input.rows, input.cols, (uint32_t)ROW_DIM_PER_BLOCK, input.cols);
    return out.job_count != 0u;
}

__device__ bool MlpFullRowDecode(
    const tapid::TileStrategyInput& input,
    const tapid::StageTilePlan& plan,
    uint32_t tile_idx,
    tapid::DecodedTile& out)
{
    return tapid::DecodeRect2D(
               input.rows, input.cols, (uint32_t)ROW_DIM_PER_BLOCK,
               input.cols, plan, tile_idx, &out) &&
           tapid::ResolveRectDependencies(
               input.previous_plan, input.previous_stage, &out);
}

SOP MakeMlpSop(uint32_t rows, uint32_t d_model, uint32_t d_ffn)
{
    SOP s{};
    s.n_stages = 3u;
    s.n_pingpong = 2u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::DenseWeight;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    s.has_combine = 0u;

    // The upstream qwen27b RMSNorm descriptor is Identity. Encode M and the
    // full hidden width in GemmParams, as the upstream GDN SOP does. The body
    // owns epsilon=1e-6. The named weights view carries the role in the final
    // union word without corrupting tile_k.
    s.stage[0].func = qwen27b::op::RmsNorm;
    s.stage[0].directive = qwen27b_sopdev::kMlpFullRowDirective;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[0].params.gemm.tile_m = rows;
    s.stage[0].params.gemm.tile_n = d_model;
    s.stage[0].params.gemm.tile_k = d_model;
    s.stage[0].params.weights.weight_roles =
        tapid::PackDenseWeightRoles(WeightRole::MlpNormScale);

    s.stage[1].func = FuncType::GateUpSwiGLU;
    s.stage[1].directive = DirectiveType::Standard2D;
    s.stage[1].dep = StageDependency::RowStripe;
    s.stage[1].params.gemm.tile_m = rows;
    s.stage[1].params.gemm.tile_n = d_ffn;
    s.stage[1].params.gemm.tile_k = d_model;
    s.stage[1].params.weights.weight_roles = tapid::PackDenseWeightRoles(
        WeightRole::MlpGate, WeightRole::MlpUp);

    // DownAccum declares two inputs: the previous scratch in(0) and the
    // original SOP source in(1), which supplies the residual.
    s.stage[2].func = qwen27b::op::DownAccum;
    s.stage[2].directive = DirectiveType::Standard2D;
    s.stage[2].dep = StageDependency::RowStripe;
    s.stage[2].params.gemm.tile_m = rows;
    s.stage[2].params.gemm.tile_n = d_model;
    s.stage[2].params.gemm.tile_k = d_ffn;
    s.stage[2].params.weights.weight_roles =
        tapid::PackDenseWeightRoles(WeightRole::MlpDown);

    return s;
}

const SOP QWEN27B_MLP_SOP = MakeMlpSop(kMlpM, kMlpDModel, kMlpDFfn);
const SOP QWEN27B_MLP_GDN_E2E_SOP =
    MakeMlpSop(kGdnE2eM, kGdnE2eDModel, kGdnE2eDFfn);

}  // namespace

REGISTER_TILE_STRATEGY(qwen27b_mlp_full_row,
                       qwen27b_sopdev::kMlpFullRowDirective,
                       MlpFullRowPlan,
                       MlpFullRowDecode);
REGISTER_SOP(qwen27b_mlp, qwen27b_sopdev::kMlpNodeKind, QWEN27B_MLP_SOP);
REGISTER_SOP(qwen27b_mlp_gdn_e2e,
             qwen27b_sopdev::kMlpGdnE2eNodeKind,
             QWEN27B_MLP_GDN_E2E_SOP);
