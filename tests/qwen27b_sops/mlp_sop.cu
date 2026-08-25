// Qwen3.6-27B dense MLP vertical slice:
//   RmsNorm(x) -> GateUpSwiGLU(Wg, Wu) -> DownAccum(Wd, residual=x)

#include "mlp_sop.cuh"
#include "tapid/weights.cuh"

namespace {

#ifndef TAPID_MLP_SPLIT_K
#define TAPID_MLP_SPLIT_K 8
#endif

constexpr uint8_t kProductionSplitK = (uint8_t)TAPID_MLP_SPLIT_K;
constexpr uint32_t kGateTestM = 8u;
constexpr uint32_t kGateTestDModel = 16u;
constexpr uint32_t kGateTestDFfn = 32u;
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

SOP MakeMlpSop(
    uint32_t rows, uint32_t d_model, uint32_t d_ffn, DType dtype,
    uint8_t split_k = 0u)
{
    SOP s{};
    s.n_stages = split_k > 1u ? 4u : 3u;
    s.n_pingpong = 2u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::DenseWeight;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    s.has_combine = 0u;
    for (uint32_t i = 0u; i < s.n_stages; i++) {
        s.stage[i].dtype_code = (uint8_t)dtype;
    }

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
    if (split_k > 1u) {
        s.stage[2].directive = DirectiveType::SplitK;
        s.stage[2].dep = StageDependency::FullBarrier;
    } else {
        s.stage[2].directive = DirectiveType::Standard2D;
        s.stage[2].dep = StageDependency::RowStripe;
    }
    s.stage[2].params.gemm.tile_m = rows;
    s.stage[2].params.gemm.tile_n = d_model;
    s.stage[2].params.gemm.tile_k = d_ffn;
    s.stage[2].params.weights.weight_roles = tapid::PackSplitK(
        tapid::PackDenseWeightRoles(WeightRole::MlpDown), split_k);

    if (split_k > 1u) {
        s.stage[3].func = qwen27b::op::SplitKReduce;
        s.stage[3].directive = DirectiveType::Standard2D;
        s.stage[3].dep = StageDependency::RowStripe;
        s.stage[3].params.gemm.tile_m = rows;
        s.stage[3].params.gemm.tile_n = d_model;
        s.stage[3].params.gemm.tile_k = d_model;
        s.stage[3].params.weights.weight_roles =
            tapid::PackSplitK(0u, split_k);
    }

    return s;
}

const SOP QWEN27B_MLP_SOP =
    MakeMlpSop(0u, qwen27b::kHidden, qwen27b::kIntermediate,
               DType::F32, kProductionSplitK);
const SOP QWEN27B_MLP_BF16_SOP =
    MakeMlpSop(0u, qwen27b::kHidden, qwen27b::kIntermediate,
               DType::BF16, kProductionSplitK);
const SOP QWEN27B_MLP_GDN_E2E_SOP =
    MakeMlpSop(kGdnE2eM, kGdnE2eDModel, kGdnE2eDFfn, DType::F32);
const SOP QWEN27B_MLP_GDN_E2E_BF16_SOP =
    MakeMlpSop(kGdnE2eM, kGdnE2eDModel, kGdnE2eDFfn, DType::BF16);
const SOP QWEN27B_MLP_GATE_TEST_SOP =
    MakeMlpSop(kGateTestM, kGateTestDModel, kGateTestDFfn, DType::F32);

}  // namespace

REGISTER_TILE_STRATEGY(qwen27b_mlp_full_row,
                       qwen27b_sopdev::kMlpFullRowDirective,
                       MlpFullRowPlan,
                       MlpFullRowDecode);
REGISTER_SOP(qwen27b_mlp, qwen27b_sopdev::kMlpNodeKind, QWEN27B_MLP_SOP);
REGISTER_SOP(qwen27b_mlp_bf16,
             qwen27b_sopdev::kMlpBf16NodeKind,
             QWEN27B_MLP_BF16_SOP);
REGISTER_SOP(qwen27b_mlp_gdn_e2e,
             qwen27b_sopdev::kMlpGdnE2eNodeKind,
             QWEN27B_MLP_GDN_E2E_SOP);
REGISTER_SOP(qwen27b_mlp_gdn_e2e_bf16,
             qwen27b_sopdev::kMlpGdnE2eBf16NodeKind,
             QWEN27B_MLP_GDN_E2E_BF16_SOP);
REGISTER_SOP(qwen27b_mlp_gate_test,
             qwen27b_sopdev::kMlpGateTestNodeKind,
             QWEN27B_MLP_GATE_TEST_SOP);
