// Qwen3.6-27B dense MLP vertical slice:
//   RmsNorm(x) -> GateUpSwiGLU(Wg, Wu) -> DownAccum(Wd, residual=x)

#include "mlp_sop.cuh"

namespace {

constexpr uint32_t kMlpM = 8u;
constexpr uint32_t kMlpDModel = 16u;
constexpr uint32_t kMlpDFfn = 32u;

constexpr uint32_t PackMlpRoles(WeightRole role0, WeightRole role1)
{
    // DenseWeight PR #100 decodes the final union word one 8-bit role at a
    // time, in WorkerOp descriptor order. Keep this SOP a two-file drop-in:
    // it must still compile on the pre-#100 base where tapid/weights.cuh does
    // not exist yet.
    return static_cast<uint32_t>(role0) |
           (static_cast<uint32_t>(role1) << 8u);
}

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

SOP MakeMlpSop()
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
    // owns epsilon=1e-6. split_k aliases NormParams::reserved1 and carries the
    // one-stage DenseWeight role without corrupting tile_k.
    s.stage[0].func = qwen27b::op::RmsNorm;
    s.stage[0].directive = qwen27b_sopdev::kMlpFullRowDirective;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[0].params.gemm.tile_m = kMlpM;
    s.stage[0].params.gemm.tile_n = kMlpDModel;
    s.stage[0].params.gemm.tile_k = kMlpDModel;
    s.stage[0].params.gemm.split_k =
        static_cast<uint32_t>(WeightRole::NormScale);

    s.stage[1].func = FuncType::GateUpSwiGLU;
    s.stage[1].directive = DirectiveType::Standard2D;
    s.stage[1].dep = StageDependency::RowStripe;
    s.stage[1].params.gemm.tile_m = kMlpM;
    s.stage[1].params.gemm.tile_n = kMlpDFfn;
    s.stage[1].params.gemm.tile_k = kMlpDModel;
    s.stage[1].params.gemm.split_k =
        PackMlpRoles(WeightRole::MlpGate, WeightRole::MlpUp);

    // DownAccum declares two inputs: the previous scratch in(0) and the
    // original SOP source in(1), which supplies the residual.
    s.stage[2].func = qwen27b::op::DownAccum;
    s.stage[2].directive = DirectiveType::Standard2D;
    s.stage[2].dep = StageDependency::RowStripe;
    s.stage[2].params.gemm.tile_m = kMlpM;
    s.stage[2].params.gemm.tile_n = kMlpDModel;
    s.stage[2].params.gemm.tile_k = kMlpDFfn;
    s.stage[2].params.gemm.split_k =
        static_cast<uint32_t>(WeightRole::MlpDown);

    return s;
}

const SOP QWEN27B_MLP_SOP = MakeMlpSop();

}  // namespace

REGISTER_TILE_STRATEGY(qwen27b_mlp_full_row,
                       qwen27b_sopdev::kMlpFullRowDirective,
                       MlpFullRowPlan,
                       MlpFullRowDecode);
REGISTER_SOP(qwen27b_mlp, qwen27b_sopdev::kMlpNodeKind, QWEN27B_MLP_SOP);
