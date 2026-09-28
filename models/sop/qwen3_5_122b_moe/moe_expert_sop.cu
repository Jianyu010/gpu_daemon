// Qwen3.5-122B routed MoE expert SOP (issue #188, C-EP3).
#include "models/model_assembly/qwen3_5_122b_moe/model_spec.cuh"
#include "tapid/sop.cuh"
#include "tapid/tiling.cuh"

namespace {
using namespace qwen35_122b;

constexpr SOP MakeMoeExpertSop()
{
    SOP s{};
    s.n_stages = 2u;
    s.n_pingpong = 1u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::RoutedExpert;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    s.has_combine = 0u;

    s.stage[0] = StageDirective{
        op::MoeGateUp, StageShape::Uniform, StageDependency::RowStripe,
        (uint8_t)DType::F32,
        KernelParams{GemmParams{0u, kMoeIntermediate, kHidden, 0u}}};
    s.stage[1] = StageDirective{
        op::MoeDown, StageShape::Uniform, StageDependency::FullBarrier,
        (uint8_t)DType::F32,
        KernelParams{GemmParams{0u, kExpertContributionWidth,
                                kMoeIntermediate, 0u}}};
    return s;
}

__host__ __device__ bool MoeExpertSegmentTiling(
    const tapid::TileQuery& q, tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u) return false;
    *out = tapid::TileChoice{32u, 256u, true};
    return true;
}

constexpr SOP MOE_EXPERT_SOP = MakeMoeExpertSop();
static_assert(MOE_EXPERT_SOP.n_stages == 2u);
}  // namespace

REGISTER_SOP(qwen35_122b_moe_expert, qwen35_122b::node::MoeExpert,
             MOE_EXPERT_SOP);
REGISTER_SOP_TILING(qwen35_122b_moe_expert_tiling,
                    qwen35_122b::node::MoeExpert,
                    MoeExpertSegmentTiling, MoeExpertSegmentTiling);
