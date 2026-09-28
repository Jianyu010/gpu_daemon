// Qwen3.5-122B router top-k SOP using the model-specific routed-carrier body.
#include "models/workerop/common/op_ids.cuh"
#include "tapid/sop.cuh"
#include "tapid/weights.cuh"
#include "models/model_assembly/qwen3_5_122b_moe/model_spec.cuh"
#include "models/sop/qwen3_6_27b_dense/qwen_tiling.cuh"

namespace {

constexpr SOP MakeRouterTopkSop()
{
    using namespace qwen35_122b;
    SOP s{};
    s.n_stages = 1u;
    s.n_pingpong = 0u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::DenseWeight;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    s.stage[0] = StageDirective{
        op::RouterTopk, StageShape::RowReduce, StageDependency::RowStripe,
        (uint8_t)DType::F32,
        KernelParams{GemmParams{0u, kCarrierWidth, kHidden, 0u}}};
    s.stage[0].params.gemm.split_k = tapid::PackDenseWeightRoles(
        role::RouterPostNormScale, role::RouterWeight, role::SharedGateWeight);
    return s;
}

constexpr SOP kRouterTopkSop = MakeRouterTopkSop();
static_assert(kRouterTopkSop.n_stages == 1u,
              "Qwen3.5 router SOP is one whole-row stage");

}  // namespace

REGISTER_SOP(qwen35_122b_router_topk, qwen35_122b::node::MoeRouter,
             kRouterTopkSop);
REGISTER_SOP_TILING(qwen35_122b_router_topk_tiling,
                    qwen35_122b::node::MoeRouter,
                    qwen27b_sopdev::D1Tiling);
