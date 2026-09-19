// Test-only Qwen3.6-27B model-wide final RMSNorm.
//
// The DenseWeight ABI currently has no model-global FinalNormScale role.  The
// issue #121 comparison binds the final scale at layer 63's GdnNormScale slot;
// layer 63 is FullAttention, so that slot is otherwise unused.  This alias is
// deliberately local to the correctness tool and is not a loader contract.

#include "tapid/sop.cuh"
#include "tapid/weights.cuh"
#include "models/workerop/qwen3_6_27b_dense/gdn_prefill_e2e.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "qwen_tiling.cuh"

namespace {

SOP MakeFinalNormSop()
{
    SOP s{};
    s.n_stages = 1u;
    s.n_pingpong = 0u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::DenseWeight;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;

    s.stage[0].dtype_code = (uint8_t)DType::F32;
    s.stage[0].func = qwen27b::op::RmsNorm;
    s.stage[0].shape = StageShape::RowReduce;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[0].params.gemm.tile_m = 0u;  // dynamic request rows
    s.stage[0].params.gemm.tile_n = qwen27b::kHidden;
    s.stage[0].params.gemm.tile_k = qwen27b::kHidden;
    s.stage[0].params.weights.weight_roles =
        tapid::PackDenseWeightRoles(qwen27b::role::GdnNormScale);
    return s;
}

const SOP QWEN27B_FINAL_NORM_SOP = MakeFinalNormSop();

}  // namespace

REGISTER_SOP(qwen27b_final_norm,
             qwen27b::node::FinalNorm,
             QWEN27B_FINAL_NORM_SOP);
REGISTER_SOP_TILING(qwen27b_final_norm_tiling,
                    qwen27b::node::FinalNorm,
                    qwen27b_sopdev::D1Tiling);
