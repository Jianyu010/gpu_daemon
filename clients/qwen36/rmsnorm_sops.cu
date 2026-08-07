// Qwen3.6 RMSNorm SOPs: pure-data recipes registered through the public SDK.

#include "tapid/sop.cuh"

#include "qwen36_ids.cuh"
#include "qwen36_profile.cuh"

namespace {

SOP MakeRmsNormSop(WeightRole role)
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
    s.has_combine = 0u;
    s.stage[0].func = qwen36::RmsNorm;
    s.stage[0].directive = DirectiveType::RowStripe1D;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[0].params.norm.reserved0 = static_cast<uint32_t>(role);
    s.stage[0].params.norm = NormParams{
        qwen36::kHiddenSize, qwen36::kRmsNormEpsilon, 0u, 0u};
    return s;
}

const SOP QWEN36_INPUT_NORM = MakeRmsNormSop(WeightRole::InputNorm);
const SOP QWEN36_POST_ATTN_NORM = MakeRmsNormSop(WeightRole::PostAttentionNorm);
const SOP QWEN36_FINAL_NORM = MakeRmsNormSop(WeightRole::FinalNorm);

}  // namespace

REGISTER_SOP(qwen36_input_norm, qwen36::InputNormNode, QWEN36_INPUT_NORM);
REGISTER_SOP(qwen36_post_attention_norm, qwen36::PostAttentionNormNode,
             QWEN36_POST_ATTN_NORM);
REGISTER_SOP(qwen36_final_norm, qwen36::FinalNormNode, QWEN36_FINAL_NORM);
