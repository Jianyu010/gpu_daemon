// Qwen3.6-27B output head: the 64-layer tail as one SOP.
//   RmsNorm(x) -> LmHead(W_lm, sub-blocked, fused local argmax) -> Argmax
// Stage 0 matches the final_norm SOP's single stage; the head SOP is the
// production tail node.

#include "tapid/sop.cuh"
#include "tapid/weights.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "qwen_tiling.cuh"

namespace {

constexpr SOP MakeHeadSop()
{
    SOP s{};
    s.n_stages = 3u;
    s.n_pingpong = 2u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::DenseWeight;
    s.handler = JobHandlerMode::WORKER;
    // Review 1.5 (decode back edge): this SOP's terminal IS the head result
    // of a decode chain — declare that the completion seam (CleanupTail →
    // DecodeBackEdge) closes the loop here: credit the slot's turn ledger,
    // mark EOS/budget slots done, restamp the consumed terminal-input block
    // into the next [M,1] token-id block and republish it. Inert for
    // non-decode runs (no armed slot ⇒ no rows resolve ⇒ plain release).
    s.out_pc = OutputPcPolicy::DecodeBackEdge;
    s.has_combine = 0u;

    // Final RMSNorm. Same scale binding as final_norm_sop.cu: the DenseWeight
    // ABI has no model-global FinalNormScale role, so the scale rides layer
    // 63's otherwise-unused GdnNormScale slot (layer 63 is FullAttention).
    s.stage[0].func = qwen27b::op::RmsNorm;
    s.stage[0].shape = StageShape::RowReduce;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[0].dtype_code = (uint8_t)DType::F32;
    s.stage[0].params = KernelParams{GemmParams{
        0u, qwen27b::kHidden, qwen27b::kHidden,
        tapid::PackDenseWeightRoles(qwen27b::role::GdnNormScale)}};

    // Sub-blocked lm_head: output [rows, kLmHeadPartialCols], weight
    // sub-block s's (max, argmax) partial at columns 2s/2s+1.
    // tile_m = 0: dynamic rows.
    s.stage[1].func = qwen27b::op::LmHead;
    s.stage[1].shape = StageShape::Uniform;
    s.stage[1].dep = StageDependency::RowStripe;
    s.stage[1].dtype_code = (uint8_t)DType::F32;
    s.stage[1].params = KernelParams{GemmParams{
        0u, qwen27b::kLmHeadPartialCols, qwen27b::kHidden,
        tapid::PackDenseWeightRoles(qwen27b::role::LmHead)}};

    s.stage[2].func = qwen27b::op::Argmax;
    s.stage[2].shape = StageShape::Uniform;
    s.stage[2].dep = StageDependency::RowStripe;
    s.stage[2].dtype_code = (uint8_t)DType::F32;
    s.stage[2].params = KernelParams{GemmParams{
        0u, 2u, qwen27b::kLmHeadPartialCols, 0u}};

    return s;
}

constexpr SOP QWEN27B_HEAD_SOP = MakeHeadSop();

static_assert(QWEN27B_HEAD_SOP.n_stages <= tapid::capacity::kMaxStagesPerNode,
              "Head SOP outgrew tapid::capacity::kMaxStagesPerNode");

}  // namespace

REGISTER_SOP(qwen27b_head, qwen27b::node::Head, QWEN27B_HEAD_SOP);
REGISTER_SOP_TILING(qwen27b_head_tiling, qwen27b::node::Head,
                    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::LmHeadTiling,
                    qwen27b_sopdev::D1Tiling);
