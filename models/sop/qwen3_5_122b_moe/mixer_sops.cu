// Qwen3.5-122B mixer and final-normalization SOPs (issue #188).
// These select model-private Qwen3.5 WorkerOP IDs (186-196), with this
// model's head dimensions and DenseWeight role ABI.
#include "models/workerop/common/op_ids.cuh"
#include "tapid/sop.cuh"
#include "tapid/weights.cuh"
#include "models/model_assembly/qwen3_5_122b_moe/model_spec.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/workerop/qwen3_5_122b_moe/gdn_prefill_e2e.cuh"
#include "models/workerop/qwen3_5_122b_moe/fa_prefill_e2e.cuh"
#include "models/sop/qwen3_6_27b_dense/qwen_tiling.cuh"

namespace {

using qwen35_122b::op::FaOutProjAccum;
using qwen35_122b::op::FullAttnPrefill;
using qwen35_122b::op::GdnConvSiLU;
using qwen35_122b::op::GdnGateNorm;
using qwen35_122b::op::GdnInputProj;
using qwen35_122b::op::GdnScan;
using qwen35_122b::op::GdnScanPrep;
using qwen35_122b::op::OutProjAccum;
using qwen35_122b::op::QkNormRope;
using qwen35_122b::op::QkvProj;
using qwen35_122b::op::RmsNorm;

constexpr qwen35_122b::mixer::gdn_e2e::Dims kGdnDims{
    qwen35_122b::kGdnNumKHeads,
    qwen35_122b::kGdnHeadDim,
    qwen35_122b::kGdnNumVHeads,
    qwen35_122b::kGdnHeadDim};
constexpr qwen35_122b::mixer::fa_e2e::Dims kFaDims{
    qwen35_122b::kFaNumQHeads,
    qwen35_122b::kFaNumKvHeads,
    qwen35_122b::kFaHeadDim};

constexpr KernelParams GdnParams(uint32_t k, uint32_t n)
{
    return KernelParams{GemmParams{
        qwen35_122b::mixer::gdn_e2e::EncodeParams(kGdnDims), n, k, 0u}};
}

constexpr KernelParams FaParams(uint32_t k, uint32_t n)
{
    return KernelParams{GemmParams{
        qwen35_122b::mixer::fa_e2e::EncodeParams(kFaDims), n, k, 0u}};
}

constexpr SOP MakeGdnMixerSop()
{
    constexpr uint32_t hidden = qwen35_122b::kHidden;
    constexpr uint32_t qkv =
        2u * kGdnDims.nk * kGdnDims.dk + kGdnDims.nv * kGdnDims.dv;
    constexpr uint32_t value = kGdnDims.nv * kGdnDims.dv;
    constexpr uint32_t projected = qkv + value + 2u * kGdnDims.nv + 4u;
    constexpr uint32_t prepared = projected;

    SOP s{};
    s.n_stages = 7u;
    s.n_pingpong = 2u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::DenseWeight;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    for (uint32_t i = 0u; i < 7u; ++i) {
        s.stage[i] = StageDirective{common_op::MatrixSum, StageShape::Uniform,
                                    StageDependency::TileLocal,
                                    (uint8_t)DType::F32, KernelParams{}};
    }

    s.stage[0].func = RmsNorm;
    s.stage[0].shape = StageShape::RowReduce;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[0].params = GdnParams(hidden, hidden);
    s.stage[0].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen35_122b::role::GdnNormScale);

    s.stage[1].func = GdnInputProj;
    s.stage[1].dep = StageDependency::FullBarrier;
    s.stage[1].params = GdnParams(hidden, projected);
    s.stage[1].params.gemm.split_k = tapid::PackDenseWeightRoles(
        qwen35_122b::role::GdnInputQkvz, qwen35_122b::role::GdnInputBa);

    s.stage[2].func = GdnConvSiLU;
    s.stage[2].dep = StageDependency::FullBarrier;
    s.stage[2].params = GdnParams(projected, projected);
    s.stage[2].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen35_122b::role::GdnConv);

    s.stage[3].func = GdnScanPrep;
    s.stage[3].dep = StageDependency::FullBarrier;
    s.stage[3].params = GdnParams(projected, prepared);
    s.stage[3].params.gemm.split_k = tapid::PackDenseWeightRoles(
        qwen35_122b::role::GdnALog, qwen35_122b::role::GdnDtBias);

    s.stage[4].func = GdnScan;
    s.stage[4].shape = StageShape::Sequence;
    s.stage[4].dep = StageDependency::FullBarrier;
    s.stage[4].params = GdnParams(prepared, 2u * value);

    s.stage[5].func = GdnGateNorm;
    s.stage[5].shape = StageShape::RowReduce;
    s.stage[5].dep = StageDependency::RowStripe;
    s.stage[5].params = GdnParams(2u * value, value);
    s.stage[5].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen35_122b::role::GdnGateNorm);

    s.stage[6].func = OutProjAccum;
    s.stage[6].dep = StageDependency::RowStripe;
    s.stage[6].params = GdnParams(value, hidden);
    s.stage[6].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen35_122b::role::GdnOut);
    return s;
}

constexpr SOP MakeFaMixerSop()
{
    constexpr uint32_t hidden = qwen35_122b::kHidden;
    constexpr uint32_t q_dim = kFaDims.nq * kFaDims.hd;
    constexpr uint32_t kv_dim = kFaDims.nkv * kFaDims.hd;
    constexpr uint32_t packed_qkv = 2u * q_dim + 2u * kv_dim;

    SOP s{};
    s.n_stages = 5u;
    s.n_pingpong = 2u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::DenseWeight;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    for (uint32_t i = 0u; i < 5u; ++i) {
        s.stage[i] = StageDirective{common_op::MatrixSum, StageShape::Uniform,
                                    StageDependency::TileLocal,
                                    (uint8_t)DType::F32, KernelParams{}};
    }

    s.stage[0].func = RmsNorm;
    s.stage[0].shape = StageShape::RowReduce;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[0].params = FaParams(hidden, hidden);
    s.stage[0].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen35_122b::role::NormScale);

    s.stage[1].func = QkvProj;
    s.stage[1].dep = StageDependency::FullBarrier;
    s.stage[1].params = FaParams(hidden, packed_qkv);
    s.stage[1].params.gemm.split_k = tapid::PackDenseWeightRoles(
        qwen35_122b::role::AttnQ, qwen35_122b::role::AttnK,
        qwen35_122b::role::AttnV);

    s.stage[2].func = QkNormRope;
    s.stage[2].shape = StageShape::RowReduce;
    s.stage[2].dep = StageDependency::FullBarrier;
    s.stage[2].params = FaParams(packed_qkv, packed_qkv);
    s.stage[2].params.gemm.split_k = tapid::PackDenseWeightRoles(
        qwen35_122b::role::AttnQNorm, qwen35_122b::role::AttnKNorm);

    s.stage[3].func = FullAttnPrefill;
    s.stage[3].dep = qwen35_122b::mixer::fa_e2e::kFullAttnOutputDependency;
    s.stage[3].params = FaParams(packed_qkv, q_dim);

    s.stage[4].func = FaOutProjAccum;
    s.stage[4].dep = StageDependency::RowStripe;
    s.stage[4].params = FaParams(q_dim, hidden);
    s.stage[4].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen35_122b::role::AttnO);
    return s;
}

constexpr SOP MakeFinalNormSop()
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
    s.stage[0] = StageDirective{
        RmsNorm, StageShape::RowReduce, StageDependency::RowStripe,
        (uint8_t)DType::F32, KernelParams{GemmParams{0u,
            qwen35_122b::kHidden, qwen35_122b::kHidden, 0u}}};
    s.stage[0].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen35_122b::role::GdnNormScale);
    return s;
}

constexpr SOP kGdnMixerSop = MakeGdnMixerSop();
// Generic prefix endpoints expose actual native intermediate values for
// arithmetic diagnosis. They never inject reference activations into a run.
constexpr SOP MakeGdnPrefix(uint32_t count)
{
    SOP s = MakeGdnMixerSop();
    s.n_stages = count;
    s.n_pingpong = count == 1u ? 0u : (count == 2u ? 1u : 2u);
    return s;
}
constexpr SOP kGdnProbe1 = MakeGdnPrefix(1u);
constexpr SOP kGdnProbe2 = MakeGdnPrefix(2u);
constexpr SOP kGdnProbe3 = MakeGdnPrefix(3u);
constexpr SOP kGdnProbe4 = MakeGdnPrefix(4u);
constexpr SOP kGdnProbe5 = MakeGdnPrefix(5u);
constexpr SOP kGdnProbe6 = MakeGdnPrefix(6u);
constexpr SOP kFaMixerSop = MakeFaMixerSop();
constexpr SOP MakeFaPrefix(uint32_t count) {
    SOP s=MakeFaMixerSop();s.n_stages=count;
    s.n_pingpong=count==1u?0u:(count==2u?1u:2u);
    return s;
}
constexpr SOP kFaProbe1=MakeFaPrefix(1u),kFaProbe2=MakeFaPrefix(2u),
              kFaProbe3=MakeFaPrefix(3u),kFaProbe4=MakeFaPrefix(4u);
constexpr SOP kFinalNormSop = MakeFinalNormSop();
constexpr uint32_t kGdnProjectedWidth =
    2u * kGdnDims.nk * kGdnDims.dk + 2u * kGdnDims.nv * kGdnDims.dv +
    2u * kGdnDims.nv + 4u;
static_assert(kGdnProjectedWidth == qwen35_122b::kGdnScratchWidth,
              "Qwen3.5 GDN SOP scratch width must match its model contract");
static_assert(kGdnMixerSop.n_stages == 7u && kFaMixerSop.n_stages == 5u,
              "Qwen3.5 mixer SOP stage counts are part of the model contract");

}  // namespace

REGISTER_SOP(qwen35_122b_gdn_mixer, qwen35_122b::node::GdnMixer,
             kGdnMixerSop);
REGISTER_SOP_TILING(qwen35_122b_gdn_mixer_tiling,
                    qwen35_122b::node::GdnMixer,
                    qwen27b_sopdev::D1Tiling,
                    qwen27b_sopdev::GdnInputTiling,
                    qwen27b_sopdev::GdnConvTiling,
                    qwen27b_sopdev::GdnScanPrepTiling,
                    qwen27b_sopdev::GdnScanTiling,
                    qwen27b_sopdev::GdnGateNormTiling,
                    qwen27b_sopdev::OutProjTiling);
REGISTER_SOP(qwen35_122b_fa_mixer, qwen35_122b::node::FullMixer,
             kFaMixerSop);
REGISTER_SOP_TILING(qwen35_122b_fa_mixer_tiling,
                    qwen35_122b::node::FullMixer,
                    qwen27b_sopdev::D1Tiling,
                    qwen27b_sopdev::QkvTiling,
                    qwen27b_sopdev::QkNormTiling,
                    qwen27b_sopdev::D1Tiling,
                    qwen27b_sopdev::FaOutTiling);
REGISTER_SOP(qwen35_122b_final_norm, qwen35_122b::node::FinalNorm,
             kFinalNormSop);
REGISTER_SOP_TILING(qwen35_122b_final_norm_tiling,
                    qwen35_122b::node::FinalNorm,
                    qwen27b_sopdev::D1Tiling);
REGISTER_SOP(qwen35_122b_probe_gdn_1, (BlockClass)88, kGdnProbe1);
REGISTER_SOP_TILING(qwen35_122b_probe_gdn_1_tiling, (BlockClass)88,
    qwen27b_sopdev::D1Tiling);
REGISTER_SOP(qwen35_122b_probe_gdn_2, (BlockClass)89, kGdnProbe2);
REGISTER_SOP_TILING(qwen35_122b_probe_gdn_2_tiling, (BlockClass)89,
    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GdnInputTiling);
REGISTER_SOP(qwen35_122b_probe_gdn_3, (BlockClass)90, kGdnProbe3);
REGISTER_SOP_TILING(qwen35_122b_probe_gdn_3_tiling, (BlockClass)90,
    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GdnInputTiling, qwen27b_sopdev::GdnConvTiling);
REGISTER_SOP(qwen35_122b_probe_gdn_4, (BlockClass)91, kGdnProbe4);
REGISTER_SOP_TILING(qwen35_122b_probe_gdn_4_tiling, (BlockClass)91,
    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GdnInputTiling, qwen27b_sopdev::GdnConvTiling, qwen27b_sopdev::GdnScanPrepTiling);
REGISTER_SOP(qwen35_122b_probe_gdn_5, (BlockClass)92, kGdnProbe5);
REGISTER_SOP_TILING(qwen35_122b_probe_gdn_5_tiling, (BlockClass)92,
    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GdnInputTiling, qwen27b_sopdev::GdnConvTiling, qwen27b_sopdev::GdnScanPrepTiling, qwen27b_sopdev::GdnScanTiling);
REGISTER_SOP(qwen35_122b_probe_gdn_6, (BlockClass)93, kGdnProbe6);
REGISTER_SOP_TILING(qwen35_122b_probe_gdn_6_tiling, (BlockClass)93,
    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GdnInputTiling, qwen27b_sopdev::GdnConvTiling, qwen27b_sopdev::GdnScanPrepTiling, qwen27b_sopdev::GdnScanTiling, qwen27b_sopdev::GdnGateNormTiling);
REGISTER_SOP(qwen35_122b_probe_fa_1,(BlockClass)94,kFaProbe1);
REGISTER_SOP_TILING(qwen35_122b_probe_fa_1_tiling,(BlockClass)94,qwen27b_sopdev::D1Tiling);
REGISTER_SOP(qwen35_122b_probe_fa_2,(BlockClass)95,kFaProbe2);
REGISTER_SOP_TILING(qwen35_122b_probe_fa_2_tiling,(BlockClass)95,qwen27b_sopdev::D1Tiling,qwen27b_sopdev::QkvTiling);
REGISTER_SOP(qwen35_122b_probe_fa_3,(BlockClass)96,kFaProbe3);
REGISTER_SOP_TILING(qwen35_122b_probe_fa_3_tiling,(BlockClass)96,qwen27b_sopdev::D1Tiling,qwen27b_sopdev::QkvTiling,qwen27b_sopdev::QkNormTiling);
REGISTER_SOP(qwen35_122b_probe_fa_4,(BlockClass)97,kFaProbe4);
REGISTER_SOP_TILING(qwen35_122b_probe_fa_4_tiling,(BlockClass)97,qwen27b_sopdev::D1Tiling,qwen27b_sopdev::QkvTiling,qwen27b_sopdev::QkNormTiling,qwen27b_sopdev::D1Tiling);
