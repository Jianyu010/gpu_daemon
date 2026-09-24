// FA FullMixer SOP: 4 production WorkerOP stages plus a reduced-width numerical
// acceptance registration that reuses those same op ids.

#include "models/workerop/common/op_ids.cuh"
#include "tapid/sop.cuh"
#include "tapid/weights.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/workerop/qwen3_6_27b_dense/fa_prefill_e2e.cuh"

#include "fa_sop.cuh"
#include "qwen_tiling.cuh"

namespace {

using qwen27b::op::FaOutProjAccum;
using qwen27b::op::FullAttnPrefill;
using qwen27b::op::QkNormRope;
using qwen27b::op::QkvProj;
using qwen27b::op::RmsNorm;

constexpr KernelParams GemmParamsFor(uint32_t k, uint32_t n, qwen27b::fa_e2e::Dims dims)
{
    return KernelParams{GemmParams{
        qwen27b::fa_e2e::EncodeParams(dims), n, k, 0u}};
}

constexpr SOP MakeFaSop(uint32_t hidden, qwen27b::fa_e2e::Dims dims, DType dtype)
{
    const uint32_t q_dim  = dims.nq * dims.hd;
    const uint32_t gate_dim = q_dim;
    const uint32_t k_dim  = dims.nkv * dims.hd;
    const uint32_t v_dim  = k_dim;
    const uint32_t packed_qkv = q_dim + gate_dim + k_dim + v_dim;

    SOP s{};
    s.n_stages   = 5u;
    s.n_pingpong = 2u;
    s.n_pinned   = 0u;
    s.fetch      = FetchRule::Single;
    s.fanout     = FanoutRule::SingleSink;
    s.weight_src = WeightSource::DenseWeight;
    s.handler    = JobHandlerMode::WORKER;
    s.out_pc     = OutputPcPolicy::DefaultNext;
    for (uint32_t i = 0u; i < 5u; ++i) {
        s.stage[i] = StageDirective{common_op::MatrixSum, StageShape::Uniform,
                                    StageDependency::TileLocal, 0u,
                                    KernelParams{}};
    }
    for (uint32_t i = 0u; i < 5u; i++) s.stage[i].dtype_code = (uint8_t)dtype;

    // Input RMSNorm. Every stage resolves its own layer-scoped DenseWeight roles.
    s.stage[0].func      = RmsNorm;
    s.stage[0].shape = StageShape::RowReduce;
    s.stage[0].dep       = StageDependency::RowStripe;
    s.stage[0].params    = GemmParamsFor(hidden, hidden, dims);
    s.stage[0].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen27b::role::NormScale);

    // FullBarrier: stage2 (QkNormRope) writes scratch[0], reusing the buffer
    // stage1 just read. RowStripe would only gate stage2's own row stripe, so
    // stage2 could overwrite rows stage1 has not read yet — a scratch-ring race.
    s.stage[1].func      = QkvProj;
    s.stage[1].shape = StageShape::Uniform;
    s.stage[1].dep       = StageDependency::FullBarrier;
    s.stage[1].params    = GemmParamsFor(hidden, packed_qkv, dims);
    s.stage[1].params.gemm.split_k = tapid::PackDenseWeightRoles(
        qwen27b::role::AttnQ, qwen27b::role::AttnK, qwen27b::role::AttnV);

    // FullBarrier for two reasons: (a) stage3 writes scratch[1], reusing the
    // buffer stage2 just read; (b) causal attention reads K/V from rows 0..i.
    s.stage[2].func      = QkNormRope;
    s.stage[2].shape = StageShape::RowReduce;
    s.stage[2].dep       = StageDependency::FullBarrier;
    s.stage[2].params    = GemmParamsFor(packed_qkv, packed_qkv, dims);
    s.stage[2].params.gemm.split_k = tapid::PackDenseWeightRoles(
        qwen27b::role::AttnQNorm, qwen27b::role::AttnKNorm);

    s.stage[3].func      = FullAttnPrefill;
    s.stage[3].shape = StageShape::Uniform;
    // The scheduled 128-row completion group matches OutProj. The body keeps
    // its 16-row register footprint by processing eight chunks inside the CTA.
    s.stage[3].dep       = qwen27b::fa_e2e::kFullAttnOutputDependency;
    s.stage[3].params    = GemmParamsFor(packed_qkv, q_dim, dims);

    s.stage[4].func      = FaOutProjAccum;
    s.stage[4].shape = StageShape::Uniform;
    s.stage[4].dep       = StageDependency::RowStripe;
    s.stage[4].params    = GemmParamsFor(q_dim, hidden, dims);
    s.stage[4].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen27b::role::AttnO);
    return s;
}

constexpr qwen27b::fa_e2e::Dims kProductionDims{
    qwen27b::kNumQHeads, qwen27b::kNumKVHeads, qwen27b::kHeadDim};

constexpr SOP FA_SOP = MakeFaSop(qwen27b::kHidden, kProductionDims, DType::F32);
constexpr qwen27b::fa_e2e::Dims kTp2Dims{
    qwen27b::kNumQHeads / 2u, qwen27b::kNumKVHeads / 2u,
    qwen27b::kHeadDim};
constexpr SOP FA_TP2_SOP = MakeFaSop(qwen27b::kHidden, kTp2Dims, DType::F32);
constexpr qwen27b::fa_e2e::Dims kTp4Dims{
    qwen27b::kNumQHeads / 4u, qwen27b::kNumKVHeads / 4u,
    qwen27b::kHeadDim};
constexpr SOP FA_TP4_SOP = MakeFaSop(qwen27b::kHidden, kTp4Dims, DType::F32);
constexpr SOP FA_BF16_SOP = MakeFaSop(qwen27b::kHidden, kProductionDims, DType::BF16);
constexpr SOP FA_E2E_SOP = MakeFaSop(qwen27b::fa_e2e::kHidden,
                                     qwen27b::fa_e2e::kDims, DType::F32);
constexpr SOP FA_E2E_BF16_SOP = MakeFaSop(qwen27b::fa_e2e::kHidden,
                                          qwen27b::fa_e2e::kDims, DType::BF16);

static_assert(FA_SOP.n_stages <= tapid::capacity::kMaxStagesPerNode,
              "FA SOP outgrew tapid::capacity::kMaxStagesPerNode");

}  // namespace

REGISTER_SOP(qwen27b_fa, qwen27b::node::FullMixer, FA_SOP);
REGISTER_SOP(qwen27b_fa_tp2, qwen27b_sopdev::kFaTp2NodeKind, FA_TP2_SOP);
REGISTER_SOP_VARIANT(qwen27b_fa_tp2_variant, qwen27b::node::FullMixer,
                     2, qwen27b_sopdev::kFaTp2NodeKind);
REGISTER_SOP(qwen27b_fa_tp4, qwen27b_sopdev::kFaTp4NodeKind, FA_TP4_SOP);
REGISTER_SOP_VARIANT(qwen27b_fa_tp4_variant, qwen27b::node::FullMixer,
                     4, qwen27b_sopdev::kFaTp4NodeKind);
REGISTER_SOP(qwen27b_fa_bf16, qwen27b_sopdev::kFaBf16NodeKind, FA_BF16_SOP);
REGISTER_SOP(qwen27b_fa_e2e, qwen27b::fa_e2e::kNodeKind, FA_E2E_SOP);
REGISTER_SOP(qwen27b_fa_e2e_bf16,
             qwen27b_sopdev::kFaE2eBf16NodeKind,
             FA_E2E_BF16_SOP);
#define REGISTER_FA_TILING(tag, kind)                                            \
    REGISTER_SOP_TILING(tag, kind,                                               \
        qwen27b_sopdev::D1Tiling, qwen27b_sopdev::QkvTiling,                     \
        qwen27b_sopdev::QkNormTiling, qwen27b_sopdev::D1Tiling,                 \
        qwen27b_sopdev::FaOutTiling)
REGISTER_FA_TILING(qwen27b_fa_tiling, qwen27b::node::FullMixer);
REGISTER_FA_TILING(qwen27b_fa_tp2_tiling, qwen27b_sopdev::kFaTp2NodeKind);
REGISTER_FA_TILING(qwen27b_fa_tp4_tiling, qwen27b_sopdev::kFaTp4NodeKind);
REGISTER_FA_TILING(qwen27b_fa_bf16_tiling, qwen27b_sopdev::kFaBf16NodeKind);
REGISTER_FA_TILING(qwen27b_fa_e2e_tiling, qwen27b::fa_e2e::kNodeKind);
REGISTER_FA_TILING(qwen27b_fa_e2e_bf16_tiling,
                   qwen27b_sopdev::kFaE2eBf16NodeKind);
#undef REGISTER_FA_TILING
