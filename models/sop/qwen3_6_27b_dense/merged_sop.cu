// Merged mixer+MLP SOPs (ws-sopmerge; measurement-only, default OFF).
//
// qwen27b_gdn_mlp = the 7 GDN stages + the 3 dense-MLP stages as ONE 10-stage
//   SOP (a LinearMixer-class node). The MLP DownAccum residual is the GDN
//   out_proj output (stage 6), NOT the SOP source.
// qwen27b_fa_mlp  = the 5 FA stages + the 3 dense-MLP stages as ONE 8-stage SOP
//   (a FullMixer-class node). The MLP DownAccum residual is the FA out_proj
//   output (stage 4).
//
// The stage directives are copied verbatim from gdn_sop.cu / fa_sop.cu /
// mlp_sop.cu, so arithmetic (k order, role resolution, dependency modes) is
// identical; the only new thing is SOP::residual_src_stage[s] on the MLP
// DownAccum stage, which the interval colouring turns into res_slot[s] =
// output of the mixer's out_proj stage.

#include "models/workerop/common/op_ids.cuh"
#include "tapid/sop.cuh"
#include "tapid/weights.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/workerop/qwen3_6_27b_dense/gdn_prefill_e2e.cuh"
#include "models/workerop/qwen3_6_27b_dense/fa_prefill_e2e.cuh"

#include "merged_sop.cuh"
#include "qwen_tiling.cuh"

// The merged SOPs need 10 stages (kMaxStagesPerNode >= 10). They do NOT need a
// larger reserved set than the shipped 7-stage GDN SOP: the interval colouring
// reuses the free source slot for the MLP half's ping-pong, so they still colour
// to M_MAX = 4 (source + 2 scratch + sink). The only compile-time gate is the
// stage cap; without it this TU registers nothing and the shipped per-half
// program is unchanged.
#if defined(TAPID_MAX_STAGES_PER_NODE) && TAPID_MAX_STAGES_PER_NODE >= 10

namespace {

using qwen27b::op::FaOutProjAccum;
using qwen27b::op::FullAttnPrefill;
using qwen27b::op::GdnConvSiLU;
using qwen27b::op::GdnGateNorm;
using qwen27b::op::GdnInputProj;
using qwen27b::op::GdnScan;
using qwen27b::op::GdnScanPrep;
using qwen27b::op::QkNormRope;
using qwen27b::op::QkvProj;
using qwen27b::op::RmsNorm;
using qwen27b::op::OutProjAccum;

constexpr KernelParams GdnParamsFor(
    uint32_t k, uint32_t n, qwen27b::gdn_e2e::Dims dims)
{
    return KernelParams{GemmParams{
        qwen27b::gdn_e2e::EncodeParams(dims), n, k, 0u}};
}

constexpr KernelParams FaParamsFor(
    uint32_t k, uint32_t n, qwen27b::fa_e2e::Dims dims)
{
    return KernelParams{GemmParams{
        qwen27b::fa_e2e::EncodeParams(dims), n, k, 0u}};
}

// GDN+MLP: 7 GDN stages (0..6) + MLP rmsnorm/gate/down (7..9). The MLP residual
// (stage 9, DownAccum) is the GDN out_proj output (stage 6).
constexpr SOP MakeGdnMlpSop(qwen27b::gdn_e2e::Dims dims, DType dtype)
{
    const uint32_t hidden = qwen27b::kHidden;
    const uint32_t qkv = 2u * dims.nk * dims.dk + dims.nv * dims.dv;
    const uint32_t value = dims.nv * dims.dv;
    const uint32_t data_projection = qkv + value + 2u * dims.nv;
    const uint32_t projected = data_projection + 4u;
    const uint32_t prepared = data_projection + 4u;

    SOP s{};
    s.n_stages = 10u;
    s.n_pingpong = 2u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::DenseWeight;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    for (uint32_t i = 0u; i < 10u; ++i) {
        s.stage[i] = StageDirective{common_op::MatrixSum, StageShape::Uniform,
                                    StageDependency::TileLocal, 0u,
                                    KernelParams{}};
    }
    for (uint32_t i = 0u; i < 10u; i++) s.stage[i].dtype_code = (uint8_t)dtype;

    // ---- GDN half (stages 0..6), verbatim from MakeGdnSop ----
    s.stage[0].func = RmsNorm;
    s.stage[0].shape = StageShape::RowReduce;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[0].params = GdnParamsFor(hidden, hidden, dims);
    s.stage[0].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen27b::role::GdnNormScale);

    s.stage[1].func = GdnInputProj;
    s.stage[1].shape = StageShape::Uniform;
    s.stage[1].dep = StageDependency::FullBarrier;
    s.stage[1].params = GdnParamsFor(hidden, projected, dims);
    s.stage[1].params.gemm.split_k = tapid::PackDenseWeightRoles(
        qwen27b::role::GdnInputQkvz, qwen27b::role::GdnInputBa);

    s.stage[2].func = GdnConvSiLU;
    s.stage[2].shape = StageShape::Uniform;
    s.stage[2].dep = StageDependency::FullBarrier;
    s.stage[2].params = GdnParamsFor(projected, projected, dims);
    s.stage[2].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen27b::role::GdnConv);

    s.stage[3].func = GdnScanPrep;
    s.stage[3].shape = StageShape::Uniform;
    s.stage[3].dep = StageDependency::FullBarrier;
    s.stage[3].params = GdnParamsFor(projected, prepared, dims);
    s.stage[3].params.gemm.split_k = tapid::PackDenseWeightRoles(
        qwen27b::role::GdnALog, qwen27b::role::GdnDtBias);

    s.stage[4].func = GdnScan;
    s.stage[4].shape = StageShape::Sequence;
    s.stage[4].dep = StageDependency::FullBarrier;
    s.stage[4].params = GdnParamsFor(prepared, 2u * value, dims);

    s.stage[5].func = GdnGateNorm;
    s.stage[5].shape = StageShape::RowReduce;
    s.stage[5].dep = StageDependency::RowStripe;
    s.stage[5].params = GdnParamsFor(2u * value, value, dims);
    s.stage[5].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen27b::role::GdnGateNorm);

    s.stage[6].func = OutProjAccum;
    s.stage[6].shape = StageShape::Uniform;
    s.stage[6].dep = StageDependency::RowStripe;
    s.stage[6].params = GdnParamsFor(value, hidden, dims);
    s.stage[6].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen27b::role::GdnOut);

    // ---- MLP half (stages 7..9), verbatim from MakeMlpSop ----
    s.stage[7].func = RmsNorm;
    s.stage[7].shape = StageShape::RowReduce;
    s.stage[7].dep = StageDependency::RowStripe;
    s.stage[7].params = KernelParams{GemmParams{
        0u, hidden, hidden,
        tapid::PackDenseWeightRoles(qwen27b::role::MlpNormScale)}};

    s.stage[8].func = common_op::GateUpSwiGLU;
    s.stage[8].shape = StageShape::Uniform;
    s.stage[8].dep = StageDependency::RowStripe;
    s.stage[8].params = KernelParams{GemmParams{
        0u, qwen27b::kIntermediate, hidden,
        tapid::PackDenseWeightRoles(qwen27b::role::MlpGate, qwen27b::role::MlpUp)}};

    s.stage[9].func = qwen27b::op::DownAccum;
    s.stage[9].shape = StageShape::Uniform;
    s.stage[9].dep = StageDependency::RowStripe;
    s.stage[9].params = KernelParams{GemmParams{
        0u, hidden, qwen27b::kIntermediate,
        tapid::PackDenseWeightRoles(qwen27b::role::MlpDown)}};
    s.residual_src_stage[9] = 6u;   // MLP residual = GDN out_proj output

    return s;
}

// FA+MLP: 5 FA stages (0..4) + MLP rmsnorm/gate/down (5..7). The MLP residual
// (stage 7, DownAccum) is the FA out_proj output (stage 4).
constexpr SOP MakeFaMlpSop(qwen27b::fa_e2e::Dims dims, DType dtype)
{
    const uint32_t hidden = qwen27b::kHidden;
    const uint32_t q_dim  = dims.nq * dims.hd;
    const uint32_t gate_dim = q_dim;
    const uint32_t k_dim  = dims.nkv * dims.hd;
    const uint32_t v_dim  = k_dim;
    const uint32_t packed_qkv = q_dim + gate_dim + k_dim + v_dim;

    SOP s{};
    s.n_stages = 8u;
    s.n_pingpong = 2u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::DenseWeight;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    for (uint32_t i = 0u; i < 8u; ++i) {
        s.stage[i] = StageDirective{common_op::MatrixSum, StageShape::Uniform,
                                    StageDependency::TileLocal, 0u,
                                    KernelParams{}};
    }
    for (uint32_t i = 0u; i < 8u; i++) s.stage[i].dtype_code = (uint8_t)dtype;

    // ---- FA half (stages 0..4), verbatim from MakeFaSop ----
    s.stage[0].func = RmsNorm;
    s.stage[0].shape = StageShape::RowReduce;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[0].params = FaParamsFor(hidden, hidden, dims);
    s.stage[0].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen27b::role::NormScale);

    s.stage[1].func = QkvProj;
    s.stage[1].shape = StageShape::Uniform;
    s.stage[1].dep = StageDependency::FullBarrier;
    s.stage[1].params = FaParamsFor(hidden, packed_qkv, dims);
    s.stage[1].params.gemm.split_k = tapid::PackDenseWeightRoles(
        qwen27b::role::AttnQ, qwen27b::role::AttnK, qwen27b::role::AttnV);

    s.stage[2].func = QkNormRope;
    s.stage[2].shape = StageShape::RowReduce;
    s.stage[2].dep = StageDependency::FullBarrier;
    s.stage[2].params = FaParamsFor(packed_qkv, packed_qkv, dims);
    s.stage[2].params.gemm.split_k = tapid::PackDenseWeightRoles(
        qwen27b::role::AttnQNorm, qwen27b::role::AttnKNorm);

    s.stage[3].func = FullAttnPrefill;
    s.stage[3].shape = StageShape::Uniform;
    s.stage[3].dep = qwen27b::fa_e2e::kFullAttnOutputDependency;
    s.stage[3].params = FaParamsFor(packed_qkv, q_dim, dims);

    s.stage[4].func = FaOutProjAccum;
    s.stage[4].shape = StageShape::Uniform;
    s.stage[4].dep = StageDependency::RowStripe;
    s.stage[4].params = FaParamsFor(q_dim, hidden, dims);
    s.stage[4].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen27b::role::AttnO);

    // ---- MLP half (stages 5..7), verbatim from MakeMlpSop ----
    s.stage[5].func = RmsNorm;
    s.stage[5].shape = StageShape::RowReduce;
    s.stage[5].dep = StageDependency::RowStripe;
    s.stage[5].params = KernelParams{GemmParams{
        0u, hidden, hidden,
        tapid::PackDenseWeightRoles(qwen27b::role::MlpNormScale)}};

    s.stage[6].func = common_op::GateUpSwiGLU;
    s.stage[6].shape = StageShape::Uniform;
    s.stage[6].dep = StageDependency::RowStripe;
    s.stage[6].params = KernelParams{GemmParams{
        0u, qwen27b::kIntermediate, hidden,
        tapid::PackDenseWeightRoles(qwen27b::role::MlpGate, qwen27b::role::MlpUp)}};

    s.stage[7].func = qwen27b::op::DownAccum;
    s.stage[7].shape = StageShape::Uniform;
    s.stage[7].dep = StageDependency::RowStripe;
    s.stage[7].params = KernelParams{GemmParams{
        0u, hidden, qwen27b::kIntermediate,
        tapid::PackDenseWeightRoles(qwen27b::role::MlpDown)}};
    s.residual_src_stage[7] = 4u;   // MLP residual = FA out_proj output

    return s;
}

constexpr qwen27b::gdn_e2e::Dims kGdnProductionDims{
    qwen27b::kLinKeyHeads,
    qwen27b::kLinKeyHeadDim,
    qwen27b::kLinValueHeads,
    qwen27b::kLinValueHeadDim,
};
constexpr qwen27b::fa_e2e::Dims kFaProductionDims{
    qwen27b::kNumQHeads, qwen27b::kNumKVHeads, qwen27b::kHeadDim};

constexpr SOP GDN_MLP_SOP = MakeGdnMlpSop(kGdnProductionDims, DType::F32);
constexpr SOP FA_MLP_SOP = MakeFaMlpSop(kFaProductionDims, DType::F32);

static_assert(GDN_MLP_SOP.n_stages <= tapid::capacity::kMaxStagesPerNode,
              "merged GDN+MLP SOP outgrew kMaxStagesPerNode");
static_assert(FA_MLP_SOP.n_stages <= tapid::capacity::kMaxStagesPerNode,
              "merged FA+MLP SOP outgrew kMaxStagesPerNode");
// Exactly one intermediate residual source per merged SOP (the MLP DownAccum).
static_assert(GDN_MLP_SOP.residual_src_stage[9] == 6u,
              "GDN+MLP DownAccum residual must be stage 6");
static_assert(FA_MLP_SOP.residual_src_stage[7] == 4u,
              "FA+MLP DownAccum residual must be stage 4");

}  // namespace

REGISTER_SOP(qwen27b_gdn_mlp, qwen27b_sopdev::kGdnMlpNodeKind, GDN_MLP_SOP);
REGISTER_SOP(qwen27b_fa_mlp, qwen27b_sopdev::kFaMlpNodeKind, FA_MLP_SOP);

// Tiling: the 7 GDN stages + the 3 MLP stages, and the 5 FA stages + the 3 MLP
// stages — the same per-stage policies as the per-half registrations.
REGISTER_SOP_TILING(qwen27b_gdn_mlp_tiling, qwen27b_sopdev::kGdnMlpNodeKind,
                    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GdnInputTiling,
                    qwen27b_sopdev::GdnConvTiling, qwen27b_sopdev::GdnScanPrepTiling,
                    qwen27b_sopdev::GdnScanTiling, qwen27b_sopdev::GdnGateNormTiling,
                    qwen27b_sopdev::OutProjTiling,
                    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GateUpTiling,
                    qwen27b_sopdev::DownTiling);
REGISTER_SOP_TILING(qwen27b_fa_mlp_tiling, qwen27b_sopdev::kFaMlpNodeKind,
                    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::QkvTiling,
                    qwen27b_sopdev::QkNormTiling, qwen27b_sopdev::D1Tiling,
                    qwen27b_sopdev::FaOutTiling,
                    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GateUpTiling,
                    qwen27b_sopdev::DownTiling);

#endif  // TAPID_MAX_STAGES_PER_NODE >= 10
