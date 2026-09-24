// Qwen3.6-27B dense MLP vertical slice:
//   RmsNorm(x) -> GateUpSwiGLU(Wg, Wu) -> DownAccum(Wd, residual=x)

#include "models/workerop/common/op_ids.cuh"
#include "mlp_sop.cuh"
#include "qwen_tiling.cuh"
#include "tapid/weights.cuh"

namespace {

constexpr uint32_t kGateTestM = 8u;
constexpr uint32_t kGateTestDModel = 16u;
constexpr uint32_t kGateTestDFfn = 32u;
constexpr uint32_t kGdnE2eM = 257u;
constexpr uint32_t kGdnE2eDModel = 128u;
constexpr uint32_t kGdnE2eDFfn = 256u;

constexpr SOP MakeMlpSop(uint32_t rows, uint32_t d_model, uint32_t d_ffn, DType dtype)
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
    for (uint32_t i = 0u; i < 3u; ++i) {
        s.stage[i] = StageDirective{common_op::MatrixSum, StageShape::Uniform,
                                    StageDependency::TileLocal, 0u,
                                    KernelParams{}};
    }
    for (uint32_t i = 0u; i < 3u; i++) s.stage[i].dtype_code = (uint8_t)dtype;

    // The upstream qwen27b RMSNorm descriptor is Identity. Encode M and the
    // full hidden width in GemmParams, as the upstream GDN SOP does. The body
    // owns epsilon=1e-6. The named weights view carries the role in the final
    // union word without corrupting tile_k.
    s.stage[0].func = qwen27b::op::RmsNorm;
    s.stage[0].shape = StageShape::RowReduce;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[0].params = KernelParams{GemmParams{
        rows, d_model, d_model,
        tapid::PackDenseWeightRoles(qwen27b::role::MlpNormScale)}};

    s.stage[1].func = common_op::GateUpSwiGLU;
    s.stage[1].shape = StageShape::Uniform;
    s.stage[1].dep = StageDependency::RowStripe;
    s.stage[1].params = KernelParams{GemmParams{
        rows, d_ffn, d_model,
        tapid::PackDenseWeightRoles(qwen27b::role::MlpGate, qwen27b::role::MlpUp)}};

    // DownAccum declares two inputs: the previous scratch in(0) and the
    // original SOP source in(1), which supplies the residual.
    s.stage[2].func = qwen27b::op::DownAccum;
    s.stage[2].shape = StageShape::Uniform;
    s.stage[2].dep = StageDependency::RowStripe;
    s.stage[2].params = KernelParams{GemmParams{
        rows, d_model, d_ffn,
        tapid::PackDenseWeightRoles(qwen27b::role::MlpDown)}};

    return s;
}

constexpr SOP QWEN27B_MLP_SOP =
    MakeMlpSop(0u, qwen27b::kHidden, qwen27b::kIntermediate, DType::F32);
constexpr SOP QWEN27B_MLP_TP2_SOP =
    MakeMlpSop(0u, qwen27b::kHidden, qwen27b::kIntermediate / 2u, DType::F32);
constexpr SOP QWEN27B_MLP_TP4_SOP =
    MakeMlpSop(0u, qwen27b::kHidden, qwen27b::kIntermediate / 4u, DType::F32);
constexpr SOP QWEN27B_MLP_BF16_SOP =
    MakeMlpSop(0u, qwen27b::kHidden, qwen27b::kIntermediate, DType::BF16);
constexpr SOP QWEN27B_MLP_GDN_E2E_SOP =
    MakeMlpSop(kGdnE2eM, kGdnE2eDModel, kGdnE2eDFfn, DType::F32);
constexpr SOP QWEN27B_MLP_GDN_E2E_BF16_SOP =
    MakeMlpSop(kGdnE2eM, kGdnE2eDModel, kGdnE2eDFfn, DType::BF16);
constexpr SOP QWEN27B_MLP_GATE_TEST_SOP =
    MakeMlpSop(kGateTestM, kGateTestDModel, kGateTestDFfn, DType::F32);

static_assert(QWEN27B_MLP_SOP.n_stages <= tapid::capacity::kMaxStagesPerNode,
              "MLP SOP outgrew tapid::capacity::kMaxStagesPerNode");

}  // namespace

REGISTER_SOP(qwen27b_mlp, qwen27b_sopdev::kMlpNodeKind, QWEN27B_MLP_SOP);
REGISTER_SOP(qwen27b_mlp_tp2, qwen27b_sopdev::kMlpTp2NodeKind,
             QWEN27B_MLP_TP2_SOP);
REGISTER_SOP_VARIANT(qwen27b_mlp_tp2_variant, qwen27b_sopdev::kMlpNodeKind,
                     2, qwen27b_sopdev::kMlpTp2NodeKind);
REGISTER_SOP(qwen27b_mlp_tp4, qwen27b_sopdev::kMlpTp4NodeKind,
             QWEN27B_MLP_TP4_SOP);
REGISTER_SOP_VARIANT(qwen27b_mlp_tp4_variant, qwen27b_sopdev::kMlpNodeKind,
                     4, qwen27b_sopdev::kMlpTp4NodeKind);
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
REGISTER_SOP_TILING(qwen27b_mlp_tiling, qwen27b_sopdev::kMlpNodeKind,
                    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GateUpTiling,
                    qwen27b_sopdev::DownTiling);
REGISTER_SOP_TILING(qwen27b_mlp_tp2_tiling, qwen27b_sopdev::kMlpTp2NodeKind,
                    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GateUpTiling,
                    qwen27b_sopdev::DownTiling);
REGISTER_SOP_TILING(qwen27b_mlp_tp4_tiling, qwen27b_sopdev::kMlpTp4NodeKind,
                    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GateUpTiling,
                    qwen27b_sopdev::DownTiling);
REGISTER_SOP_TILING(qwen27b_mlp_bf16_tiling, qwen27b_sopdev::kMlpBf16NodeKind,
                    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GateUpTiling,
                    qwen27b_sopdev::DownTiling);
REGISTER_SOP_TILING(qwen27b_mlp_gdn_e2e_tiling,
                    qwen27b_sopdev::kMlpGdnE2eNodeKind,
                    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GateUpTiling,
                    qwen27b_sopdev::DownTiling);
REGISTER_SOP_TILING(qwen27b_mlp_gdn_e2e_bf16_tiling,
                    qwen27b_sopdev::kMlpGdnE2eBf16NodeKind,
                    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GateUpTiling,
                    qwen27b_sopdev::DownTiling);
REGISTER_SOP_TILING(qwen27b_mlp_gate_test_tiling,
                    qwen27b_sopdev::kMlpGateTestNodeKind,
                    qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GateUpTiling,
                    qwen27b_sopdev::DownTiling);
