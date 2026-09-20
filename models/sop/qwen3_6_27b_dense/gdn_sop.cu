// GDN LinearMixer SOP: seven production WorkerOP stages plus a reduced-width
// numerical acceptance registration that reuses those same op ids.

#include "models/workerop/common/op_ids.cuh"
#include "tapid/sop.cuh"
#include "tapid/weights.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/workerop/qwen3_6_27b_dense/gdn_prefill_e2e.cuh"

#include "gdn_sop.cuh"
#include "qwen_tiling.cuh"

namespace {

using qwen27b::op::GdnConvSiLU;
using qwen27b::op::GdnGateNorm;
using qwen27b::op::GdnInputProj;
using qwen27b::op::GdnScan;
using qwen27b::op::GdnScanPrep;
using qwen27b::op::OutProjAccum;
using qwen27b::op::RmsNorm;

constexpr KernelParams GemmParamsFor(
    uint32_t k, uint32_t n, qwen27b::gdn_e2e::Dims dims)
{
    return KernelParams{GemmParams{
        qwen27b::gdn_e2e::EncodeParams(dims), n, k, 0u}};
}

__host__ __device__ bool FullRowPlan(
    const tapid::TileStrategyInput& input, tapid::StageTilePlan& out)
{
    out = tapid::PlanRect2D(
        input.rows, input.cols, (uint32_t)ROW_DIM_PER_BLOCK, input.cols);
    return out.job_count != 0u;
}

__host__ __device__ bool FullRowDecode(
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

__host__ __device__ bool SequenceScanPlan(
    const tapid::TileStrategyInput& input, tapid::StageTilePlan& out)
{
    qwen27b::gdn_e2e::Dims dims{};
    if (!qwen27b::gdn_e2e::DecodeParams(
            input.stage->params.extended.metadata, &dims)) return false;
    out = tapid::PlanRect2D(input.rows, input.cols, input.rows, dims.dv);
    return out.job_count != 0u;
}

__host__ __device__ bool SequenceScanDecode(
    const tapid::TileStrategyInput& input,
    const tapid::StageTilePlan& plan,
    uint32_t tile_idx,
    tapid::DecodedTile& out)
{
    qwen27b::gdn_e2e::Dims dims{};
    if (!qwen27b::gdn_e2e::DecodeParams(
            input.stage->params.extended.metadata, &dims)) return false;
    return tapid::DecodeRect2D(
               input.rows, input.cols, input.rows, dims.dv,
               plan, tile_idx, &out) &&
           tapid::ResolveRectDependencies(
               input.previous_plan, input.previous_stage, &out);
}

constexpr SOP MakeGdnSop(
    uint32_t hidden, qwen27b::gdn_e2e::Dims dims, DType dtype)
{
    const uint32_t qkv = 2u * dims.nk * dims.dk + dims.nv * dims.dv;
    const uint32_t value = dims.nv * dims.dv;
    const uint32_t data_projection = qkv + value + 2u * dims.nv;
    const uint32_t projected = data_projection + 4u;
    const uint32_t prepared = data_projection + 4u;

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
                                    StageDependency::TileLocal, 0u,
                                    KernelParams{}};
    }
    for (uint32_t i = 0u; i < 7u; i++) s.stage[i].dtype_code = (uint8_t)dtype;

    s.stage[0].func = RmsNorm;
    s.stage[0].shape = StageShape::RowReduce;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[0].params = GemmParamsFor(hidden, hidden, dims);
    s.stage[0].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen27b::role::GdnNormScale);

    s.stage[1].func = GdnInputProj;
    s.stage[1].shape = StageShape::Uniform;
    s.stage[1].dep = StageDependency::FullBarrier;
    s.stage[1].params = GemmParamsFor(hidden, projected, dims);
    s.stage[1].params.gemm.split_k = tapid::PackDenseWeightRoles(
        qwen27b::role::GdnInputQkvz, qwen27b::role::GdnInputBa);

    s.stage[2].func = GdnConvSiLU;
    s.stage[2].shape = StageShape::Uniform;
    s.stage[2].dep = StageDependency::FullBarrier;
    s.stage[2].params = GemmParamsFor(projected, projected, dims);
    s.stage[2].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen27b::role::GdnConv);

    s.stage[3].func = GdnScanPrep;
    s.stage[3].shape = StageShape::Uniform;
    s.stage[3].dep = StageDependency::FullBarrier;
    s.stage[3].params = GemmParamsFor(projected, prepared, dims);
    s.stage[3].params.gemm.split_k = tapid::PackDenseWeightRoles(
        qwen27b::role::GdnALog, qwen27b::role::GdnDtBias);

    s.stage[4].func = GdnScan;
    s.stage[4].shape = StageShape::Sequence;
    // Row-striped lists are chained by the dynamic graph. The body still
    // carries the exact recurrence state from one chunk to the next.
    s.stage[4].dep = StageDependency::RowStripe;
    s.stage[4].params = GemmParamsFor(prepared, 2u * value, dims);

    s.stage[5].func = GdnGateNorm;
    s.stage[5].shape = StageShape::RowReduce;
    s.stage[5].dep = StageDependency::RowStripe;
    s.stage[5].params = GemmParamsFor(2u * value, value, dims);
    s.stage[5].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen27b::role::GdnGateNorm);

    s.stage[6].func = OutProjAccum;
    s.stage[6].shape = StageShape::Uniform;
    s.stage[6].dep = StageDependency::RowStripe;
    s.stage[6].params = GemmParamsFor(value, hidden, dims);
    s.stage[6].params.gemm.split_k =
        tapid::PackDenseWeightRoles(qwen27b::role::GdnOut);
    return s;
}

constexpr qwen27b::gdn_e2e::Dims kProductionDims{
    qwen27b::kLinKeyHeads,
    qwen27b::kLinKeyHeadDim,
    qwen27b::kLinValueHeads,
    qwen27b::kLinValueHeadDim,
};

constexpr SOP GDN_SOP = MakeGdnSop(qwen27b::kHidden, kProductionDims, DType::F32);
constexpr SOP GDN_BF16_SOP = MakeGdnSop(qwen27b::kHidden, kProductionDims, DType::BF16);
constexpr SOP GDN_E2E_SOP = MakeGdnSop(qwen27b::gdn_e2e::kHidden,
                                       qwen27b::gdn_e2e::kDims, DType::F32);
constexpr SOP GDN_E2E_BF16_SOP = MakeGdnSop(qwen27b::gdn_e2e::kHidden,
                                            qwen27b::gdn_e2e::kDims, DType::BF16);

static_assert(GDN_SOP.n_stages <= tapid::capacity::kMaxStagesPerNode,
              "GDN SOP outgrew tapid::capacity::kMaxStagesPerNode");

}  // namespace

REGISTER_TILE_STRATEGY(qwen27b_gdn_full_row,
                       qwen27b::gdn_e2e::kFullRowDirective,
                       FullRowPlan,
                       FullRowDecode);
REGISTER_TILE_STRATEGY(qwen27b_gdn_sequence_scan,
                       qwen27b::gdn_e2e::kSequenceScanDirective,
                       SequenceScanPlan,
                       SequenceScanDecode);
REGISTER_SOP(qwen27b_gdn, qwen27b::node::LinearMixer, GDN_SOP);
REGISTER_SOP(qwen27b_gdn_bf16, qwen27b_sopdev::kGdnBf16NodeKind, GDN_BF16_SOP);
REGISTER_SOP(qwen27b_gdn_e2e, qwen27b::gdn_e2e::kNodeKind, GDN_E2E_SOP);
REGISTER_SOP(qwen27b_gdn_e2e_bf16,
             qwen27b_sopdev::kGdnE2eBf16NodeKind,
             GDN_E2E_BF16_SOP);
#define REGISTER_GDN_TILING(tag, kind)                                           \
    REGISTER_SOP_TILING(tag, kind,                                               \
        qwen27b_sopdev::D1Tiling, qwen27b_sopdev::GdnInputTiling,                \
        qwen27b_sopdev::GdnConvTiling, qwen27b_sopdev::GdnScanPrepTiling,        \
        qwen27b_sopdev::GdnScanTiling, qwen27b_sopdev::GdnGateNormTiling,         \
        qwen27b_sopdev::OutProjTiling)
REGISTER_GDN_TILING(qwen27b_gdn_tiling, qwen27b::node::LinearMixer);
REGISTER_GDN_TILING(qwen27b_gdn_bf16_tiling, qwen27b_sopdev::kGdnBf16NodeKind);
REGISTER_GDN_TILING(qwen27b_gdn_e2e_tiling, qwen27b::gdn_e2e::kNodeKind);
REGISTER_GDN_TILING(qwen27b_gdn_e2e_bf16_tiling,
                    qwen27b_sopdev::kGdnE2eBf16NodeKind);
#undef REGISTER_GDN_TILING
