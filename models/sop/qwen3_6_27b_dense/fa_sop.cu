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

// QkNormRope needs the whole row (per-head RMSNorm over full head_dim).
__host__ __device__ bool FullRowPlan(
    const tapid::TileStrategyInput& input, tapid::StageTilePlan& out)
{
    out = tapid::PlanRect2D(input.rows, input.cols, (uint32_t)ROW_DIM_PER_BLOCK, input.cols);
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

__host__ __device__ qwen27b::fa_e2e::Dims FullAttnDims(
    const tapid::TileStrategyInput& input)
{
    qwen27b::fa_e2e::Dims dims{
        qwen27b::kNumQHeads, qwen27b::kNumKVHeads, qwen27b::kHeadDim};
    if (input.stage != nullptr) {
        qwen27b::fa_e2e::Dims encoded{};
        if (qwen27b::fa_e2e::DecodeParams(
                input.stage->params.extended.metadata, &encoded)) {
            dims = encoded;
        }
    }
    return dims;
}

__host__ __device__ bool FullHeadPlan(
    const tapid::TileStrategyInput& input, tapid::StageTilePlan& out)
{
    const qwen27b::fa_e2e::Dims dims = FullAttnDims(input);
    if (input.cols != dims.nq * dims.hd) return false;
    out = qwen27b::fa_e2e::PlanFullHeadAttention(input.rows, dims);
    return out.job_count != 0u;
}

__host__ __device__ bool FullHeadDecode(
    const tapid::TileStrategyInput& input,
    const tapid::StageTilePlan& plan,
    uint32_t tile_idx,
    tapid::DecodedTile& out)
{
    const qwen27b::fa_e2e::Dims dims = FullAttnDims(input);
    return input.cols == dims.nq * dims.hd &&
           qwen27b::fa_e2e::DecodeFullHeadAttention(
               input.rows, dims, plan, tile_idx, &out) &&
           tapid::ResolveRectDependencies(
               input.previous_plan, input.previous_stage, &out);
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
constexpr SOP FA_BF16_SOP = MakeFaSop(qwen27b::kHidden, kProductionDims, DType::BF16);
constexpr SOP FA_E2E_SOP = MakeFaSop(qwen27b::fa_e2e::kHidden,
                                     qwen27b::fa_e2e::kDims, DType::F32);
constexpr SOP FA_E2E_BF16_SOP = MakeFaSop(qwen27b::fa_e2e::kHidden,
                                          qwen27b::fa_e2e::kDims, DType::BF16);

static_assert(FA_SOP.n_stages <= tapid::capacity::kMaxStagesPerNode,
              "FA SOP outgrew tapid::capacity::kMaxStagesPerNode");

}  // namespace

REGISTER_TILE_STRATEGY(qwen27b_fa_full_row,
                       qwen27b::fa_e2e::kFullRowDirective,
                       FullRowPlan,
                       FullRowDecode);
REGISTER_TILE_STRATEGY(qwen27b_fa_full_head,
                       qwen27b::fa_e2e::kFullHeadDirective,
                       FullHeadPlan,
                       FullHeadDecode);
REGISTER_SOP(qwen27b_fa, qwen27b::node::FullMixer, FA_SOP);
REGISTER_SOP(qwen27b_fa_bf16, qwen27b_sopdev::kFaBf16NodeKind, FA_BF16_SOP);
REGISTER_SOP(qwen27b_fa_e2e, qwen27b::fa_e2e::kNodeKind, FA_E2E_SOP);
REGISTER_SOP(qwen27b_fa_e2e_bf16,
             qwen27b_sopdev::kFaE2eBf16NodeKind,
             FA_E2E_BF16_SOP);
#define REGISTER_FA_TILING(tag, kind)                                            \
    REGISTER_SOP_TILING(tag, kind,                                               \
        qwen27b_sopdev::D1Tiling, qwen27b_sopdev::QkvTiling,                     \
        qwen27b_sopdev::D1Tiling, qwen27b_sopdev::D1Tiling,                      \
        qwen27b_sopdev::FaOutTiling)
REGISTER_FA_TILING(qwen27b_fa_tiling, qwen27b::node::FullMixer);
REGISTER_FA_TILING(qwen27b_fa_bf16_tiling, qwen27b_sopdev::kFaBf16NodeKind);
REGISTER_FA_TILING(qwen27b_fa_e2e_tiling, qwen27b::fa_e2e::kNodeKind);
REGISTER_FA_TILING(qwen27b_fa_e2e_bf16_tiling,
                   qwen27b_sopdev::kFaE2eBf16NodeKind);
#undef REGISTER_FA_TILING
