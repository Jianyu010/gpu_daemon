// FA FullMixer SOP: 4 production WorkerOP stages plus a reduced-width numerical
// acceptance registration that reuses those same op ids.

#include "tapid/sop.cuh"
#include "tapid/weights.cuh"
#include "models/qwen27b_contract.cuh"
#include "models/fa_prefill_e2e.cuh"

#include "fa_sop.cuh"

namespace {

using qwen27b::op::FaOutProjAccum;
using qwen27b::op::FullAttnPrefill;
using qwen27b::op::QkNormRope;
using qwen27b::op::QkvProj;
using qwen27b::op::RmsNorm;

inline KernelParams GemmParamsFor(uint32_t k, uint32_t n, qwen27b::fa_e2e::Dims dims)
{
    KernelParams params{};
    params.extended.metadata = qwen27b::fa_e2e::EncodeParams(dims);
    params.extended.tile_n = n;
    params.extended.tile_k = k;
    return params;
}

// QkNormRope needs the whole row (per-head RMSNorm over full head_dim).
__device__ bool FullRowPlan(
    const tapid::TileStrategyInput& input, tapid::StageTilePlan& out)
{
    out = tapid::PlanRect2D(input.rows, input.cols, (uint32_t)ROW_DIM_PER_BLOCK, input.cols);
    return out.job_count != 0u;
}

__device__ bool FullRowDecode(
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

__device__ qwen27b::fa_e2e::Dims FullAttnDims(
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

__device__ bool FullHeadPlan(
    const tapid::TileStrategyInput& input, tapid::StageTilePlan& out)
{
    const qwen27b::fa_e2e::Dims dims = FullAttnDims(input);
    if (input.cols != dims.nq * dims.hd) return false;
    out = qwen27b::fa_e2e::PlanFullHeadAttention(input.rows, dims);
    return out.job_count != 0u;
}

__device__ bool FullHeadDecode(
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

SOP MakeFaSop(uint32_t hidden, qwen27b::fa_e2e::Dims dims, DType dtype)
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
    for (uint32_t i = 0u; i < 5u; i++) s.stage[i].dtype_code = (uint8_t)dtype;

    // Input RMSNorm. Every stage resolves its own layer-scoped DenseWeight roles.
    s.stage[0].func      = RmsNorm;
    s.stage[0].directive = qwen27b::fa_e2e::kFullRowDirective;
    s.stage[0].dep       = StageDependency::RowStripe;
    s.stage[0].params    = GemmParamsFor(hidden, hidden, dims);
    s.stage[0].params.weights.weight_roles =
        tapid::PackDenseWeightRoles(WeightRole::NormScale);

    // FullBarrier: stage2 (QkNormRope) writes scratch[0], reusing the buffer
    // stage1 just read. RowStripe would only gate stage2's own row stripe, so
    // stage2 could overwrite rows stage1 has not read yet — a scratch-ring race.
    s.stage[1].func      = QkvProj;
    s.stage[1].directive = DirectiveType::Standard2D;
    s.stage[1].dep       = StageDependency::FullBarrier;
    s.stage[1].params    = GemmParamsFor(hidden, packed_qkv, dims);
    s.stage[1].params.weights.weight_roles = tapid::PackDenseWeightRoles(
        WeightRole::AttnQ, WeightRole::AttnK, WeightRole::AttnV);

    // FullBarrier for two reasons: (a) stage3 writes scratch[1], reusing the
    // buffer stage2 just read; (b) causal attention reads K/V from rows 0..i.
    s.stage[2].func      = QkNormRope;
    s.stage[2].directive = qwen27b::fa_e2e::kFullRowDirective;
    s.stage[2].dep       = StageDependency::FullBarrier;
    s.stage[2].params    = GemmParamsFor(packed_qkv, packed_qkv, dims);
    s.stage[2].params.weights.weight_roles = tapid::PackDenseWeightRoles(
        WeightRole::AttnQNorm, WeightRole::AttnKNorm);

    s.stage[3].func      = FullAttnPrefill;
    s.stage[3].directive = qwen27b::fa_e2e::kFullHeadDirective;
    // Attention completes in 16-row groups while OutProj uses 128-row tiles.
    // The dependency ABI names one predecessor group only, so a RowStripe edge
    // cannot represent the eight groups needed by one OutProj tile.
    s.stage[3].dep       = qwen27b::fa_e2e::kFullAttnOutputDependency;
    s.stage[3].params    = GemmParamsFor(packed_qkv, q_dim, dims);

    s.stage[4].func      = FaOutProjAccum;
    s.stage[4].directive = DirectiveType::Standard2D;
    s.stage[4].dep       = StageDependency::RowStripe;
    s.stage[4].params    = GemmParamsFor(q_dim, hidden, dims);
    s.stage[4].params.weights.weight_roles =
        tapid::PackDenseWeightRoles(WeightRole::AttnO);
    return s;
}

constexpr qwen27b::fa_e2e::Dims kProductionDims{
    qwen27b::kNumQHeads, qwen27b::kNumKVHeads, qwen27b::kHeadDim};

const SOP FA_SOP = MakeFaSop(qwen27b::kHidden, kProductionDims, DType::F32);
const SOP FA_BF16_SOP = MakeFaSop(qwen27b::kHidden, kProductionDims, DType::BF16);
const SOP FA_E2E_SOP = MakeFaSop(qwen27b::fa_e2e::kHidden,
                                 qwen27b::fa_e2e::kDims, DType::F32);
const SOP FA_E2E_BF16_SOP = MakeFaSop(qwen27b::fa_e2e::kHidden,
                                      qwen27b::fa_e2e::kDims, DType::BF16);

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
