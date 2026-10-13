// Qwen3.5-122B MoE expert WorkerOPs (issue #188, C-EP3 model integration).
#include <algorithm>
#include <cstdint>
#include "models/model_assembly/qwen3_5_122b_moe/model_spec.cuh"
#include "models/workerop/common/expert_ffn.cuh"
#include "tapid/worker_op.cuh"
#if defined(TAPID_MOE_HF_FFN) && TAPID_MOE_HF_FFN
#include "hf_ffn.cuh"
#endif

namespace {
using namespace qwen35_122b;

__device__ bool UniformExpert(const tapid::TileCtx& ctx, uint32_t input,
                              uint32_t* expert_id)
{
    if (expert_id == nullptr || input >= MAX_GATHER_INPUTS ||
        ctx.route_in[input] == nullptr || ctx.row_beg >= ctx.row_end)
        return false;
    const uint32_t id = ctx.route(input, ctx.row_beg).expert_id;
    for (uint32_t row = ctx.row_beg + 1u; row < ctx.row_end; ++row) {
        if (ctx.route(input, row).expert_id != id) return false;
    }
    *expert_id = id;
    return true;
}

__device__ bool MoeGateUpBody(tapid::TileCtx& ctx)
{
    uint32_t expert = 0u;
    if (ctx.n_in < 1u || ctx.in_[0] == nullptr || ctx.out_ == nullptr ||
        !UniformExpert(ctx, 0u, &expert) || ctx.K != kHidden ||
        ctx.N != kMoeIntermediate || ctx.col_end > kMoeIntermediate)
        return false;

    // SELF is a routed residual lane. No expert weights are bound for it.
    if (expert == EXPERT_SELF) return true;
    if (expert > SHARED_EXPERT_ID || ctx.n_wt != 2u ||
        ctx.wt_[0] == nullptr || ctx.wt_[1] == nullptr)
        return false;

    // ResolveSegmentJobWeights uses weight_stride as the packed matrix footprint
    // when it advances from gate to up. The common GEMM bodies use that field as
    // the row-major leading dimension, so adapt the copied context at this boundary.
    tapid::TileCtx common = ctx;
    common.N = kMoeIntermediate;
    common.weight_stride = kMoeIntermediate;
#if defined(TAPID_MOE_HF_FFN) && TAPID_MOE_HF_FFN
    if(ctx.in_dtype==DType::F32 && ctx.out_dtype==DType::F32 &&
       ctx.weight_dtype(0)==DType::BF16 && ctx.weight_dtype(1)==DType::BF16 &&
       ctx.input_block_[0]!=nullptr) {
        // The regrouped input has a stable contiguous span per expert. Read
        // its extent, rather than the worker tile height, to select arithmetic.
        __shared__ uint32_t expert_rows;
        if(ctx.tl.linear_id==0u) {
            uint32_t first=ctx.row_beg,last=ctx.row_end;
            const uint32_t extent=ctx.input_block_[0]->token_row_n;
            while(first && ctx.route(0u,first-1u).expert_id==expert)--first;
            while(last<extent && ctx.route(0u,last).expert_id==expert)++last;
            expert_rows=last-first;
        }
        __syncthreads();
        if(expert_rows && expert_rows<=1024u &&
           (expert!=SHARED_EXPERT_ID || expert_rows==1024u)) {
            const auto order=expert==SHARED_EXPERT_ID
                ?qwen35_122b::accuracy::Reduction{384u,false,false}
                :qwen35_122b::accuracy::RoutedReduction(expert_rows);
            qwen35_122b::accuracy::GateUp(ctx.in_as<float>(0),ctx.wt_as<__nv_bfloat16>(0),
                ctx.wt_as<__nv_bfloat16>(1),ctx.out_as<float>(),ctx.row_beg,ctx.row_end,
                ctx.col_beg,ctx.col_end,ctx.in_stride,ctx.out_stride,order);
            return true;
        }
    }
#endif
    return GateUpSwiGLUBody(common);
}

template <typename T>
__device__ void CopySelfColumns(const tapid::TileCtx& ctx,
                                const T* source, T* output,
                                uint32_t col_beg, uint32_t col_end)
{
    if (col_beg >= col_end) return;
    const uint32_t ncols = col_end - col_beg;
    const uint32_t nrows = ctx.row_end - ctx.row_beg;
    for (uint32_t i = ctx.tl.linear_id; i < nrows * ncols; i += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + i / ncols;
        const uint32_t col = col_beg + i % ncols;
        output[(uint64_t)row * ctx.out_stride + col] =
            source[(uint64_t)row * ctx.in_stride + kHidden + col];
    }
}

__device__ bool ReadCarrierWeight(const tapid::TileCtx& ctx, uint32_t row,
                                 uint32_t expert, float* weight)
{
    // The routed-carrier ABI stores routing slots as F32 words even when expert
    // weights use BF16. Qwen's router and EP contribution carrier are F32.
    if (ctx.in_dtype != DType::F32 || ctx.in_[1] == nullptr || weight == nullptr)
        return false;
    const float* carrier = static_cast<const float*>(ctx.in_[1]) +
                           (uint64_t)row * ctx.in_stride;
    constexpr uint32_t payload_cols = kCarrierPayloads * kHidden;
    for (uint32_t slot = 0; slot < kCarrierSlots; ++slot) {
        const uint32_t col = RoutedSlotCol(payload_cols, slot);
        if (ReadRouteSlotExpert(carrier, col) == expert) {
            *weight = ReadRouteSlotWeight(carrier, col);
            return true;
        }
    }
    return false;
}

__device__ bool MoeDownBody(tapid::TileCtx& ctx)
{
    uint32_t expert = 0u;
    if (ctx.n_in < 2u || ctx.in_[0] == nullptr || ctx.in_[1] == nullptr ||
        ctx.out_ == nullptr || ctx.route_out == nullptr ||
        !UniformExpert(ctx, 0u, &expert) ||
        ctx.K != kMoeIntermediate || ctx.N != kExpertContributionWidth ||
        ctx.col_end > kExpertContributionWidth ||
        ctx.in_dtype != ctx.out_dtype ||
        (ctx.out_dtype != DType::F32 && ctx.out_dtype != DType::BF16))
        return false;

    // Exactly one tile column group publishes each row's DestRoute sidecar.
    // Route metadata lives in slot 0: this SOP is FetchRule::Single, so
    // BuildTileCtx fills route_in[0]/contrib_in_[0] from the only dispatched
    // carrier and slot 1 stays null. in_[1] remains the SOP source bytes
    // (route-weight tail, SELF residual), which is why the carrier reads below
    // keep using input 1 while only the metadata indexes use slot 0.
    if (ctx.col_beg == 0u) {
        for (uint32_t row = ctx.row_beg + ctx.tl.linear_id; row < ctx.row_end;
             row += ctx.tl.stride) {
            ctx.set_route(row, ctx.route(0u, row));
            ctx.set_contrib_expected(row, ctx.contrib_expected(0u, row));
        }
    }

    const uint32_t hidden_end = (ctx.col_end < kHidden) ? ctx.col_end : kHidden;
    if (expert == EXPERT_SELF) {
        if (ctx.n_wt != 0u) return false;
        if (ctx.in_dtype == DType::F32) {
            CopySelfColumns<float>(ctx, ctx.in_as<float>(1), ctx.out_as<float>(),
                                   ctx.col_beg, hidden_end);
            if (ctx.col_beg <= kHidden && ctx.col_end > kHidden) {
                for (uint32_t row = ctx.row_beg + ctx.tl.linear_id; row < ctx.row_end;
                     row += ctx.tl.stride)
                    ctx.out_as<float>()[(uint64_t)row * ctx.out_stride + kHidden] = 1.0f;
            }
        } else {
            CopySelfColumns<__nv_bfloat16>(
                ctx, ctx.in_as<__nv_bfloat16>(1), ctx.out_as<__nv_bfloat16>(),
                ctx.col_beg, hidden_end);
            if (ctx.col_beg <= kHidden && ctx.col_end > kHidden) {
                for (uint32_t row = ctx.row_beg + ctx.tl.linear_id; row < ctx.row_end;
                     row += ctx.tl.stride)
                    ctx.out_as<__nv_bfloat16>()[(uint64_t)row * ctx.out_stride + kHidden] =
                        __float2bfloat16(1.0f);
            }
        }
        return true;
    }

    if (expert > SHARED_EXPERT_ID || ctx.n_wt != 1u || ctx.wt_[0] == nullptr)
        return false;

    if (ctx.col_beg < hidden_end) {
        tapid::TileCtx common = ctx;
        common.N = kHidden;
        common.col_end = hidden_end;
        // The job prototype's stride is a packed matrix footprint; DownBody
        // expects the down matrix's row-major leading dimension.
        common.weight_stride = kHidden;
        bool handled=false;
#if defined(TAPID_MOE_HF_FFN) && TAPID_MOE_HF_FFN
        if(ctx.in_dtype==DType::F32 && ctx.out_dtype==DType::F32 &&
           ctx.weight_dtype(0)==DType::BF16 && ctx.input_block_[0]!=nullptr) {
            __shared__ uint32_t expert_rows;
            if(ctx.tl.linear_id==0u) {
                uint32_t first=ctx.row_beg,last=ctx.row_end;
                const uint32_t extent=ctx.input_block_[0]->token_row_n;
                while(first && ctx.route(0u,first-1u).expert_id==expert)--first;
                while(last<extent && ctx.route(0u,last).expert_id==expert)++last;
                expert_rows=last-first;
            }
            __syncthreads();
            if(expert_rows>=1u && expert_rows<=1024u) {
                const auto order=expert==SHARED_EXPERT_ID
                    ?qwen35_122b::accuracy::Reduction{1024u,false,false}
                    :qwen35_122b::accuracy::RoutedDownReduction(expert_rows);
                qwen35_122b::accuracy::Down(ctx.in_as<float>(0),ctx.wt_as<__nv_bfloat16>(0),ctx.out_as<float>(),
                    ctx.row_beg,ctx.row_end,ctx.col_beg,hidden_end,ctx.in_stride,ctx.out_stride,order);
                handled=true;
            }
        }
#endif
        if (!handled && !DownBody(common)) return false;
    }

    // Append the matched router weight in the contribution's final scalar column.
    // core_ep_return transports this row unchanged; core_ep_combine consumes the
    // tail before reducing the hidden payload and discards the tail on emit.
    if (ctx.col_beg <= kHidden && ctx.col_end > kHidden) {
        if (ctx.out_dtype != DType::F32) return false;
        for (uint32_t row = ctx.row_beg + ctx.tl.linear_id; row < ctx.row_end;
             row += ctx.tl.stride) {
            float weight = 0.0f;
            if (!ReadCarrierWeight(ctx, row, expert, &weight)) return false;
            ctx.out_as<float>()[(uint64_t)row * ctx.out_stride + kHidden] = weight;
        }
    }
    return true;
}

constexpr tapid::KernelDescriptor MOE_GATE_UP_DESC{
    1u, 2u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, (uint32_t)EXPERT_FFN_GATEUP_SMEM_BYTES,
    128u, 256u, 16384u, 0u};

constexpr tapid::KernelDescriptor MOE_DOWN_DESC{
    2u, 1u, StageDependency::FullBarrier, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, (uint32_t)EXPERT_FFN_DOWN_SMEM_BYTES,
    128u, 256u, 16384u, 2u};
}  // namespace

REGISTER_WORKER_OP(qwen35_122b_moe_gate_up, qwen35_122b::op::MoeGateUp,
                   MoeGateUpBody, MOE_GATE_UP_DESC);
REGISTER_WORKER_OP(qwen35_122b_moe_down, qwen35_122b::op::MoeDown,
                   MoeDownBody, MOE_DOWN_DESC);

#if defined(TAPID_MOE_HF_FFN) && TAPID_MOE_HF_FFN
static_assert(TAPID_EP_SUM_PREFIX == 8,
              "MOE_HF_FFN requires EP_SUM_PREFIX=8 to preserve reference combine order");
#endif
