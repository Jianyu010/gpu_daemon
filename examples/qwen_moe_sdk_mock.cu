// qwen_moe_sdk_mock.cu
//
// MOCK ONLY. This file documents the intended SDK authoring model; it is not
// compiled by the repo. Names such as REGISTER_LAYER_SHAPE, OpId, Placement,
// BoundaryBudget, and TapidRuntime are Step-6/5b-facing sketches.
//
// Purpose:
//   Register one reusable vocabulary for a simple Qwen-like causal decoder
//   layer: Attn -> Router/Dispatch -> ExpertFFN -> Gather/Combine.
//   The same WorkerOP/SOP vocabulary should support DP-attn+EP-MoE and AFD
//   deployments. Placement is data, not a kernel fork.

#include "tapid/sop.cuh"
#include "tapid/worker_op.cuh"
#include "tapid/layer_shape.cuh"  // planned Step 6 header, not implemented today

namespace qwen_moe_mock {

enum class OpId : uint8_t {
    QwenAttention = 32,
    QwenRouter = 33,
    GateUpSwiGLU = 34,
    Down = 35,
    GatherByKeyWindow = 36,
    CombineTopK = 37,
};

enum class NodeKind : uint16_t {
    Attn = 16,
    RouteDispatch = 17,
    GatherGroup = 18,
    ExpertFFN = 19,
    Combine = 20,
    OutputHead = 21,
};

// -------------------------------------------------------------------------
// WorkerOP bodies: reusable math/movement leaves.
// -------------------------------------------------------------------------

__device__ bool QwenAttentionBody(tapid::TileCtx& ctx)
{
    // Reads Q/K/V/O TensorDesc-resolved weights through ctx.weight(i), consumes
    // ctx.in(0), and writes ctx.out(). The body does not know whether the next
    // stage is local, peer-mapped, or staged for message-fabric transport.
    return qwen_attention_tile(ctx);
}

__device__ bool QwenRouterBody(tapid::TileCtx& ctx)
{
    // Computes top-k experts. The route choice is model semantics, so this body
    // may write DestRoute/TokenId sidecars through TileCtx helpers.
    //
    // The destination blocks themselves are pre-claimed and stamped by
    // JobIssuer/JobDecoder from Placement + SOP fanout. The body never claims a
    // block, consults a deployment manifest, or chooses P2P/RDMA/host staging.
    for (uint32_t row = ctx.row_beg; row < ctx.row_end; ++row) {
        DestRoute route = qwen_route_token(ctx, row);
        auto dst = ctx.out_ref_for_device(route.device_id);
        ctx.set_route(row, route);
        ctx.emit_row(dst, row, route);
    }
    return true;
}

__device__ bool GateUpSwiGLUBody(tapid::TileCtx& ctx)
{
    // Stage 0 of ExpertFFN: H = SiLU(X * Wg) * (X * Wu).
    return qwen_gate_up_swiglu_tile(ctx);
}

__device__ bool DownBody(tapid::TileCtx& ctx)
{
    // Stage 1 of ExpertFFN: Y = H * Wd.
    return qwen_down_tile(ctx);
}

__device__ bool GatherByKeyWindowBody(tapid::TileCtx& ctx)
{
    // Receiver-side local regroup: read valid[]/DestRoute sidecars on reception
    // blocks and call core MoveRow/WriteLocal helpers to pack per-expert slabs.
    return qwen_gather_group_tile(ctx);
}

__device__ bool CombineTopKBody(tapid::TileCtx& ctx)
{
    // Destination-side reduction/assemble for top-k MoE outputs.
    return qwen_combine_topk_tile(ctx);
}

constexpr tapid::KernelDescriptor ATTN_DESC{
    /*n_inputs=*/1u, /*n_weights=*/4u, StageDependency::FullBarrier, tapid::KernelDimRule::GemmLike};
constexpr tapid::KernelDescriptor ROUTER_DESC{
    /*n_inputs=*/1u, /*n_weights=*/1u, StageDependency::FullBarrier, tapid::KernelDimRule::GemmLike};
constexpr tapid::KernelDescriptor GATEUP_DESC{
    /*n_inputs=*/1u, /*n_weights=*/2u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike};
constexpr tapid::KernelDescriptor DOWN_DESC{
    /*n_inputs=*/1u, /*n_weights=*/1u, StageDependency::TileLocal, tapid::KernelDimRule::GemmLike};
constexpr tapid::KernelDescriptor GATHER_DESC{
    /*n_inputs=*/1u, /*n_weights=*/0u, StageDependency::FullBarrier, tapid::KernelDimRule::Identity};
constexpr tapid::KernelDescriptor COMBINE_DESC{
    /*n_inputs=*/1u, /*n_weights=*/0u, StageDependency::FullBarrier, tapid::KernelDimRule::Identity};

REGISTER_WORKER_OP(qwen_attention, (FuncType)OpId::QwenAttention, QwenAttentionBody, ATTN_DESC);
REGISTER_WORKER_OP(qwen_router, (FuncType)OpId::QwenRouter, QwenRouterBody, ROUTER_DESC);
REGISTER_WORKER_OP(qwen_gate_up, (FuncType)OpId::GateUpSwiGLU, GateUpSwiGLUBody, GATEUP_DESC);
REGISTER_WORKER_OP(qwen_down, (FuncType)OpId::Down, DownBody, DOWN_DESC);
REGISTER_WORKER_OP(qwen_gather_group, (FuncType)OpId::GatherByKeyWindow, GatherByKeyWindowBody, GATHER_DESC);
REGISTER_WORKER_OP(qwen_combine_topk, (FuncType)OpId::CombineTopK, CombineTopKBody, COMBINE_DESC);

// -------------------------------------------------------------------------
// SOP descriptors: reusable issuing topology.
// -------------------------------------------------------------------------

constexpr SOP QWEN_ATTN_SOP{
    .n_stages = 1,
    .n_pingpong = 0,
    .n_pinned = 0,
    .fetch = FetchRule::Single,
    .fanout = FanoutRule::SingleSink,
    .weight_src = WeightSource::DenseWeight,
    .handler = JobHandlerMode::WORKER,
    .out_pc = OutputPcPolicy::DefaultNext,
    .has_combine = 0,
    .stage = {
        StageDirective{(FuncType)OpId::QwenAttention, DirectiveType::Standard2D,
                       StageDependency::FullBarrier, 0, KernelParams{}},
    },
};

constexpr SOP QWEN_ROUTE_DISPATCH_SOP{
    .n_stages = 1,
    .n_pingpong = 0,
    .n_pinned = 0,
    .fetch = FetchRule::Single,
    .fanout = FanoutRule::BulkByDevice,
    .weight_src = WeightSource::DenseWeight,
    .handler = JobHandlerMode::WORKER,
    .out_pc = OutputPcPolicy::DefaultNext,
    .has_combine = 0,
    .stage = {
        StageDirective{(FuncType)OpId::QwenRouter, DirectiveType::Standard2D,
                       StageDependency::FullBarrier, 0, KernelParams{}},
    },
};

constexpr SOP QWEN_GATHER_GROUP_SOP{
    .n_stages = 1,
    .n_pingpong = 0,
    .n_pinned = 0,
    .fetch = FetchRule::GatherByKeyWindow,
    .fanout = FanoutRule::LocalScatter,
    .weight_src = WeightSource::None,
    .handler = JobHandlerMode::WORKER,
    .out_pc = OutputPcPolicy::DefaultNext,
    .has_combine = 0,
    .stage = {
        StageDirective{(FuncType)OpId::GatherByKeyWindow, DirectiveType::Standard2D,
                       StageDependency::FullBarrier, 0, KernelParams{}},
    },
};

constexpr SOP QWEN_EXPERT_FFN_SOP{
    .n_stages = 2,
    .n_pingpong = 1,
    .n_pinned = 0,
    .fetch = FetchRule::Single,
    .fanout = FanoutRule::SingleSink,
    .weight_src = WeightSource::RoutedExpert,
    .handler = JobHandlerMode::WORKER,
    .out_pc = OutputPcPolicy::DefaultNext,
    .has_combine = 0,
    .stage = {
        StageDirective{(FuncType)OpId::GateUpSwiGLU, DirectiveType::Standard2D,
                       StageDependency::RowStripe, 0, KernelParams{}},
        StageDirective{(FuncType)OpId::Down, DirectiveType::Standard2D,
                       StageDependency::TileLocal, 0, KernelParams{}},
    },
};

constexpr SOP QWEN_COMBINE_SOP{
    .n_stages = 1,
    .n_pingpong = 0,
    .n_pinned = 0,
    .fetch = FetchRule::GatherByKeyWindow,
    .fanout = FanoutRule::SingleSink,
    .weight_src = WeightSource::None,
    .handler = JobHandlerMode::WORKER,
    .out_pc = OutputPcPolicy::DefaultNext,
    .has_combine = 1,
    .combine_rule = CombineRule{CombineKeyRule::SeqKey, CombineOp::Sum,
                                EmitRule::EmitForwardBlock, 0, 0, 0},
    .stage = {
        StageDirective{(FuncType)OpId::CombineTopK, DirectiveType::Standard2D,
                       StageDependency::FullBarrier, 0, KernelParams{}},
    },
};

REGISTER_SOP(qwen_attn_sop, (BlockClass)NodeKind::Attn, QWEN_ATTN_SOP);
REGISTER_SOP(qwen_route_dispatch_sop, (BlockClass)NodeKind::RouteDispatch, QWEN_ROUTE_DISPATCH_SOP);
REGISTER_SOP(qwen_gather_group_sop, (BlockClass)NodeKind::GatherGroup, QWEN_GATHER_GROUP_SOP);
REGISTER_SOP(qwen_expert_ffn_sop, (BlockClass)NodeKind::ExpertFFN, QWEN_EXPERT_FFN_SOP);
REGISTER_SOP(qwen_combine_sop, (BlockClass)NodeKind::Combine, QWEN_COMBINE_SOP);

// -------------------------------------------------------------------------
// Layer-shape template: same logical content, placement-derived boundaries.
// -------------------------------------------------------------------------

LayerFragment QwenMoEDecoderBlock(const QwenMoEParams& p, const Placement& placement)
{
    // "DecoderBlock" means causal decoder-only transformer block. It does not
    // mean token-by-token decode; prefill/decode can be separate profiles.
    Step body[] = {
        Step{(BlockClass)NodeKind::Attn, p.layer_idx, 1, 0, {}},
        Step{(BlockClass)NodeKind::RouteDispatch, p.layer_idx, 2, 0, {}},
        Step{(BlockClass)NodeKind::GatherGroup, p.layer_idx, 3, 0, {}},
        Step{(BlockClass)NodeKind::ExpertFFN, p.layer_idx, 4, 0, {}},
        Step{(BlockClass)NodeKind::Combine, p.layer_idx, 5, 0, {}},
    };

    BoundaryBudget budget = DeriveQwenMoEBudget(body, p, placement);
    return LayerFragment::from_steps(body, budget);
}

REGISTER_LAYER_SHAPE(qwen_moe_decoder_block,
                     LayerShapeId::QwenMoEDecoderBlock,
                     QwenMoEDecoderBlock);

}  // namespace qwen_moe_mock
