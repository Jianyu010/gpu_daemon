// qwen_moe_deployments_mock.cu
//
// MOCK ONLY. This file sketches how a runtime user should switch the same
// one-layer Attn -> MoE FFN model between DP-attn+EP-MoE and AFD placement.
// It is not compiled by the repo.

#include "tapid/runtime_api.cuh"  // planned Step 6 header, not implemented today

namespace qwen_moe_mock {

ModelManifest OneLayerQwenBase()
{
    return ModelManifest{
        .checkpoint = "/models/qwen-downloaded",
        .tensor_map = "qwen_tensor_names.json",
        .layer_shapes = {
            LayerShapeRef{
                .shape = LayerShapeId::QwenMoEDecoderBlock,
                .count = 1,
                .params = QwenMoEParams{
                    .layer_idx = 0,
                    .hidden = 4096,
                    .intermediate = 14336,
                    .n_experts = 64,
                    .top_k = 8,
                    .profile = RuntimeProfile::PrefillAndDecode,
                },
            },
        },
    };
}

ModelManifest DpAttentionEpMoe()
{
    ModelManifest m = OneLayerQwenBase();

    // Same model, same layer-shape template, same WorkerOP/SOP vocabulary.
    //
    // Attention is data-parallel: each device can run attention for its local
    // batch shard. MoE is expert-parallel: experts are sharded across devices.
    // Router dispatch uses BulkByDevice; receiver local regroup packs
    // ExpertGrouped slabs before ExpertFFN.
    m.placement = Placement{
        .name = "dp-attn-ep-moe",
        .attention = AttentionPlacement::DataParallel({
            DeviceGroup{0, 1, 2, 3},
        }),
        .moe = MoePlacement::ExpertParallel({
            ExpertShard{.device = 0, .expert_beg = 0,  .expert_end = 16},
            ExpertShard{.device = 1, .expert_beg = 16, .expert_end = 32},
            ExpertShard{.device = 2, .expert_beg = 32, .expert_end = 48},
            ExpertShard{.device = 3, .expert_beg = 48, .expert_end = 64},
        }),
        .boundary = BoundaryPolicy{
            .attn_to_route = LocalityPolicy::PreferLocal,
            .route_to_expert = LocalityPolicy::PeerWriteReceptionBlocks,
            .expert_to_combine = LocalityPolicy::PeerWriteReceptionBlocks,
        },
        .weight_layout = WeightLayout{
            .dense = DenseWeightLayout::ReplicateOn({0, 1, 2, 3}),
            .experts = ExpertWeightLayout::ShardByExpertOwner(),
        },
    };

    return m;
}

ModelManifest AttentionFfnDisaggregated()
{
    ModelManifest m = OneLayerQwenBase();

    // Same model content, but attention and FFN live on different device sets.
    // No WorkerOP fork: QwenAttentionBody still writes ctx.out(); GateUp/Down
    // still read ctx.in()/ctx.weight() and write ctx.out().
    //
    // load_model derives a different PipelineProgram/placement snapshot:
    //   - attention output targets become peer/staging destinations;
    //   - RouteDispatch receives pre-claimed reception blocks on FFN devices;
    //   - reserve_peak/boundary ring depths are recomputed for the new crossing;
    //   - WeightRef -> TensorDesc owner_device changes for dense/experts.
    m.placement = Placement{
        .name = "afd-attn-devices-ffn-devices",
        .attention = AttentionPlacement::DedicatedDevices({
            DeviceGroup{0, 1},
        }),
        .moe = MoePlacement::ExpertParallel({
            ExpertShard{.device = 2, .expert_beg = 0,  .expert_end = 32},
            ExpertShard{.device = 3, .expert_beg = 32, .expert_end = 64},
        }),
        .boundary = BoundaryPolicy{
            .attn_to_route = LocalityPolicy::PeerWriteReceptionBlocks,
            .route_to_expert = LocalityPolicy::PeerWriteReceptionBlocks,
            .expert_to_combine = LocalityPolicy::PeerWriteReceptionBlocks,
        },
        .weight_layout = WeightLayout{
            .dense = DenseWeightLayout::PlaceAttentionOn({0, 1}),
            .experts = ExpertWeightLayout::ShardByExpertOwner(),
        },
    };

    return m;
}

void CompareDeployments()
{
    TapidRuntime rt;

    ModelHandle dp_ep = rt.load_model(DpAttentionEpMoe());
    RequestHandle h0 = rt.feed(InputBatch::from_tokens({101, 102, 103}));
    OutputBatch y0 = rt.gather(h0);

    // Redeploying AFD is a model-load operation. The old program drains under
    // SetProgram/load_model quiesce semantics; kernels and core daemon code are
    // unchanged. In a real service this would be a separate model handle or a
    // controlled reload boundary, not an in-flight silent mutation.
    ModelHandle afd = rt.load_model(AttentionFfnDisaggregated());
    RequestHandle h1 = rt.feed(InputBatch::from_tokens({101, 102, 103}));
    OutputBatch y1 = rt.gather(h1);
}

// What load_model is responsible for in both examples:
//
// 1. Resolve tensor names -> WeightRef -> TensorDesc and move weights according
//    to WeightLayout.
// 2. Resolve LayerShapeId::QwenMoEDecoderBlock and call it with the placement.
// 3. Derive Step[] fragments and boundary demand.
// 4. Concatenate fragments and compute whole-program reserve_peak[] suffix-max.
// 5. Validate required SOPs and WorkerOPs are registered.
// 6. Install the PipelineProgram through SetProgram/quiesce.
// 7. Make JobDecoder stamp per-job inputs, weights, output refs, locality, and
//    batch-scoped reception-block tables.
//
// If all required Qwen vocabulary already exists, changing DP/EP -> AFD is a
// placement/weight-layout change. If a new decomposition or movement topology is
// needed, add a new SDK layer-shape/SOP/WorkerOP composition, still without
// editing TAPID core.

}  // namespace qwen_moe_mock
