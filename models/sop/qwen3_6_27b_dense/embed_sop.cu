// models/sop/qwen3_6_27b_dense/embed_sop.cu
//
// Qwen3.6-27B ENTRY SOP (issue #190 review 1.3): Embed(token ids) as the
// program's first node, symmetric with the head SOP (final norm -> lm_head ->
// argmax tail). The decode back edge and the host feeder submit [T, 1] F32
// token ids only; the vocabulary gather is model code, so prefill and the
// decode feed enter the program through the same door.

#include "tapid/sop.cuh"
#include "tapid/weights.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "qwen_tiling.cuh"

namespace {

constexpr SOP MakeEmbedSop()
{
    SOP s{};
    s.n_stages = 1u;
    // Must equal SopChainScratchSlabs(s): a 1-stage chain has no interior
    // interval, so the colouring assigns 0 scratch slabs (ValidateSopEnvelope
    // rejects a disagreeing declaration at registration).
    s.n_pingpong = 0u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::DenseWeight;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    s.has_combine = 0u;

    // Embed: in [T, 1] token ids -> out [T, kHidden]. tile_k = 1 is the id
    // column (StageExtentFits needs inner_K <= input_cols = 1 — the ABI is
    // row-preserving, and a gather is the degenerate one-wide GEMM); tile_n
    // names the table row width so the outgoing carrier is load-time kHidden
    // wide. tile_m = 0: dynamic rows.
    s.stage[0].func = qwen27b::op::EmbedLookup;
    s.stage[0].shape = StageShape::Uniform;
    s.stage[0].dep = StageDependency::TileLocal;
    s.stage[0].dtype_code = (uint8_t)DType::F32;
    s.stage[0].params = KernelParams{GemmParams{
        0u, qwen27b::kHidden, 1u,
        tapid::PackDenseWeightRoles(qwen27b::role::EmbedTable)}};

    return s;
}

constexpr SOP QWEN27B_EMBED_SOP = MakeEmbedSop();

static_assert(QWEN27B_EMBED_SOP.n_stages <= tapid::capacity::kMaxStagesPerNode,
              "Embed SOP must fit tapid::capacity::kMaxStagesPerNode");

}  // namespace

REGISTER_SOP(qwen27b_embed, qwen27b::node::Embed, QWEN27B_EMBED_SOP);
REGISTER_SOP_TILING(qwen27b_embed_tiling, qwen27b::node::Embed,
                    qwen27b_sopdev::EmbedTiling);
