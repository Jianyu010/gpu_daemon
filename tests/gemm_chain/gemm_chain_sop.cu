// SOP half of the chained-GEMM orchestration experiment.
//
// Four registrations of ONE shape: n back-to-back SGEMM stages, every boundary
// a FullBarrier, weights supplied by DenseWeight. Only n differs, so timing the
// four of them gives a line whose slope is TAPID's per-GEMM cost and whose
// intercept is everything TAPID charges once per batch (admission, InitBatch,
// scratch claim, terminal publication, and the host copies around them).

#include "gemm_chain_ids.cuh"
#include "tapid/weights.cuh"

namespace {

constexpr SOP MakeChainSop(uint32_t n_stages, uint32_t k)
{
    SOP s{};
    s.n_stages    = (uint8_t)n_stages;
    // Must agree with SopChainScratchSlabs(): 0 / 1 / 2 interior buffers.
    s.n_pingpong  = (uint8_t)(n_stages <= 1u ? 0u : (n_stages == 2u ? 1u : 2u));
    s.n_pinned    = 0u;
    s.fetch       = FetchRule::Single;
    s.fanout      = FanoutRule::SingleSink;
    s.weight_src  = WeightSource::DenseWeight;
    s.handler     = JobHandlerMode::WORKER;
    s.out_pc      = OutputPcPolicy::DefaultNext;
    s.has_combine = 0u;

    for (uint32_t i = 0u; i < n_stages; i++) {
        s.stage[i].func       = gemm_chain::kGemmChainOp;
        s.stage[i].directive  = DirectiveType::Standard2D;   // 128 x 128 tiles
        s.stage[i].dep        = StageDependency::FullBarrier;
        s.stage[i].dtype_code = (uint8_t)DType::F32;
        // tile_m = 0 -> rows come from the submitted batch. tile_n / tile_k pin
        // the square shape so the graph topology is load-time static.
        s.stage[i].params = KernelParams{GemmParams{
            0u, gemm_chain::kN, k,
            tapid::PackDenseWeightRoles(gemm_chain::kRoles[i & 3u])}};
    }
    return s;
}

constexpr SOP GEMM_CHAIN_1 = MakeChainSop(1u, gemm_chain::kKFull);
constexpr SOP GEMM_CHAIN_2 = MakeChainSop(2u, gemm_chain::kKFull);
constexpr SOP GEMM_CHAIN_4 = MakeChainSop(4u, gemm_chain::kKFull);
constexpr SOP GEMM_CHAIN_8 = MakeChainSop(8u, gemm_chain::kKFull);
// Same 4-stage chain, same 64x64 tile grid, shorter reduction: job count is
// held fixed while the work inside each job shrinks.
constexpr SOP GEMM_CHAIN_4_K2048 = MakeChainSop(4u, 2048u);
constexpr SOP GEMM_CHAIN_4_K1024 = MakeChainSop(4u, 1024u);
constexpr SOP GEMM_CHAIN_4_K512  = MakeChainSop(4u, 512u);

static_assert(GEMM_CHAIN_8.n_stages <= qwen27b::kMaxStagesPerNode,
              "8-stage chain needs TAPID_TEST_MAX_STAGES_PER_NODE >= 8");

}  // namespace

REGISTER_SOP(gemm_chain_1, gemm_chain::kNode1Stage, GEMM_CHAIN_1);
REGISTER_SOP(gemm_chain_2, gemm_chain::kNode2Stage, GEMM_CHAIN_2);
REGISTER_SOP(gemm_chain_4, gemm_chain::kNode4Stage, GEMM_CHAIN_4);
REGISTER_SOP(gemm_chain_8, gemm_chain::kNode8Stage, GEMM_CHAIN_8);
REGISTER_SOP(gemm_chain_4_k2048, gemm_chain::kNode4StageK2048, GEMM_CHAIN_4_K2048);
REGISTER_SOP(gemm_chain_4_k1024, gemm_chain::kNode4StageK1024, GEMM_CHAIN_4_K1024);
REGISTER_SOP(gemm_chain_4_k512,  gemm_chain::kNode4StageK512,  GEMM_CHAIN_4_K512);
