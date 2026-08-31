// SOP half of the chained-GEMV orchestration experiment.
//
// Four registrations of ONE shape: n back-to-back GEMV stages, every boundary
// a FullBarrier, weights supplied by DenseWeight. Only n differs, so timing the
// four of them gives a line whose slope is TAPID's per-GEMV cost and whose
// intercept is everything TAPID charges once per batch (admission, InitBatch,
// scratch claim, terminal publication, and the host copies around them).
//
// The GEMV differs from the GEMM run only in rows (1 vs 8192) and in the tile
// body the WorkerOP dispatches. The SOP topology -- Standard2D column tiles,
// FullBarrier between stages, DenseWeight, four cycled roles -- is identical,
// so the per-stage scheduling cost is directly comparable to the GEMM run's
// 48 ms/stage figure.

#include "gemv_chain_ids.cuh"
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
        s.stage[i].func       = gemv_chain::kGemvChainOp;
        s.stage[i].directive  = DirectiveType::Standard2D;   // COL_DIM_PER_BLOCK cols
        s.stage[i].dep        = StageDependency::FullBarrier;
        s.stage[i].dtype_code = (uint8_t)DType::F32;
        // tile_m = 0 -> rows come from the submitted batch (1 for a GEMV).
        // tile_n = kN pins the output column width so the graph topology is
        // load-time static; k is the reduction length (swept independently).
        s.stage[i].params = KernelParams{GemmParams{
            0u, gemv_chain::kN, k,
            tapid::PackDenseWeightRoles(gemv_chain::kRoles[i & 3u])}};
    }
    return s;
}

constexpr SOP GEMV_CHAIN_1 = MakeChainSop(1u, gemv_chain::kKFull);
constexpr SOP GEMV_CHAIN_2 = MakeChainSop(2u, gemv_chain::kKFull);
constexpr SOP GEMV_CHAIN_4 = MakeChainSop(4u, gemv_chain::kKFull);
constexpr SOP GEMV_CHAIN_8 = MakeChainSop(8u, gemv_chain::kKFull);
// Same 4-stage chain, same column tile grid, shorter reduction: job count is
// held fixed while the work inside each job shrinks. The GEMM run found
// TAPID's overhead flat across this sweep -- the GEMV run, with ~100x less
// work per job, is the stress test of that finding.
constexpr SOP GEMV_CHAIN_4_K2048 = MakeChainSop(4u, 2048u);
constexpr SOP GEMV_CHAIN_4_K1024 = MakeChainSop(4u, 1024u);
constexpr SOP GEMV_CHAIN_4_K512  = MakeChainSop(4u, 512u);

static_assert(GEMV_CHAIN_8.n_stages <= qwen27b::kMaxStagesPerNode,
              "8-stage chain needs TAPID_TEST_MAX_STAGES_PER_NODE >= 8");

}  // namespace

REGISTER_SOP(gemv_chain_1, gemv_chain::kNode1Stage, GEMV_CHAIN_1);
REGISTER_SOP(gemv_chain_2, gemv_chain::kNode2Stage, GEMV_CHAIN_2);
REGISTER_SOP(gemv_chain_4, gemv_chain::kNode4Stage, GEMV_CHAIN_4);
REGISTER_SOP(gemv_chain_8, gemv_chain::kNode8Stage, GEMV_CHAIN_8);
REGISTER_SOP(gemv_chain_4_k2048, gemv_chain::kNode4StageK2048, GEMV_CHAIN_4_K2048);
REGISTER_SOP(gemv_chain_4_k1024, gemv_chain::kNode4StageK1024, GEMV_CHAIN_4_K1024);
REGISTER_SOP(gemv_chain_4_k512,  gemv_chain::kNode4StageK512,  GEMV_CHAIN_4_K512);
