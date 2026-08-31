#ifndef TESTS_GEMV_CHAIN_IDS_CUH
#define TESTS_GEMV_CHAIN_IDS_CUH

// Vocabulary for the chained-GEMV orchestration experiment
// (branch experiment_GEMM_kernel_vs_TAPID, GEMV variant of the GEMM run).
//
// One WorkerOP (a plain FP32 column-parallel GEMV tile) and a family of SOPs
// that differ only in two axes, inherited from the GEMM run:
//
//   stage count  1 / 2 / 4 / 8 chained GEMVs behind FullBarrier. Timing the
//                same shape at four depths gives a line whose slope is
//                TAPID's per-GEMV cost and whose intercept is its fixed
//                per-batch cost. The headline question for decode is whether
//                that slope stays ~constant in absolute terms when the work
//                per stage collapses by ~100x relative to the GEMM run.
//   K            the reduction length, at a fixed 4-stage depth. The tile
//                grid (and therefore the JOB COUNT) is independent of K,
//                while the WORK PER JOB is proportional to it. So plotting
//                TAPID's per-GEMV overhead against K separates a cost
//                charged per unit of arithmetic from a cost charged per job
//                (scheduling latency) -- the GEMM run found the latter.

#include "tapid/sop.cuh"

namespace gemv_chain {

// FuncType id. 100 is the GEMM chain op on this branch; GEMV is a distinct op
// so a single binary could carry both, and so the CoreProfile op-slot table
// is unambiguous. 101 is free in this binary's id space.
inline constexpr FuncType kGemvChainOp = (FuncType)101;

// BlockClass ids. The GEMM chain on this branch used 52..58; the GEMM SOP TUs
// are NOT linked into the gemvexp binary (GEMV_CHAIN_SRCS replaces them), so
// 52..58 are free here and are reused verbatim -- keeping the id space
// identical to the GEMM run and guaranteed < MAX_BLOCK_CLASS (64).
inline constexpr BlockClass kNode1Stage = (BlockClass)52;
inline constexpr BlockClass kNode2Stage = (BlockClass)53;
inline constexpr BlockClass kNode4Stage = (BlockClass)54;
inline constexpr BlockClass kNode8Stage = (BlockClass)55;
// 4 stages at a shortened reduction. Same column tile grid, same job count.
inline constexpr BlockClass kNode4StageK2048 = (BlockClass)56;
inline constexpr BlockClass kNode4StageK1024 = (BlockClass)57;
inline constexpr BlockClass kNode4StageK512  = (BlockClass)58;

// Activation width. Every buffer in the chain is [1, kN]; K selects how much
// of the (single) input row a stage reduces over, so the carrier never
// changes shape. K = N = 8192 matches the GEMM run's 8192^3 problem, just
// with rows = 1.
inline constexpr uint32_t kN = 8192u;
inline constexpr uint32_t kKFull = 8192u;

// The four right-hand matrices A, B, C, D, reused cyclically past stage 3.
// Any four distinct dense roles would do; these are unused by this binary's
// other SOPs and reused verbatim from the GEMM ids for consistency.
inline constexpr WeightRole kRoles[4] = {
    WeightRole::AttnQ, WeightRole::AttnK,
    WeightRole::AttnV, WeightRole::AttnO};

// Returns MAX_BLOCK_CLASS (an invalid id) for an unregistered combination.
inline constexpr BlockClass NodeFor(uint32_t stages, uint32_t k)
{
    return k == kKFull
             ? (stages == 1u ? kNode1Stage
              : stages == 2u ? kNode2Stage
              : stages == 4u ? kNode4Stage
              : stages == 8u ? kNode8Stage
                             : (BlockClass)MAX_BLOCK_CLASS)
          : (stages != 4u    ? (BlockClass)MAX_BLOCK_CLASS
              : k == 2048u  ? kNode4StageK2048
              : k == 1024u  ? kNode4StageK1024
              : k == 512u   ? kNode4StageK512
                            : (BlockClass)MAX_BLOCK_CLASS);
}

}  // namespace gemv_chain

#endif  // TESTS_GEMV_CHAIN_IDS_CUH
