#ifndef TESTS_GEMM_CHAIN_IDS_CUH
#define TESTS_GEMM_CHAIN_IDS_CUH

// Vocabulary for the chained-GEMM orchestration experiment
// (branch experiment_GEMM_kernel_vs_TAPID).
//
// One WorkerOP (a plain FP32 SGEMM tile) and a family of SOPs that differ only
// in two axes:
//
//   stage count  1 / 2 / 4 / 8 chained GEMMs behind FullBarrier. Timing the
//                same shape at four depths gives a line whose slope is TAPID's
//                per-GEMM cost and whose intercept is its fixed per-batch cost.
//   K            the reduction length, at a fixed 4-stage depth. The tile grid
//                (and therefore the JOB COUNT) is independent of K, while the
//                WORK PER JOB is proportional to it. So plotting TAPID's
//                per-GEMM overhead against K separates a cost charged per unit
//                of arithmetic (a slower body — e.g. register spilling in the
//                megakernel) from a cost charged per job (scheduling latency).

#include "tapid/sop.cuh"

namespace gemm_chain {

// FuncType id. 64..79 belong to the Qwen port; 127 is the harness template.
inline constexpr FuncType kGemmChainOp = (FuncType)100;

// BlockClass ids. 33..40 are Qwen nodes, 42/46/49/51 are the SOP-gate cases.
inline constexpr BlockClass kNode1Stage = (BlockClass)52;
inline constexpr BlockClass kNode2Stage = (BlockClass)53;
inline constexpr BlockClass kNode4Stage = (BlockClass)54;
inline constexpr BlockClass kNode8Stage = (BlockClass)55;
// 4 stages at a shortened reduction. Same 64x64 tile grid, same job count.
inline constexpr BlockClass kNode4StageK2048 = (BlockClass)56;
inline constexpr BlockClass kNode4StageK1024 = (BlockClass)57;
inline constexpr BlockClass kNode4StageK512  = (BlockClass)58;

// Activation width. Every buffer in the chain is [rows, kN]; K selects how much
// of a row a stage actually reduces over, so the carrier never changes shape.
inline constexpr uint32_t kN = 8192u;
inline constexpr uint32_t kKFull = 8192u;

// The four right-hand matrices A, B, C, D, reused cyclically past stage 3.
// Any four distinct dense roles would do; these are unused by this binary's
// other SOPs.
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

}  // namespace gemm_chain

#endif  // TESTS_GEMM_CHAIN_IDS_CUH
