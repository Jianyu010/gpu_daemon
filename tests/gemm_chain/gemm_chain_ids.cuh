#ifndef TESTS_GEMM_CHAIN_IDS_CUH
#define TESTS_GEMM_CHAIN_IDS_CUH

// Vocabulary for the chained-GEMM orchestration experiment
// (branch experiment_GEMM_kernel_vs_TAPID).
//
// One WorkerOP (a plain FP32 SGEMM tile) and four SOPs that differ ONLY in how
// many of those stages they chain behind FullBarrier. Timing the same shape at
// 1 / 2 / 4 / 8 stages is what separates TAPID's fixed per-batch cost from its
// per-GEMM cost, with no reliance on subtracting host-side copies.

#include "tapid/sop.cuh"

namespace gemm_chain {

// FuncType id. 64..79 belong to the Qwen port; 127 is the harness template.
inline constexpr FuncType kGemmChainOp = (FuncType)100;

// BlockClass ids. 33..40 are Qwen nodes, 42/46/49/51 are the SOP-gate cases.
inline constexpr BlockClass kNode1Stage = (BlockClass)52;
inline constexpr BlockClass kNode2Stage = (BlockClass)53;
inline constexpr BlockClass kNode4Stage = (BlockClass)54;
inline constexpr BlockClass kNode8Stage = (BlockClass)55;

// The square problem the experiment runs. M is a runtime value (the submitted
// row count); N and K are pinned into the SOP so the graph topology is static.
inline constexpr uint32_t kN = 8192u;
inline constexpr uint32_t kK = 8192u;

// The four right-hand matrices A, B, C, D, reused cyclically past stage 3.
// Any four distinct dense roles would do; these are unused by this binary's
// other SOPs.
inline constexpr WeightRole kRoles[4] = {
    WeightRole::AttnQ, WeightRole::AttnK,
    WeightRole::AttnV, WeightRole::AttnO};

inline constexpr uint32_t kStageCounts[4] = {1u, 2u, 4u, 8u};

inline constexpr BlockClass NodeForStages(uint32_t n)
{
    return n == 1u ? kNode1Stage
         : n == 2u ? kNode2Stage
         : n == 4u ? kNode4Stage
                   : kNode8Stage;
}

}  // namespace gemm_chain

#endif  // TESTS_GEMM_CHAIN_IDS_CUH
