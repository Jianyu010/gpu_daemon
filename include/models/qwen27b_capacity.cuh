#ifndef MODELS_QWEN27B_CAPACITY_CUH
#define MODELS_QWEN27B_CAPACITY_CUH

// ====================================================================
// qwen27b_capacity.cuh — graph-orchestration capacity envelope.
//
// Carved out of qwen27b_contract.cuh so the per-ScoreBoard graph instance
// (include/graph_instance.cuh) can size its arrays without including
// buffer_types.cuh: ScoreBoard itself lives in buffer_types.cuh, so any
// path from there back into the SDK headers is a cycle. The contract
// header includes this one, so every existing consumer is unchanged.
//
// These are derived from the deployed row carrier and the longest
// registered Qwen SOP (GDN), not from generic scheduler defaults. T2
// validates the actual tile plans against the same bounds.
// ====================================================================

#include "config.cuh"

namespace qwen27b {

static_assert(N_ROWS_BUFFER % ROW_DIM_PER_BLOCK == 0u,
              "Qwen graph row groups require an integral carrier partition");
inline constexpr uint32_t kMaxRowGroups =
    (uint32_t)(N_ROWS_BUFFER / ROW_DIM_PER_BLOCK);               // 8
// Experiment knobs (branch experiment_GEMM_kernel_vs_TAPID). A chained-GEMM
// node is deeper than GDN (up to 8 stages) and its FullBarrier boundaries emit
// completion_rows^2 edges apiece, which the GDN envelope was never sized for.
// Guarded so every production/gate build keeps the stock GDN numbers.
#ifdef TAPID_TEST_MAX_STAGES_PER_NODE
inline constexpr uint32_t kMaxStagesPerNode = TAPID_TEST_MAX_STAGES_PER_NODE;
#else
inline constexpr uint32_t kMaxStagesPerNode = 7u;               // GDN
#endif
inline constexpr uint32_t kMaxListsPerNode =
    kMaxStagesPerNode * kMaxRowGroups;                           // 56
#ifdef TAPID_TEST_MAX_EDGES_PER_NODE
inline constexpr uint32_t kMaxEdgesPerNode = TAPID_TEST_MAX_EDGES_PER_NODE;
#else
inline constexpr uint32_t kMaxEdgesPerNode = 272u;              // GDN
#endif

}  // namespace qwen27b

#endif  // MODELS_QWEN27B_CAPACITY_CUH
