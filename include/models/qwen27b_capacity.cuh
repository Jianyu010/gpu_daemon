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
    tapid::model_config::kListGroupCap;
inline constexpr uint32_t kMaxStagesPerNode =
    tapid::model_config::kMaxStagesPerNode;                      // GDN
inline constexpr uint32_t kMaxListsPerNode =
    tapid::model_config::kMaxListsPerNode;
inline constexpr uint32_t kMaxEdgesPerNode =
    kMaxStagesPerNode * kMaxRowGroups;                           // legacy CSR envelope

}  // namespace qwen27b

#endif  // MODELS_QWEN27B_CAPACITY_CUH
