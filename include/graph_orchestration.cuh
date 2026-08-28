#ifndef GRAPH_ORCHESTRATION_CUH
#define GRAPH_ORCHESTRATION_CUH

#include <cstdint>

#include <cuda/atomic>

#include "buffer_types.cuh"
#include "models/qwen27b_contract.cuh"
#include "tapid/sop.cuh"

namespace tapid::graph {

// Immutable, load-built description of one dependency list. Successors live in
// GraphProgram::succ_pool as a compact CSR range [succ_off, succ_off+n_succ).
struct ListTemplate {
    uint16_t tmpl_id;
    uint16_t stage_idx;
    uint16_t row_group;
    uint16_t col_group;
    uint16_t n_deps;
    uint16_t n_succ;
    uint32_t succ_off;
    uint16_t input_slot;
    uint16_t output_slot;
    uint16_t residual_slot;
    uint16_t flags;
    tapid::StageTilePlan plan;
};

// Per-ScoreBoard mutable instance. Only counters and resolved DataBlock
// pointers vary per batch; topology stays in ListTemplate.
struct DependencyList {
    cuda::atomic<uint32_t, cuda::thread_scope_device> deps;
    cuda::atomic<uint32_t, cuda::thread_scope_device> next_tile;
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_finished;
    uint32_t n_jobs_expected;
    uint16_t tmpl_id;
    uint16_t _pad;
    DataBlock* in[MAX_JOB_INPUTS];
    DataBlock* out;
};

inline constexpr uint32_t kFrontierWords =
    (qwen27b::kMaxListsPerNode + 31u) / 32u;
inline constexpr uint32_t kFrontierSummaryWords =
    (kFrontierWords + 31u) / 32u;

struct GraphFrontier {
    cuda::atomic<uint32_t, cuda::thread_scope_device> ready[kFrontierWords];
    cuda::atomic<uint32_t, cuda::thread_scope_device> summary[kFrontierSummaryWords];
};

// One unrolled program step owns contiguous template and successor ranges.
struct GraphNodeTemplate {
    uint32_t list_off;
    uint32_t list_count;
    uint32_t succ_off;
    uint32_t succ_count;
    uint16_t n_slabs;
    uint16_t layer_idx;
    uint16_t node_kind;
    uint16_t flags;
};

// Device ABI is a shallow immutable view. S1 owns the backing allocations and
// publishes this header transactionally with PipelineProgram.
struct GraphProgram {
    const GraphNodeTemplate* nodes;
    const ListTemplate* lists;
    const uint16_t* succ_pool;
    uint32_t n_nodes;
    uint32_t n_lists;
    uint32_t n_edges;
    uint32_t entry_pc;
};

struct WorkerCtx {
    DependencyList* current_list;
};

enum class Retire : uint8_t {
    Continue = 0,
    SopComplete = 1,
};

}  // namespace tapid::graph

#endif  // GRAPH_ORCHESTRATION_CUH
