#ifndef GRAPH_INSTANCE_CUH
#define GRAPH_INSTANCE_CUH

// ====================================================================
// graph_instance.cuh — the MUTABLE half of the graph split (design §5).
//
// The immutable half (ListTemplate / GraphNodeTemplate / GraphProgram)
// lives in graph_orchestration.cuh and is one read-only copy per device.
// This header holds only what varies per ScoreBoard per batch, because
// ScoreBoard embeds it: buffer_types.cuh includes this file, so nothing
// here may include buffer_types.cuh, tapid/sop.cuh or auxiliary.cuh.
// DataBlock is used through a pointer only and is forward declared.
// ====================================================================

#include <cstdint>

#include <cuda/atomic>

#include "config.cuh"
#include "models/qwen27b_capacity.cuh"

struct DataBlock;

namespace tapid::graph {

// A DependencyList slot outside the live node prefix.
inline constexpr uint16_t kInvalidTmplId = 0xFFFFu;

// Per-ScoreBoard mutable instance of one ListTemplate. Only counters and
// resolved DataBlock pointers vary per batch; topology stays in the template.
struct DependencyList {
    cuda::atomic<uint32_t, cuda::thread_scope_device> deps;
    cuda::atomic<uint32_t, cuda::thread_scope_device> next_tile;
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_finished;
    uint32_t n_jobs_expected;
    uint16_t tmpl_id;                 // index into GraphProgram::lists (global)
    uint16_t _pad;
    DataBlock* in[MAX_JOB_INPUTS];
    DataBlock* out;
};

inline constexpr uint32_t kFrontierWords =
    (qwen27b::kMaxListsPerNode + 31u) / 32u;
inline constexpr uint32_t kFrontierSummaryWords =
    (kFrontierWords + 31u) / 32u;

// Two-level ready bitmap: one bit per list, one summary bit per ready word.
struct GraphFrontier {
    cuda::atomic<uint32_t, cuda::thread_scope_device> ready[kFrontierWords];
    cuda::atomic<uint32_t, cuda::thread_scope_device> summary[kFrontierSummaryWords];
};

// Everything one ScoreBoard needs to run one graph node. `pc` names the
// GraphNodeTemplate this instance was initialized from; `n_lists` is that
// node's exact list count, so nothing scans the full capacity at runtime.
struct GraphInstance {
    DependencyList lists[qwen27b::kMaxListsPerNode];
    GraphFrontier frontier;
    uint32_t pc{INVALID_PC};
    uint32_t n_lists{0};
    int32_t  epoch_id{-1};
    // The batch shape this instance was initialized for. Row and column groups
    // past these are the zero-job suffix; S5's DeriveJob also clamps the last
    // tile of each axis against them.
    uint32_t rows{0};
    uint32_t input_cols{0};
    uint32_t _pad{0};
    // Exact graph-side progress. Kept beside (not merged into) the legacy
    // ScoreBoard counters until S5, so a shadow run can compare them.
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_expected{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_finished{0};
};

// ---- frontier primitives -------------------------------------------------
// Producers publish with release; the consumer side (S5 AcquireJob) acquires.

__host__ __device__ inline void FrontierClearWord(
    GraphFrontier& f, uint32_t word)
{
    if (word < kFrontierWords) f.ready[word].store(0u, cuda::memory_order_relaxed);
    if (word < kFrontierSummaryWords)
        f.summary[word].store(0u, cuda::memory_order_relaxed);
}

__host__ __device__ inline void FrontierPublish(
    GraphFrontier& f, uint32_t list_idx)
{
    const uint32_t word = list_idx >> 5u;
    if (word >= kFrontierWords) return;
    f.ready[word].fetch_or(1u << (list_idx & 31u), cuda::memory_order_release);
    const uint32_t sw = word >> 5u;
    f.summary[sw].fetch_or(1u << (word & 31u), cuda::memory_order_release);
}

// Clears one list's ready bit. Returns true for the caller that actually
// cleared it, so an exhausted list retires exactly once (S5).
__host__ __device__ inline bool FrontierRetire(
    GraphFrontier& f, uint32_t list_idx)
{
    const uint32_t word = list_idx >> 5u;
    if (word >= kFrontierWords) return false;
    const uint32_t bit = 1u << (list_idx & 31u);
    const uint32_t prev = f.ready[word].fetch_and(~bit, cuda::memory_order_acq_rel);
    if ((prev & bit) == 0u) return false;
    if ((prev & ~bit) == 0u) {
        const uint32_t sw = word >> 5u;
        f.summary[sw].fetch_and(~(1u << (word & 31u)), cuda::memory_order_release);
    }
    return true;
}

__host__ __device__ inline bool FrontierReady(
    const GraphFrontier& f, uint32_t list_idx)
{
    const uint32_t word = list_idx >> 5u;
    if (word >= kFrontierWords) return false;
    return (f.ready[word].load(cuda::memory_order_acquire) &
            (1u << (list_idx & 31u))) != 0u;
}

}  // namespace tapid::graph

#endif  // GRAPH_INSTANCE_CUH
