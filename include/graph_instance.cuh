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

#include "capacity.cuh"
#include "config.cuh"

struct DataBlock;

namespace tapid::graph {

// A DependencyList slot outside the live node prefix.
inline constexpr uint16_t kInvalidTmplId = 0xFFFFu;

// GraphInstance::flags — this batch cannot finish on local work alone: it is
// gathering rows another device (or a later submission) still has to deliver.
// Locally that is indistinguishable from a wedge, so the device-local watchdog
// declines to judge it. The movement gate leans on this: one arm of a sequence
// sleeps 2 s on dev1 while dev0's board sits with its consume list owing work
// and no worker of its own to blame.
inline constexpr uint16_t kInstanceAwaitsArrival = 1u << 0u;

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
    (tapid::capacity::kMaxListsPerNode + 31u) / 32u;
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
    DependencyList lists[tapid::capacity::kMaxListsPerNode];
    GraphFrontier frontier;
    uint32_t pc{INVALID_PC};
    uint32_t n_lists{0};
    int32_t  epoch_id{-1};
    // The batch shape this instance was initialized for. Row and column groups
    // past these are the zero-job suffix; S5's DeriveJob also clamps the last
    // tile of each axis against them.
    uint32_t rows{0};
    uint32_t input_cols{0};
    // First list index of each stage, so a completing worker can map its
    // (stage_idx, completion_row) to a list with one load instead of a scan or
    // a wider Job ABI. Lists are emitted stage-major, so this is exact.
    uint16_t stage_list_off[MAX_PIPELINE_STAGES];
    uint16_t stage_count{0};
    // See kInstanceAwaitsArrival.
    uint16_t flags{0};
    uint16_t _pad{0};
    // Exact graph-side progress. Kept beside (not merged into) the legacy
    // ScoreBoard counters until S5, so a shadow run can compare them.
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_expected{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_finished{0};
};

// ---- device-local watchdog (design §9) -----------------------------------
//
// The host used to poll N x 312 KB of ScoreBoard to answer "is this device
// making progress". It cannot answer it correctly: that cudaMemcpy is not a
// consistent snapshot, so it can see a released slab beside a counter that has
// not advanced and report a stall that never happened. A device CTA reads the
// same coherence domain and evaluates the invariant coherently, and the host
// polls one 64-byte record per card instead.
//
// heartbeat, not a status bit: the host must be able to tell "the watchdog says
// everything is fine" from "the watchdog itself died". Only an advancing
// counter separates those.
struct DeviceHealth {
    uint64_t heartbeat;         // +1 per sweep — the host checks it advances
    uint64_t sweep_ns;          // cost of the last sweep
    uint32_t stalled_sb_mask;   // scoreboards with work that stopped advancing
    uint32_t stalled_list_id;   // first stuck list (global template id)
    uint32_t leaked_slab_mask;  // idle scoreboards still holding ledger slabs
    uint32_t worst_stall_ms;
    // §9 sketches reserved[4]. One word is spent on the completion mask, which
    // is what lets the watchdog's classification be compared against the
    // ScoreBoardWatcher's while both are alive (S3-S5); `contradictions` counts
    // any scoreboard classified both complete and stalled, which cannot happen
    // from one consistent read and so is a hard bug signal.
    uint32_t complete_sb_mask;
    uint32_t contradictions;
    uint32_t reserved[6];
};
static_assert(sizeof(DeviceHealth) == 64,
              "DeviceHealth is the 64-byte record the host polls (design 9)");

inline constexpr uint32_t kNoStalledList = 0xFFFFFFFFu;

// Device-private sweep state. Separate from DeviceHealth because that record is
// the host-visible ABI and this is bookkeeping the host never reads.
struct HealthTracker {
    uint64_t last_sweep_ns;
    uint32_t last_finished[N_SCORE_BOARD];
    uint64_t last_change_ns[N_SCORE_BOARD];
    int32_t  last_epoch[N_SCORE_BOARD];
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

// Clears one list's ready bit and returns the word as it was just before.
__host__ __device__ inline uint32_t FrontierClearReadyBit(
    GraphFrontier& f, uint32_t list_idx)
{
    const uint32_t word = list_idx >> 5u;
    if (word >= kFrontierWords) return 0u;
    return f.ready[word].fetch_and(~(1u << (list_idx & 31u)),
                                   cuda::memory_order_acq_rel);
}

// Drops the summary bit of a word its caller saw go empty, then re-checks the
// word. The re-check is the whole point: a FrontierPublish into the same word
// can land between the caller's ready fetch_and and this summary fetch_and, and
// clearing on the stale snapshot hides that list from FrontierPop for good --
// ready bit set, deps 0, never acquired, every worker idle (the 1024-token hang
// found during #161). Any publish either lands before the load below (and the
// bit is restored here) or sets the summary bit itself after the clear.
__host__ __device__ inline void FrontierSettleEmptyWord(
    GraphFrontier& f, uint32_t word)
{
    if (word >= kFrontierWords) return;
    const uint32_t sw = word >> 5u;
    const uint32_t sbit = 1u << (word & 31u);
    f.summary[sw].fetch_and(~sbit, cuda::memory_order_release);
    if (f.ready[word].load(cuda::memory_order_acquire) != 0u)
        f.summary[sw].fetch_or(sbit, cuda::memory_order_release);
}

// Clears one list's ready bit. Returns true for the caller that actually
// cleared it, so an exhausted list retires exactly once (S5).
__host__ __device__ inline bool FrontierRetire(
    GraphFrontier& f, uint32_t list_idx)
{
    const uint32_t word = list_idx >> 5u;
    if (word >= kFrontierWords) return false;
    const uint32_t bit = 1u << (list_idx & 31u);
    const uint32_t prev = FrontierClearReadyBit(f, list_idx);
    if ((prev & bit) == 0u) return false;
    if ((prev & ~bit) == 0u) FrontierSettleEmptyWord(f, word);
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
