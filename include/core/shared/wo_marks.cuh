#ifndef TAPID_WO_MARKS_CUH
#define TAPID_WO_MARKS_CUH

// W1 (docs/results/2026-10-01-wo-handoff.md): worker-side handoff marks.
//
// MEASUREMENT ONLY, compiled in only under -DTAPID_WO_MARKS (default undefined;
// deliberately NOT hung on TAPID_TEST_PIPELINE_TRACE, which the production pyshim
// always defines). With the macro undefined this header declares nothing and every
// call site below compiles to nothing.
//
// Cost model (why it is cheap enough for the production build):
//   * per job, thread 0 of the worker CTA reads %globaltimer 8x and clock64 ~10x and
//     issues ONE 112-byte record write (7x st.v4.u32) + one plain u32 count store to
//     a PER-WORKER ring. No atomics, no loads on the hot path, no new
//     cross-worker traffic: the ring index lives in shared memory of the owning CTA.
//   * the list-completing job additionally reads %globaltimer once after its
//     successor publish loop (inside RetireDynamicJob).
//   * the idle loop only counts empty sweeps in shared memory (no clock reads).
//   * the JobIssuer writes one 64-byte record per SOP (thread 0, single writer).
// Values that must survive the body live in __shared__, so no new register is live
// across WorkerDispatch (body register allocation is untouched).

#include <cstdint>

#ifdef TAPID_WO_MARKS

#include "core/shared/config.cuh"

namespace tapid::wo {

inline constexpr uint32_t kVersion = 5u;
inline constexpr uint32_t kWorkers = (uint32_t)N_WORKERS_PER_DEVICE;
// Per-worker ring. K=4 T=4 capture: 20 requests x ~38.3k jobs / 120 workers
// ~= 6.4k per worker; 16k gives 2.5x headroom for imbalance. The host snapshots
// the counts before and after a capture window and reads only that window.
inline constexpr uint32_t kJobCap = 16384u;
inline constexpr uint32_t kIssuerCap = 16384u;
inline constexpr uint32_t kNone32 = 0xFFFFFFFFu;

// One job, written once by thread 0 of its worker at the end of the iteration.
// Times: t_acq is %globaltimer ns; d_* are ns offsets from t_acq (kNone32 = n/a).
struct alignas(16) JobRec {
    uint64_t t_acq;          // after the successful next_job fetch_add (+derive)
    uint32_t d_start;        // body start (just before WorkerDispatch)
    uint32_t d_end;          // body end (after __syncthreads_and)
    uint32_t d_retire;       // retire end (after RetireDynamicJob, fence,
                             //   active_workers, heartbeat)
    uint32_t d_pub;          // list-completing job: successor publish loop done
    uint32_t d_cleanup_end;  // SOP-completing job: CleanupTail returned
    uint32_t d_idle;         // t_acq - (previous iteration's end on this worker)
    uint32_t cyc_acq_start;  // clock64 cycles acquire -> body start
    uint32_t cyc_end_retire; // clock64 cycles body end -> retire end
    uint16_t sb;             // ScoreBoard index (SOP instance = sb + time window)
    uint16_t group;          // stage index inside the SOP
    uint16_t list;           // list index inside the dynamic graph
    uint16_t job;            // job index inside the list (next_job value)
    uint16_t pub_lo;         // first successor list this job published
    uint16_t pub_n;          // number of successor lists this job published
    uint16_t n_empty;        // empty sweeps (no ready list on any board) before it
    uint16_t n_overshoot;    // sweeps that found a stale ready bit (job >= expected)
    // Retire path split (offsets from t_acq, kNone32 = n/a):
    uint32_t d_marked;       // after MarkJobFinished (status store + n_jobs_finished)
    uint32_t d_listdone;     // after the list's jobs_finished fetch_add
    uint32_t d_clear;        // list-completing job: after DynamicFrontierClearList
    uint32_t d_total;        // after jobs_finished_total fetch_add (RetireDynamicJob end)
    uint32_t cyc_sweep;      // clock64 cycles of the successful sweep (start -> acquire)
    uint32_t cyc_sweep_fail; // ... of which spent in board probes that returned no job
    // Successful sweep split (clock64 cycles; the probe that gave the job). Each stamp
    // sits after a branch on the loaded value, so it is ordered after that load.
    uint32_t cyc_top_inuse;  // loop top -> in_use observed == 1 (W_FETCHING_JOB
                             //   release store + sb pointer load + in_use acquire load)
    uint32_t cyc_inuse_pop;  // -> DynamicFrontierPop returned a list
    uint32_t cyc_pop_fadd;   // -> next_job.fetch_add returned (job < expected)
    uint32_t cyc_fadd_acq;   // -> DeriveDynamicJob done (acquire stamp)
    uint32_t cyc_top_ptr0;   // loop top -> first board pointer loaded (ordered after the
                             //   W_FETCHING_JOB release store's fence, which that load waits on)
    uint32_t _pad[3];
};
static_assert(sizeof(JobRec) == 112, "JobRec is 112 bytes (7 x 16-byte stores)");

// One SOP issuance, written by JobIssuer thread 0 when in_use = 1 is published.
struct alignas(16) IssueRec {
    uint64_t t_src;          // source claimed (ClaimPipelineSource returned true)
    uint64_t t_graph;        // InitDynamicBatch done (root lists in the frontier)
    uint64_t t_inuse;        // in_use = 1 stored: workers may now take stage-0 jobs
    uint64_t request_id;     // this_buffer_in->request_id
    uint32_t pc;             // program pc of the source
    uint32_t n_jobs;         // jobs in this SOP instance
    uint16_t sb;
    uint16_t node_kind;
    uint16_t layer_idx;
    uint16_t n_stages;
    uint16_t n_lists;
    uint16_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(IssueRec) == 64, "IssueRec is 64 bytes");

struct Marks {
    uint32_t version;
    uint32_t n_workers;
    uint32_t job_cap;
    uint32_t issuer_cap;
    uint32_t job_count[kWorkers];  // monotone per-worker record count (owner-only)
    uint32_t issuer_count;
    uint32_t _pad[3];
    alignas(16) IssueRec issue[kIssuerCap];
    alignas(16) JobRec job[kWorkers][kJobCap];
};

}  // namespace tapid::wo

// Defined in src/core/device_side/worker/workers.cu (one TU; -rdc=true).
extern __device__ tapid::wo::Marks g_wo_marks;

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t WoNow()
{
    uint64_t t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#endif

#endif  // TAPID_WO_MARKS
#endif  // TAPID_WO_MARKS_CUH
