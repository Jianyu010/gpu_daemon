#ifndef SCHEDULER_DAEMONS_CUH
#define SCHEDULER_DAEMONS_CUH

#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>

#include "buffer_types.cuh"
#include "auxiliary.cuh"
#include "device_config.cuh"

// Step 3 — SOP ping-pong scratch lifetime over the bound ReservedSet (issue half /
// SBW completion half). Never touches the global work-pool ring.
__device__ bool ClaimScratchFromReserved(ScoreBoard* sb, DataBlock* source, DataBlock* sink,
                                        uint32_t n_scratch, float** scratch_mats,
                                        DataBlock** scratch_blocks = nullptr);
__device__ void ReleaseScratchToSpare(ScoreBoard* sb);
// Slot of a ScoreBoard in d_config.sb[]; 0xFFFFFFFF when it is not one of them.
__device__ uint32_t ScoreBoardIndexOf(const ScoreBoard* sb);

// Step 3 substrate pull-forward (2026-07-07) — PINNED held-source lease registry. The
// substrate primitive (SubstrateClaimPinned/SubstrateReleasePinned) lives in
// data_substrate.cuh; these are the per-pc "held across firings" open/close/find over
// the real work pool. OpenPinnedSource is idempotent (same pc → reuse, no re-claim).
static const uint32_t MAX_PINNED_SLOTS = 2;
struct PinnedSourceSlot {
    uint32_t   pc;                       // INVALID_PC = free slot
    DataBlock* slabs[M_MAX];
    uint32_t   n_pinned;
};
__device__ void InitPinnedSourcesOnce();
__device__ PinnedSourceSlot* FindPinnedSource(uint32_t pc);
__device__ PinnedSourceSlot* OpenPinnedSource(uint32_t pc, uint32_t n_pinned);
__device__ void ClosePinnedSource(uint32_t pc);

template<typename T>
__device__ T* FetchBuffer(T* buf[], size_t buf_size,
                          BufferStatus old_status, BufferStatus new_status,
                          uint32_t* cursor);

__device__ void BufferCleaner(float* ref, ThreadLayout t);
__device__ void ScoreBoardResetter(ScoreBoard* sb);
__device__ bool check_all_zero(volatile uint32_t* active_workers, int n);
__device__ bool CheckJobDone(ScoreBoard* sb);
__device__ uint32_t InitOutBuffer(DataBlock* ti, DataBlock* to);
// COLLECTIVE over the JobIssuer CTA (issue #122): the 6144-store scoreboard reset
// is spread across the block, so every thread must reach this call.
__device__ void InitScoreboard(ScoreBoard* sb, int32_t epoch_id, DataBlock* input,
    DataBlock* output, const StageDirective* stages, uint32_t n_stages,
    const uint32_t* stage_n_tiles, const uint32_t* stage_tile_rows,
    const uint32_t* stage_tile_cols, uint32_t n_jobs_total, ThreadLayout t);

// Device-state helpers — all device state accessed via d_config
__device__ ScoreBoard* FetchScoreBoard();
__device__ ScoreBoard* FetchScoreBoardForPipeline(uint32_t n_stages);
#ifdef TAPID_TEST_CORE_PROFILE
__device__ bool try_enqueue(const Job& j, ScoreBoard* sb, uint64_t retry_limit,
    JobQueue* jq, CoreEnqueueProbe* profile_probe, uint32_t profile_queue_id);
__device__ bool try_enqueue_without_publish(const Job& j, uint64_t retry_limit,
    JobQueue* jq, CoreEnqueueProbe* profile_probe, uint32_t profile_queue_id);
#else
__device__ bool try_enqueue(const Job& j, ScoreBoard* sb, uint64_t retry_limit, JobQueue* jq);
__device__ bool try_enqueue_without_publish(const Job& j, uint64_t retry_limit, JobQueue* jq);
#endif
__device__ void Termination(ScoreBoard* sb, DaemonStatusFlags status, DaemonReturnCode code);
__device__ bool CheckJobDoneWithDebug(ScoreBoard* sb);

// Zero-arg daemon entry points — all state via d_config
__device__ void JobIssuer();
__device__ void ScoreBoardWatcher();
__device__ void JobPromoter();


















#endif
