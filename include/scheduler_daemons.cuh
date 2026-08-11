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

// Pure-computation helpers — take only local/mathematical args, no device-state.
// RowStripe1D keeps the existing row chunk while making the column tile span
// the complete logical width, so a reduction has exactly one column owner.
__host__ __device__ inline uint32_t DirectiveTileColDim(
    DirectiveType directive, uint32_t n_col)
{
    return (directive == DirectiveType::RowStripe1D && n_col != 0u)
               ? n_col
               : (uint32_t)COL_DIM_PER_BLOCK;
}

__host__ __device__ inline uint32_t DirectiveTileColCount(
    DirectiveType directive, uint32_t n_col)
{
    if (n_col == 0u) return 0u;
    const uint32_t tile_col_dim = DirectiveTileColDim(directive, n_col);
    return (n_col + tile_col_dim - 1u) / tile_col_dim;
}

__device__ bool JobDecoder(uint32_t n_row, uint32_t n_col, uint32_t tile_col_dim, uint32_t tile_row_dim,
    uint32_t tile_idx, Tile& tile, const uint32_t n_tiles);

// Step 3 — closed 5a tile-strategy hook dispatch (hook id selected from the SOP
// descriptor via SelectTileHook; DESIGN_step3 §9B / D3.4). BatchContext pins the
// A0 hook ABI for the 5b data-dependent hooks; Single2D ignores it.
__device__ uint32_t SopComputeTotalTile(TileHookId hook, const BatchContext* batch_ctx,
    DirectiveType directive, uint32_t n_row, uint32_t n_col);
__device__ bool SopJobDecoder(TileHookId hook, const BatchContext* batch_ctx,
    DirectiveType directive, uint32_t n_row, uint32_t n_col,
    uint32_t tile_idx, uint32_t n_tiles, Tile& tile);

// Step 3 — SOP ping-pong scratch lifetime over the bound ReservedSet (issue half /
// SBW completion half). Never touches the global work-pool ring.
__device__ bool ClaimScratchFromReserved(ScoreBoard* sb, DataBlock* source, DataBlock* sink,
    uint32_t n_scratch, float** scratch_mats);
__device__ void ReleaseScratchToSpare(ScoreBoard* sb);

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
__device__ void InitScoreboard(ScoreBoard* sb, int32_t epoch_id, DataBlock* input,
    DataBlock* output, const StageDirective* stages, uint32_t n_stages,
    const uint32_t* stage_n_tiles, const uint32_t* stage_tile_rows,
    const uint32_t* stage_tile_cols, uint32_t n_jobs_total);

// Device-state helpers — all device state accessed via d_config
__device__ ScoreBoard* FetchScoreBoard();
__device__ ScoreBoard* FetchScoreBoardForPipeline(uint32_t n_stages);
__device__ bool try_enqueue(const Job& j, ScoreBoard* sb, uint64_t retry_limit, JobQueue* jq);
__device__ bool try_enqueue_without_publish(const Job& j, uint64_t retry_limit, JobQueue* jq);
__device__ void Termination(ScoreBoard* sb, DaemonStatusFlags status, DaemonReturnCode code);
__device__ bool CheckJobDoneWithDebug(ScoreBoard* sb);

// Zero-arg daemon entry points — all state via d_config
__device__ void JobIssuer();
__device__ void ScoreBoardWatcher();


















#endif
