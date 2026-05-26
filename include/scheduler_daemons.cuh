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

// Pure-computation helpers — take only local/mathematical args, no device-state
__device__ bool JobDecoder(uint32_t n_row, uint32_t n_col, uint32_t tile_col_dim, uint32_t tile_row_dim,
    uint32_t tile_idx, Tile& tile, const uint32_t n_tiles);

template<typename T>
__device__ T* FetchBuffer(T* buf[], size_t buf_size,
                          BufferStatus old_status, BufferStatus new_status,
                          uint32_t* cursor);

__device__ void BufferCleaner(float* ref, ThreadLayout t);
__device__ void ScoreBoardResetter(ScoreBoard* sb);
__device__ bool check_all_zero(volatile uint32_t* active_workers, int n);
__device__ bool CheckJobDone(ScoreBoard* sb);
__device__ uint32_t InitOutBuffer(TokenInBuffer* ti, TokenOutBuffer* to);
__device__ void InitScoreboard(ScoreBoard* sb, int32_t epoch_id, TokenInBuffer* input,
    TokenOutBuffer* output, const StageDirective* stages, uint32_t n_stages,
    uint32_t n_tiles_total, uint32_t tile_rows, uint32_t tile_cols);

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
