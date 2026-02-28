#ifndef DAEMONS_CUH
#define DAEMONS_CUH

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

__device__ Tile JobDecoder(uint32_t n_row, uint32_t n_col, uint32_t tile_col_dim, uint32_t tile_row_dim, 
    uint32_t tile_idx);

template<typename T>
__device__ T* FetchBuffer(T* buf, size_t buf_size, uint64_t max_cycle);

__device__ ScoreBoard* FetchScoreBoard(ScoreBoard* sb, size_t sb_size, uint64_t max_cycle);

__device__ bool try_enqueue(JobQueue* jq, const Job& j, ScoreBoard* sb, uint64_t retry_limit);

__device__ uint32_t InitOutBuffer(TokenInBuffer* ti, TokenOutBuffer* to);

__device__ void InitScoreboard(ScoreBoard* sb, uint32_t epoch_id);

__device__ void Termination(
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> stop_flag, 
    ScoreBoard* sb,
    DaemonStatus* ds,
    DaemonStatusFlags status,
    DaemonReturnCode code
);

__device__ void BufferCleaner(float* ref, ThreadLayout t);

__device__ void ScoreBoardResetter(ScoreBoard* sb);

__device__ bool check_all_zero(volatile uint32_t* active_workers, int n);

__device__ bool CheckJobDone(ScoreBoard* sb);

__device__ void JobIssuer(
    JobQueue* jq, // one jobqueue
    ScoreBoard* sb[], // should contain a bunch of scoreboards
    size_t sb_size,
    TokenInBuffer* ti[], // should contain 2 buffers for pingpong usage
    size_t ti_size,
    TokenOutBuffer* to[], // should also contain 2 buffers
    size_t to_size,
    DaemonStatus* ds,   // daemon self-report
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag, // now try to stop with explicit CPU flag swapping
    uint64_t max_cycle = 1410 * 1000 * 1000, // about 1s // frequency is about 1.41GHz
    uint64_t retry_limit = 100
);

__device__ void ScoreBoardWatcher(
    ScoreBoard* sb[], // should contain a bunch of scoreboards  
    size_t sb_size,
    ScoreBoardWatcherStatus* sbws,
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag
);




















#endif
