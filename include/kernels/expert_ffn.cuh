#ifndef KERNELS_EXPERT_FFN_CUH
#define KERNELS_EXPERT_FFN_CUH

#include "auxiliary.cuh"
#include "buffer_types.cuh"
#include "tapid/worker_op.cuh"

static constexpr uint32_t EXPERT_FFN_BK = 16u;
static constexpr size_t EXPERT_FFN_GATEUP_SMEM_BYTES =
    (EXPERT_FFN_BK * ROW_DIM_PER_BLOCK + 2u * EXPERT_FFN_BK * COL_DIM_PER_BLOCK) * sizeof(float);
static constexpr size_t EXPERT_FFN_DOWN_SMEM_BYTES =
    (EXPERT_FFN_BK * ROW_DIM_PER_BLOCK + EXPERT_FFN_BK * COL_DIM_PER_BLOCK) * sizeof(float);
static constexpr size_t EXPERT_FFN_MAX_SMEM_BYTES = EXPERT_FFN_GATEUP_SMEM_BYTES;

// ============================================================================
// Expert FFN — the two fused stages of a DeepSeek-style SwiGLU MoE expert.
//
// Decomposition (see doc/phase5_engine/DESIGN_moe_layer.md):
//   Stage 0  GateUpSwiGLU:  H = SiLU(X · Wg) ⊙ (X · Wu)     [M, d_ffn]
//   Stage 1  Down:          Y = H · Wd                       [M, d_model]
//
// Both are single-input / single-output / tile-independent at the scheduler level
// (the SwiGLU "two inputs" gate and up are both formed from X *inside* stage 0, so
// no multi-producer dependency is needed). Down depends on stage 0 by RowStripe:
// a down output tile reduces over all of d_ffn, so it needs the full H row.
//
// These cores take explicit pointers + runtime dims (K, N) and a ThreadLayout, so
// they are reusable by the daemon worker wrappers AND testable standalone without
// DeviceConfig. Tiling/threading matches the existing Gemm kernel: a 256-thread
// (16×16) block computes one ROW_DIM_PER_BLOCK × COL_DIM_PER_BLOCK output tile,
// each thread owning an 8×8 sub-tile, with BK=16 shared-memory K-blocking.
//
// Layout conventions (row-major):
//   X  : [M, K]        stride K   (K = d_model for stage 0)
//   Wg : [K, N]        stride N   (N = d_ffn   for stage 0)
//   Wu : [K, N]        stride N
//   H  : [M, N]        stride N
//   Wd : [K, N]        stride N   (K = d_ffn, N = d_model for stage 1)
//   Y  : [M, N]        stride N
// ============================================================================

// Stage 0: H[rows, cols] = SiLU(X·Wg) ⊙ (X·Wu) over the output tile
// [row_beg,row_end) × [col_beg,col_end). K = inner dim (d_model), N = H width (d_ffn).
__device__ void GateUpSwiGLUTile(
    const float* X, const float* Wg, const float* Wu, float* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t);

// Stage 1: Y[rows, cols] = H·Wd over the output tile [row_beg,row_end) × [col_beg,col_end).
// Runtime-dim GEMM. K = inner dim (d_ffn), N = Y width (d_model).
__device__ void DownTile(
    const float* H, const float* Wd, float* Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t);

__device__ bool GateUpSwiGLUBody(tapid::TileCtx& ctx);
__device__ bool DownBody(tapid::TileCtx& ctx);

#endif // KERNELS_EXPERT_FFN_CUH
