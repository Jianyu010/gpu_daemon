#ifndef KERNELS_EXPERT_FFN_CUH
#define KERNELS_EXPERT_FFN_CUH

#include <cuda_bf16.h>   // __nv_bfloat16 storage + conversions (issue #71 step 5)

#include "auxiliary.cuh"
#include "buffer_types.cuh"
#include "tapid/worker_op.cuh"

// ---------------------------------------------------------------------------
// Storage-type adapters (issue #71). Storage type is a property of the OPERAND;
// compute type is always float. Every load widens and every store narrows here,
// so the GEMM body below is written once and reads identically for any dtype.
//
// BF16 conversions (not BF16 arithmetic) keep this portable: __float2bfloat16 and
// __bfloat162float exist on every arch CUDA 11+ supports, whereas native bf16 math
// needs sm_80. The A100 has it; the code does not depend on having it.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ElemLoad(const float* p, uint64_t i) { return p[i]; }
__device__ __forceinline__ float ElemLoad(const __nv_bfloat16* p, uint64_t i)
{
    return __bfloat162float(p[i]);
}
__device__ __forceinline__ void ElemStore(float* p, uint64_t i, float v) { p[i] = v; }
__device__ __forceinline__ void ElemStore(__nv_bfloat16* p, uint64_t i, float v)
{
    p[i] = __float2bfloat16(v);
}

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

// K-tile size for dynamic shared-memory blocking (matches gemm.cu). Lives here with
// the templates that use it -- it also sizes EXPERT_FFN_*_SMEM_BYTES above.
static constexpr uint32_t BK = EXPERT_FFN_BK;

// ---------------------------------------------------------------------------
// Templated tile cores. TA/TB/TC are STORAGE types (activations in / weights /
// output); the accumulator is float regardless -- BF16 storage with an FP32
// accumulator is the standard pairing, and accumulating in BF16 would lose the
// inner product long before the epilogue.
//
// Shared memory stays FP32, and the reason is structural rather than a judgement
// call: omni_entry is ONE persistent launch that reserves EXPERT_FFN_MAX_SMEM_BYTES
// of dynamic shared memory up front (device_agent.cu), and every worker running any
// body shares that single reservation. Narrowing the BF16 layout to 2 bytes would not
// shrink the reservation and would not change occupancy -- it would buy nothing.
// Lowering the launch constant instead would starve the FP32 path in the same kernel.
//
// Memory is saved where it is actually spent: BF16 operands in HBM. That is the
// 100 GiB -> 50 GiB, and it is already the case here -- addresses are computed at the
// operand's own element size and loads read 2 bytes.
//
// The accumulator is float because that is what a BF16 GEMM IS, not a compromise:
// tensor-core mma with BF16 inputs has an FP32 accumulator by hardware definition,
// and cuBLAS/CUTLASS/PyTorch all accumulate BF16 products in FP32. Accumulating in
// BF16 would lose the dot product long before the epilogue.
//
// The real performance step from here is tensor cores (bf16 mma fragments straight
// out of shared memory), which is a kernel rewrite -- this kernel is plain SIMT FMA
// and does not use tensor cores even for FP32.
// ---------------------------------------------------------------------------
template <typename TA, typename TB, typename TC>
__device__ void GateUpSwiGLUTileT(
    const TA* X, const TB* Wg, const TB* Wu, TC* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t)
{
    const uint32_t tile_row    = row_beg;
    const uint32_t tile_col    = col_beg;
    const uint32_t tile_height = row_end - row_beg;
    const uint32_t tile_width  = col_end - col_beg;

    float accg[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};
    float accu[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    extern __shared__ float smem[];
    float* sA  = smem;
    float* sBg = sA  + BK * ROW_DIM_PER_BLOCK;
    float* sBu = sBg + BK * COL_DIM_PER_BLOCK;

    for (uint32_t k_base = 0; k_base < K; k_base += BK) {

        // Load sA: X rows [tile_row, +height), cols [k_base, +BK).
        for (uint32_t i = t.linear_id; i < ROW_DIM_PER_BLOCK * BK; i += t.stride) {
            uint32_t m = i / BK;   // row within tile
            uint32_t k = i % BK;   // k within this BK block
            uint32_t global_row = tile_row + m;
            uint32_t global_k   = k_base  + k;
            sA[k * ROW_DIM_PER_BLOCK + m] =
                (m < tile_height && global_k < K) ? ElemLoad(X, (uint64_t)global_row * K + global_k) : 0.f;
        }

        // Load sBg/sBu: Wg/Wu rows [k_base, +BK), cols [tile_col, +width).
        for (uint32_t i = t.linear_id; i < BK * COL_DIM_PER_BLOCK; i += t.stride) {
            uint32_t k = i / COL_DIM_PER_BLOCK;   // k within this BK block
            uint32_t n = i % COL_DIM_PER_BLOCK;   // col within tile
            uint32_t global_k   = k_base   + k;
            uint32_t global_col = tile_col + n;
            bool ok = (global_k < K && n < tile_width);
            sBg[k * COL_DIM_PER_BLOCK + n] = ok ? ElemLoad(Wg, (uint64_t)global_k * N + global_col) : 0.f;
            sBu[k * COL_DIM_PER_BLOCK + n] = ok ? ElemLoad(Wu, (uint64_t)global_k * N + global_col) : 0.f;
        }

        __syncthreads();

        #pragma unroll
        for (uint32_t k = 0; k < BK; k++) {
            #pragma unroll
            for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                const float a = sA[k * ROW_DIM_PER_BLOCK + t.y * ROW_DIM_PER_THREAD + r];
                #pragma unroll
                for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                    accg[r][c] += a * sBg[k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c];
                    accu[r][c] += a * sBu[k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c];
                }
            }
        }

        __syncthreads();
    }

    // SwiGLU epilogue: H = SiLU(g) * u, with SiLU(g) = g / (1 + exp(-g)).
    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + t.y * ROW_DIM_PER_THREAD + r;
        if (global_row >= row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + t.x * COL_DIM_PER_THREAD + c;
            if (global_col >= col_end) continue;
            const float g    = accg[r][c];
            const float silu = g / (1.f + expf(-g));
            ElemStore(H, (uint64_t)global_row * N + global_col, silu * accu[r][c]);
        }
    }
}


template <typename TA, typename TB, typename TC>
__device__ void DownTileT(
    const TA* Hin, const TB* Wd, TC* Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t)
{
    const uint32_t tile_row    = row_beg;
    const uint32_t tile_col    = col_beg;
    const uint32_t tile_height = row_end - row_beg;
    const uint32_t tile_width  = col_end - col_beg;

    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    extern __shared__ float smem[];
    float* sA = smem;
    float* sB = sA + BK * ROW_DIM_PER_BLOCK;

    for (uint32_t k_base = 0; k_base < K; k_base += BK) {

        for (uint32_t i = t.linear_id; i < ROW_DIM_PER_BLOCK * BK; i += t.stride) {
            uint32_t m = i / BK;
            uint32_t k = i % BK;
            uint32_t global_row = tile_row + m;
            uint32_t global_k   = k_base  + k;
            sA[k * ROW_DIM_PER_BLOCK + m] =
                (m < tile_height && global_k < K) ? ElemLoad(Hin, (uint64_t)global_row * K + global_k) : 0.f;
        }

        for (uint32_t i = t.linear_id; i < BK * COL_DIM_PER_BLOCK; i += t.stride) {
            uint32_t k = i / COL_DIM_PER_BLOCK;
            uint32_t n = i % COL_DIM_PER_BLOCK;
            uint32_t global_k   = k_base   + k;
            uint32_t global_col = tile_col + n;
            sB[k * COL_DIM_PER_BLOCK + n] =
                (global_k < K && n < tile_width) ? ElemLoad(Wd, (uint64_t)global_k * N + global_col) : 0.f;
        }

        __syncthreads();

        #pragma unroll
        for (uint32_t k = 0; k < BK; k++) {
            #pragma unroll
            for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                const float a = sA[k * ROW_DIM_PER_BLOCK + t.y * ROW_DIM_PER_THREAD + r];
                #pragma unroll
                for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                    acc[r][c] += a * sB[k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c];
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + t.y * ROW_DIM_PER_THREAD + r;
        if (global_row >= row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + t.x * COL_DIM_PER_THREAD + c;
            if (global_col >= col_end) continue;
            ElemStore(Y, (uint64_t)global_row * N + global_col, acc[r][c]);
        }
    }
}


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
