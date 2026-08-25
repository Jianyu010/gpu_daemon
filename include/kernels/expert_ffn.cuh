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
// Single-buffer sizes (one K-tile in flight).
static constexpr size_t EXPERT_FFN_GATEUP_SMEM_BYTES_1BUF =
    (EXPERT_FFN_BK * ROW_DIM_PER_BLOCK + 2u * EXPERT_FFN_BK * COL_DIM_PER_BLOCK) * sizeof(float);
static constexpr size_t EXPERT_FFN_DOWN_SMEM_BYTES_1BUF =
    (EXPERT_FFN_BK * ROW_DIM_PER_BLOCK + EXPERT_FFN_BK * COL_DIM_PER_BLOCK) * sizeof(float);
// Double-buffer sizes (two K-tiles in flight — issue #142).
static constexpr size_t EXPERT_FFN_GATEUP_SMEM_BYTES = 2u * EXPERT_FFN_GATEUP_SMEM_BYTES_1BUF;
static constexpr size_t EXPERT_FFN_DOWN_SMEM_BYTES = 2u * EXPERT_FFN_DOWN_SMEM_BYTES_1BUF;
static constexpr size_t EXPERT_FFN_MAX_SMEM_BYTES = EXPERT_FFN_GATEUP_SMEM_BYTES;

// Actual staging bytes for one instantiation (double-buffered). The FP32 case
// equals the constants above; a BF16 tile is half. Callers may reserve the max
// and use less -- the persistent worker launch does exactly that, because one
// reservation has to cover every body it might run, FP32 included.
template <typename TA, typename TG, typename TU>
__host__ __device__ constexpr size_t ExpertFfnGateUpSmemBytes()
{
    return 2u * (sizeof(TA) * EXPERT_FFN_BK * ROW_DIM_PER_BLOCK +
           (sizeof(TG) + sizeof(TU)) * EXPERT_FFN_BK * COL_DIM_PER_BLOCK);
}
template <typename TA, typename TB>
__host__ __device__ constexpr size_t ExpertFfnGateUpSmemBytes()
{
    return ExpertFfnGateUpSmemBytes<TA, TB, TB>();
}
template <typename TA, typename TB>
__host__ __device__ constexpr size_t ExpertFfnDownSmemBytes()
{
    return 2u * (sizeof(TA) * EXPERT_FFN_BK * ROW_DIM_PER_BLOCK +
           sizeof(TB) * EXPERT_FFN_BK * COL_DIM_PER_BLOCK);
}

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
// SHARED MEMORY HOLDS THE STORAGE TYPE, NOT FP32. The staged tile stays BF16 all the
// way from HBM to the point of use:
//
//     HBM (BF16) -> L2 (BF16) -> SMEM (BF16) -> register operand -> FP32 accumulator
//
// Widening at the SMEM store would keep the HBM and L2 win (that is where the
// 100 GiB -> 50 GiB lives) but throw away the SMEM half of it: twice the staging
// bytes and twice the LDS/STS traffic for the same tile. It would also foreclose the
// tensor-core path, because a bf16 mma instruction takes BF16 operands -- you cannot
// feed it an FP32 tile. Converting on the way in would have to be undone first.
//
// The accumulator is float because that is what a BF16 GEMM IS, not a compromise:
// tensor-core mma with BF16 inputs has an FP32 accumulator by hardware definition,
// and cuBLAS/CUTLASS/PyTorch all accumulate BF16 products in FP32. Accumulating in
// BF16 would lose the dot product long before the epilogue.
//
// What is still missing versus a production BF16 GEMM is the tensor core itself:
// this is plain SIMT FMA (it does not use tensor cores for FP32 either), so the
// register operands are FP32 scalars widened one element at a time rather than
// packed BF16 mma fragments. Closing that needs ldmatrix + fragment layouts, i.e.
// a kernel rewrite -- but the data path above is now the one that rewrite wants.
//
// The dynamic SMEM RESERVATION does not shrink: omni_entry is one persistent launch
// that reserves EXPERT_FFN_MAX_SMEM_BYTES for every body it may run, and the FP32
// path still needs the full amount. So this buys traffic, not occupancy, until the
// launch stops having to cover FP32 too.
// ---------------------------------------------------------------------------
template <typename TA, typename TG, typename TU, typename TC>
__device__ void GateUpSwiGLUMicroTileStridedT(
    const TA* X, const TG* Wg, const TU* Wu, TC* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N,
    uint32_t input_stride, uint32_t output_stride, uint32_t weight_stride,
    const ThreadLayout& t)
{
    const uint32_t tile_row    = row_beg;
    const uint32_t tile_col    = col_beg;
    const uint32_t tile_height = row_end - row_beg;
    const uint32_t tile_width  = col_end - col_beg;

    float accg[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};
    float accu[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    // One raw byte region carved into independently typed spans: activations, gate
    // weights and up weights may all have different storage dtypes. Each span is
    // double-buffered (issue #142): 2 * BK elements deep per dimension.
    extern __shared__ char ffn_smem[];
    TA* sA  = reinterpret_cast<TA*>(ffn_smem);
    TG* sBg = reinterpret_cast<TG*>(
        ffn_smem + 2u * sizeof(TA) * BK * ROW_DIM_PER_BLOCK);
    TU* sBu = reinterpret_cast<TU*>(
        ffn_smem + 2u * sizeof(TA) * BK * ROW_DIM_PER_BLOCK +
        2u * sizeof(TG) * BK * COL_DIM_PER_BLOCK);

    const uint32_t n_tiles = (K + BK - 1u) / BK;

    // Prologue: stage tile 0 into buffer 0.
    if (n_tiles > 0u) {
        StageTile(ROW_DIM_PER_BLOCK * BK, t,
            [&](uint32_t i) -> float {
                uint32_t m = i / BK, k = i % BK;
                uint32_t gr = tile_row + m, gk = k;
                return (m < tile_height && gk < K)
                    ? ElemLoad(X, (uint64_t)gr * input_stride + gk) : 0.f;
            },
            [&](uint32_t i, float v) { ElemStore(sA, (i % BK) * ROW_DIM_PER_BLOCK + i / BK, v); });
        StageTileU<TAPID_STAGE_UNROLL, float2>(BK * COL_DIM_PER_BLOCK, t,
            [&](uint32_t i) -> float2 {
                uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                uint32_t gk = k, gc = tile_col + n;
                bool ok = (gk < K && n < tile_width);
                return make_float2(
                    ok ? ElemLoad(Wg, (uint64_t)gk * weight_stride + gc) : 0.f,
                    ok ? ElemLoad(Wu, (uint64_t)gk * weight_stride + gc) : 0.f);
            },
            [&](uint32_t i, float2 v) {
                ElemStore(sBg, i, v.x);
                ElemStore(sBu, i, v.y);
            });
        __syncthreads();
    }

    for (uint32_t ti = 0u; ti < n_tiles; ti++) {
        const uint32_t cur  = ti & 1u;
        const uint32_t next = (ti + 1u) & 1u;
        const uint32_t k_base = ti * BK;
        const TA*  sA_cur  = sA  + cur  * BK * ROW_DIM_PER_BLOCK;
        const TG*  sBg_cur = sBg + cur  * BK * COL_DIM_PER_BLOCK;
        const TU*  sBu_cur = sBu + cur  * BK * COL_DIM_PER_BLOCK;

        // Stage next K-tile into the OTHER buffer.
        if (ti + 1u < n_tiles) {
            const uint32_t nk = (ti + 1u) * BK;
            const uint32_t a_off  = next * BK * ROW_DIM_PER_BLOCK;
            const uint32_t b_off = next * BK * COL_DIM_PER_BLOCK;
            StageTile(ROW_DIM_PER_BLOCK * BK, t,
                [&](uint32_t i) -> float {
                    uint32_t m = i / BK, k = i % BK;
                    uint32_t gr = tile_row + m, gk = nk + k;
                    return (m < tile_height && gk < K)
                        ? ElemLoad(X, (uint64_t)gr * input_stride + gk) : 0.f;
                },
                [&](uint32_t i, float v) { ElemStore(sA, a_off + (i % BK) * ROW_DIM_PER_BLOCK + i / BK, v); });
            StageTileU<TAPID_STAGE_UNROLL, float2>(BK * COL_DIM_PER_BLOCK, t,
                [&](uint32_t i) -> float2 {
                    uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    uint32_t gk = nk + k, gc = tile_col + n;
                    bool ok = (gk < K && n < tile_width);
                    return make_float2(
                        ok ? ElemLoad(Wg, (uint64_t)gk * weight_stride + gc) : 0.f,
                        ok ? ElemLoad(Wu, (uint64_t)gk * weight_stride + gc) : 0.f);
                },
                [&](uint32_t i, float2 v) {
                    ElemStore(sBg, b_off + i, v.x);
                    ElemStore(sBu, b_off + i, v.y);
                });
        }

        // Accumulate from the current buffer.
        #pragma unroll
        for (uint32_t k = 0; k < BK; k++) {
            #pragma unroll
            for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                const float a = ElemLoad(sA_cur, k * ROW_DIM_PER_BLOCK + t.y * ROW_DIM_PER_THREAD + r);
                #pragma unroll
                for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                    accg[r][c] += a * ElemLoad(sBg_cur, k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c);
                    accu[r][c] += a * ElemLoad(sBu_cur, k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c);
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
            ElemStore(H, (uint64_t)global_row * output_stride + global_col,
                      silu * accu[r][c]);
        }
    }
}

// A Job rectangle is chosen by the SOP strategy and may be wider/taller than
// the compiled shared-memory micro-tile. WorkerOP owns that SIMT subdivision.
template <typename TA, typename TG, typename TU, typename TC>
__device__ void GateUpSwiGLUTileStridedT(
    const TA* X, const TG* Wg, const TU* Wu, TC* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N,
    uint32_t input_stride, uint32_t output_stride, uint32_t weight_stride,
    const ThreadLayout& t)
{
    for (uint32_t rb = row_beg; rb < row_end; rb += ROW_DIM_PER_BLOCK) {
        const uint32_t re = min(rb + (uint32_t)ROW_DIM_PER_BLOCK, row_end);
        for (uint32_t cb = col_beg; cb < col_end; cb += COL_DIM_PER_BLOCK) {
            const uint32_t ce = min(cb + (uint32_t)COL_DIM_PER_BLOCK, col_end);
            GateUpSwiGLUMicroTileStridedT(
                X, Wg, Wu, H, rb, re, cb, ce, K, N,
                input_stride, output_stride, weight_stride, t);
            __syncthreads();
        }
    }
}

// Source-compatible convenience for expert pools, whose Wg and Wu share one dtype.
template <typename TA, typename TB, typename TC>
__device__ void GateUpSwiGLUTileStridedT(
    const TA* X, const TB* Wg, const TB* Wu, TC* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N,
    uint32_t input_stride, uint32_t output_stride, uint32_t weight_stride,
    const ThreadLayout& t)
{
    GateUpSwiGLUTileStridedT<TA, TB, TB, TC>(
        X, Wg, Wu, H, row_beg, row_end, col_beg, col_end, K, N,
        input_stride, output_stride, weight_stride, t);
}

template <typename TA, typename TG, typename TU, typename TC>
__device__ void GateUpSwiGLUTileT(
    const TA* X, const TG* Wg, const TU* Wu, TC* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t)
{
    GateUpSwiGLUTileStridedT(
        X, Wg, Wu, H, row_beg, row_end, col_beg, col_end,
        K, N, K, N, N, t);
}

template <typename TA, typename TB, typename TC>
__device__ void GateUpSwiGLUTileT(
    const TA* X, const TB* Wg, const TB* Wu, TC* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t)
{
    GateUpSwiGLUTileT<TA, TB, TB, TC>(
        X, Wg, Wu, H, row_beg, row_end, col_beg, col_end, K, N, t);
}

template <typename TA, typename TB, typename TC>
__device__ void DownMicroTileStridedT(
    const TA* Hin, const TB* Wd, TC* Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N,
    uint32_t input_stride, uint32_t output_stride, uint32_t weight_stride,
    const ThreadLayout& t)
{
    const uint32_t tile_row    = row_beg;
    const uint32_t tile_col    = col_beg;
    const uint32_t tile_height = row_end - row_beg;
    const uint32_t tile_width  = col_end - col_beg;

    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    // Double-buffered shared tiles (issue #142).
    extern __shared__ char ffn_smem[];
    TA* sA = reinterpret_cast<TA*>(ffn_smem);
    TB* sB = reinterpret_cast<TB*>(ffn_smem + 2u * sizeof(TA) * BK * ROW_DIM_PER_BLOCK);

    const uint32_t n_tiles = (K + BK - 1u) / BK;

    // Prologue: stage tile 0 into buffer 0.
    if (n_tiles > 0u) {
        StageTile(ROW_DIM_PER_BLOCK * BK, t,
            [&](uint32_t i) -> float {
                uint32_t m = i / BK, k = i % BK;
                uint32_t gr = tile_row + m, gk = k;
                return (m < tile_height && gk < K)
                    ? ElemLoad(Hin, (uint64_t)gr * input_stride + gk) : 0.f;
            },
            [&](uint32_t i, float v) { ElemStore(sA, (i % BK) * ROW_DIM_PER_BLOCK + i / BK, v); });
        StageTile(BK * COL_DIM_PER_BLOCK, t,
            [&](uint32_t i) -> float {
                uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                uint32_t gk = k, gc = tile_col + n;
                return (gk < K && n < tile_width)
                    ? ElemLoad(Wd, (uint64_t)gk * weight_stride + gc) : 0.f;
            },
            [&](uint32_t i, float v) { ElemStore(sB, i, v); });
        __syncthreads();
    }

    for (uint32_t ti = 0u; ti < n_tiles; ti++) {
        const uint32_t cur  = ti & 1u;
        const uint32_t next = (ti + 1u) & 1u;
        const uint32_t k_base = ti * BK;
        const TA* sA_cur = sA + cur * BK * ROW_DIM_PER_BLOCK;
        const TB* sB_cur = sB + cur * BK * COL_DIM_PER_BLOCK;

        // Stage next K-tile into the OTHER buffer.
        if (ti + 1u < n_tiles) {
            const uint32_t nk = (ti + 1u) * BK;
            const uint32_t a_off = next * BK * ROW_DIM_PER_BLOCK;
            const uint32_t b_off = next * BK * COL_DIM_PER_BLOCK;
            StageTile(ROW_DIM_PER_BLOCK * BK, t,
                [&](uint32_t i) -> float {
                    uint32_t m = i / BK, k = i % BK;
                    uint32_t gr = tile_row + m, gk = nk + k;
                    return (m < tile_height && gk < K)
                        ? ElemLoad(Hin, (uint64_t)gr * input_stride + gk) : 0.f;
                },
                [&](uint32_t i, float v) { ElemStore(sA, a_off + (i % BK) * ROW_DIM_PER_BLOCK + i / BK, v); });
            StageTile(BK * COL_DIM_PER_BLOCK, t,
                [&](uint32_t i) -> float {
                    uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    uint32_t gk = nk + k, gc = tile_col + n;
                    return (gk < K && n < tile_width)
                        ? ElemLoad(Wd, (uint64_t)gk * weight_stride + gc) : 0.f;
                },
                [&](uint32_t i, float v) { ElemStore(sB, b_off + i, v); });
        }

        // Accumulate from the current buffer.
        #pragma unroll
        for (uint32_t k = 0; k < BK; k++) {
            #pragma unroll
            for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                const float a = ElemLoad(sA_cur, k * ROW_DIM_PER_BLOCK + t.y * ROW_DIM_PER_THREAD + r);
                #pragma unroll
                for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                    acc[r][c] += a * ElemLoad(sB_cur, k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c);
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
            ElemStore(Y, (uint64_t)global_row * output_stride + global_col, acc[r][c]);
        }
    }
}

template <typename TA, typename TB, typename TC>
__device__ void DownTileStridedT(
    const TA* Hin, const TB* Wd, TC* Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N,
    uint32_t input_stride, uint32_t output_stride, uint32_t weight_stride,
    const ThreadLayout& t)
{
    for (uint32_t rb = row_beg; rb < row_end; rb += ROW_DIM_PER_BLOCK) {
        const uint32_t re = min(rb + (uint32_t)ROW_DIM_PER_BLOCK, row_end);
        for (uint32_t cb = col_beg; cb < col_end; cb += COL_DIM_PER_BLOCK) {
            const uint32_t ce = min(cb + (uint32_t)COL_DIM_PER_BLOCK, col_end);
            DownMicroTileStridedT(
                Hin, Wd, Y, rb, re, cb, ce, K, N,
                input_stride, output_stride, weight_stride, t);
            __syncthreads();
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
    DownTileStridedT(
        Hin, Wd, Y, row_beg, row_end, col_beg, col_end,
        K, N, K, N, N, t);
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
