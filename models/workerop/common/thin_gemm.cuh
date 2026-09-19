#ifndef TAPID_THIN_GEMM_CUH
#define TAPID_THIN_GEMM_CUH

#include <cuda_bf16.h>

#include "tapid/worker_op.cuh"   // DType and worker thread capacity

// ============================================================================
// Thin-row GEMM: the body-private kernel for GEMM-shaped WorkerOP rectangles
// with few rows per thread (issue #165 design, "Kernel migration").
//
// A job rectangle with few rows does not need the 16x16 product-of-slots
// micro-tile, the shared-memory staging, or the per K-step barriers. Every
// thread of the CTA owns one output column and one row chunk, and streams
// X[row][k] and W[k][col] straight from HBM into one accumulator per row.
//
// Capacity is compile-time, valid length is runtime:
//   * row slots RCap in {1, 2, 4, 8, 16} -- one static body each; slots past
//     the valid rows re-read the first row (always in bounds) and are never
//     committed, so only the padding up to the next power of two is paid;
//   * load depth U -- k-steps whose loads are issued per round trip. The body
//     is latency-bound per thread (one HBM round trip per outer iteration), so
//     U trades registers for speed; the table is the op_body_bench optimum
//     (2026-09-14) that stays inside the register cap without spilling;
//   * threads: a job narrower than N_THREADS_PER_WORKER hands each column
//     tpc = floor(N_THREADS_PER_WORKER / cols) threads, and each of those takes
//     one row chunk of rpt = ceil(rows / tpc) rows (ThinGemmSlotFor). Threads
//     past the job's columns or rows return at once.
//
// Accumulation is in k order from zero with the same fused a*w+acc as the
// staged 128x128 bodies, so outputs are bit-identical to them. Never mask or
// bound the inner loops by runtime lengths: the valid-row test lives only in
// the commit.
// ============================================================================

namespace tapid {

constexpr uint32_t kThinGemmMaxRows = 16u;   // rows per THREAD

// Load depth per row-slot capacity.
constexpr uint32_t kThinGemmU1 = 64u;
constexpr uint32_t kThinGemmU2 = 32u;
constexpr uint32_t kThinGemmU4 = 32u;
constexpr uint32_t kThinGemmU8 = 32u;
constexpr uint32_t kThinGemmU16 = 16u;

__host__ __device__ inline constexpr uint32_t ThinGemmThreadsPerCol(uint32_t cols)
{
    return cols == 0u ? 0u : (uint32_t)N_THREADS_PER_WORKER / cols;
}

__host__ __device__ inline constexpr bool ThinGemmEligible(uint32_t rows, uint32_t cols)
{
    return rows != 0u && cols != 0u &&
           cols <= (uint32_t)N_THREADS_PER_WORKER &&
           rows <= kThinGemmMaxRows * ThinGemmThreadsPerCol(cols);
}

// What thread `linear_id` owns inside an eligible job rectangle.
struct ThinGemmSlot {
    uint32_t col;       // absolute output column
    uint32_t row_beg;   // absolute first row of this thread's chunk
    uint32_t rows;      // valid rows in the chunk (<= kThinGemmMaxRows)
    bool active;
};

__host__ __device__ inline ThinGemmSlot ThinGemmSlotFor(
    uint32_t linear_id, uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end)
{
    const uint32_t rows = row_end - row_beg;
    const uint32_t cols = col_end - col_beg;
    const uint32_t tpc = ThinGemmThreadsPerCol(cols);
    const uint32_t rpt = (rows + tpc - 1u) / tpc;
    const uint32_t c = linear_id / tpc;
    const uint32_t r0 = (linear_id % tpc) * rpt;
    ThinGemmSlot s{};
    s.active = c < cols && r0 < rows;
    s.col = col_beg + c;
    s.row_beg = row_beg + r0;
    s.rows = s.active ? (rows - r0 < rpt ? rows - r0 : rpt) : 0u;
    return s;
}

namespace thin_detail {

__device__ __forceinline__ float Load(const float* p, uint64_t i) { return p[i]; }
__device__ __forceinline__ float Load(const __nv_bfloat16* p, uint64_t i)
{
    return __bfloat162float(p[i]);
}

// Thin kernels are force-inlined: as noinline leaves they measured 4-10x
// slower in every body -- the call boundary de-optimizes the unrolled loop.

// One weight: acc[r] = sum_k X[row_beg + r][k] * W[k][w_col], r < RCap.
template <uint32_t RCap, uint32_t U, typename TX, typename TW, typename Emit>
__device__ __forceinline__ void Column1(
    const TX* X, uint64_t in_stride, uint32_t row_beg, uint32_t rows,
    const TW* W, uint64_t w_stride, uint32_t w_col, uint32_t K, Emit& emit)
{
    uint64_t xoff[RCap];
    #pragma unroll
    for (uint32_t r = 0u; r < RCap; r++) {
        xoff[r] = (uint64_t)(r < rows ? row_beg + r : row_beg) * in_stride;
    }
    float acc[RCap] = {};
    auto step = [&](uint32_t k) {
        const float w = Load(W, (uint64_t)k * w_stride + w_col);
        #pragma unroll
        for (uint32_t r = 0u; r < RCap; r++) {
            acc[r] += Load(X, xoff[r] + k) * w;
        }
    };
    uint32_t k = 0u;
    for (; k + U <= K; k += U) {
        #pragma unroll
        for (uint32_t d = 0u; d < U; d++) step(k + d);
    }
    for (; k < K; k++) step(k);
    #pragma unroll
    for (uint32_t r = 0u; r < RCap; r++) {
        if (r < rows) emit(r, acc[r]);
    }
}

// Two weights sharing the column (GateUp): acc0/acc1 against W0/W1.
template <uint32_t RCap, uint32_t U, typename TX, typename TW0, typename TW1, typename Emit>
__device__ __forceinline__ void Column2(
    const TX* X, uint64_t in_stride, uint32_t row_beg, uint32_t rows,
    const TW0* W0, const TW1* W1, uint64_t w_stride, uint32_t w_col, uint32_t K,
    Emit& emit)
{
    uint64_t xoff[RCap];
    #pragma unroll
    for (uint32_t r = 0u; r < RCap; r++) {
        xoff[r] = (uint64_t)(r < rows ? row_beg + r : row_beg) * in_stride;
    }
    float acc0[RCap] = {};
    float acc1[RCap] = {};
    auto step = [&](uint32_t k) {
        const uint64_t wi = (uint64_t)k * w_stride + w_col;
        const float w0 = Load(W0, wi);
        const float w1 = Load(W1, wi);
        #pragma unroll
        for (uint32_t r = 0u; r < RCap; r++) {
            const float a = Load(X, xoff[r] + k);
            acc0[r] += a * w0;
            acc1[r] += a * w1;
        }
    };
    uint32_t k = 0u;
    for (; k + U <= K; k += U) {
        #pragma unroll
        for (uint32_t d = 0u; d < U; d++) step(k + d);
    }
    for (; k < K; k++) step(k);
    #pragma unroll
    for (uint32_t r = 0u; r < RCap; r++) {
        if (r < rows) emit(r, acc0[r], acc1[r]);
    }
}

}  // namespace thin_detail

// Runtime row count -> static row-slot body. `rows` must satisfy
// ThinGemmEligible. emit(r, acc) is called once per valid row r.
template <typename TX, typename TW, typename Emit>
__device__ void ThinGemmColumn(
    const TX* X, uint64_t in_stride, uint32_t row_beg, uint32_t rows,
    const TW* W, uint64_t w_stride, uint32_t w_col, uint32_t K, Emit emit)
{
    if (rows <= 1u) {
        thin_detail::Column1<1u, kThinGemmU1>(X, in_stride, row_beg, rows, W, w_stride, w_col, K, emit);
    } else if (rows <= 2u) {
        thin_detail::Column1<2u, kThinGemmU2>(X, in_stride, row_beg, rows, W, w_stride, w_col, K, emit);
    } else if (rows <= 4u) {
        thin_detail::Column1<4u, kThinGemmU4>(X, in_stride, row_beg, rows, W, w_stride, w_col, K, emit);
    } else if (rows <= 8u) {
        thin_detail::Column1<8u, kThinGemmU8>(X, in_stride, row_beg, rows, W, w_stride, w_col, K, emit);
    } else {
        thin_detail::Column1<16u, kThinGemmU16>(X, in_stride, row_beg, rows, W, w_stride, w_col, K, emit);
    }
}

// emit(r, acc0, acc1) once per valid row r.
template <typename TX, typename TW0, typename TW1, typename Emit>
__device__ void ThinGemmColumn2(
    const TX* X, uint64_t in_stride, uint32_t row_beg, uint32_t rows,
    const TW0* W0, const TW1* W1, uint64_t w_stride, uint32_t w_col, uint32_t K,
    Emit emit)
{
    if (rows <= 1u) {
        thin_detail::Column2<1u, kThinGemmU1>(X, in_stride, row_beg, rows, W0, W1, w_stride, w_col, K, emit);
    } else if (rows <= 2u) {
        thin_detail::Column2<2u, kThinGemmU2>(X, in_stride, row_beg, rows, W0, W1, w_stride, w_col, K, emit);
    } else if (rows <= 4u) {
        thin_detail::Column2<4u, kThinGemmU4>(X, in_stride, row_beg, rows, W0, W1, w_stride, w_col, K, emit);
    } else if (rows <= 8u) {
        thin_detail::Column2<8u, kThinGemmU8>(X, in_stride, row_beg, rows, W0, W1, w_stride, w_col, K, emit);
    } else {
        thin_detail::Column2<16u, kThinGemmU16>(X, in_stride, row_beg, rows, W0, W1, w_stride, w_col, K, emit);
    }
}

// Weight whose storage dtype is a runtime tag (the RuntimeInput bodies).
// Returns false, doing nothing, for a dtype the thin path does not stream.
template <typename Emit>
__device__ __forceinline__ bool ThinGemmColumnTagged(
    const float* X, uint64_t in_stride, uint32_t row_beg, uint32_t rows,
    const void* W, DType w_dtype, uint64_t w_stride, uint32_t w_col, uint32_t K,
    Emit emit)
{
    if (w_dtype == DType::BF16) {
        ThinGemmColumn(X, in_stride, row_beg, rows, static_cast<const __nv_bfloat16*>(W),
                       w_stride, w_col, K, emit);
        return true;
    }
    if (w_dtype == DType::F32) {
        ThinGemmColumn(X, in_stride, row_beg, rows, static_cast<const float*>(W),
                       w_stride, w_col, K, emit);
        return true;
    }
    return false;
}

}  // namespace tapid

#endif  // TAPID_THIN_GEMM_CUH
