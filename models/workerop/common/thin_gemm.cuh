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

// ============================================================================
// Staged thin GEMM (small-batch H2, docs/results/2026-09-29-small-batch-single-card.md).
//
// The thin body above is latency-bound PER THREAD: a thread walks its column's
// K chain with U register loads in flight, so a job costs the same whatever its
// width, and narrow column tiles just idle threads. Here ALL threads of the CTA
// stream 16-B cp.async chunks of the weight rows (and the X k-block) into a
// kThinStagedSlots-deep shared-memory ring, and each (row, col) consumer walks K
// from shared memory. Bytes in flight are bounded by shared memory, not by one
// thread's registers, so a narrow job keeps its speed and a stage can be tiled
// across every worker.
//
// Bit-identity: every output is still ONE accumulator per (row, col, weight),
// zero-initialised, updated acc += x * w in increasing k with the same operand
// conversions -- the same fused multiply-add sequence as Column1/Column2.
//
// Must be called by EVERY thread of the worker CTA (it has __syncthreads), and
// only when ThinStagedEligible() holds. BF16 weights, F32 activations.
// ============================================================================

constexpr uint32_t kThinStagedMaxRows = 4u;
constexpr uint32_t kThinStagedSlots = 8u;            // ring depth (compile-time wait count)
constexpr uint32_t kThinStagedSlotBytes = 6u * 1024u;
constexpr uint32_t kThinStagedMinKb = 8u;
constexpr uint32_t kThinStagedMaxKb = 256u;
static_assert(kThinStagedSlots * kThinStagedSlotBytes <= 48u * 1024u,
              "staged thin ring must stay inside the worker smem reservation");

// Largest power-of-two K block in [8, 256] whose slot fits and divides K;
// 0 when none does.
__host__ __device__ inline uint32_t ThinStagedKb(
    uint32_t n_weights, uint32_t rows, uint32_t cols, uint32_t K)
{
    for (uint32_t kb = kThinStagedMaxKb; kb >= kThinStagedMinKb; kb >>= 1u) {
        const uint64_t bytes = (uint64_t)n_weights * kb * cols * 2u +
                               (uint64_t)rows * kb * 4u;
        if (bytes <= kThinStagedSlotBytes && K % kb == 0u) return kb;
    }
    return 0u;
}

__host__ __device__ inline bool ThinStagedShapeOk(
    uint32_t n_weights, uint32_t rows, uint32_t cols, uint32_t K)
{
    return rows != 0u && rows <= kThinStagedMaxRows && cols != 0u &&
           cols <= (uint32_t)N_THREADS_PER_WORKER && cols % 8u == 0u &&
           rows * cols <= kThinStagedMaxRows * (uint32_t)N_THREADS_PER_WORKER &&
           ThinStagedKb(n_weights, rows, cols, K) != 0u;
}

namespace thin_detail {

__device__ __forceinline__ void CpAsync16(void* smem_dst, const void* gmem_src)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src));
}
__device__ __forceinline__ void CpAsyncCommit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void CpAsyncWaitSlotsMinus2()
{
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kThinStagedSlots - 2u));
}

__device__ __forceinline__ bool Aligned16(const void* p)
{
    return ((uintptr_t)p & 15u) == 0u;
}

}  // namespace thin_detail

// All pointer/stride alignment the 16-B copies need, plus the shape rule.
// Uniform across the CTA (depends only on job/ctx values).
template <uint32_t NW>
__device__ __forceinline__ bool ThinStagedEligible(
    const float* X, uint64_t in_stride, uint32_t rows,
    const __nv_bfloat16* const (&W)[NW], uint64_t w_stride, uint32_t w_col_beg,
    uint32_t cols, uint32_t K)
{
    if (!ThinStagedShapeOk(NW, rows, cols, K)) return false;
    if (!thin_detail::Aligned16(X) || in_stride % 4u != 0u) return false;
    if (w_stride % 8u != 0u || w_col_beg % 8u != 0u) return false;
    #pragma unroll
    for (uint32_t w = 0u; w < NW; w++) {
        if (!thin_detail::Aligned16(W[w])) return false;
    }
    return true;
}

// emit(r, c, acc) once per valid (row r, col c) of the job, acc[NW] the
// per-weight dot products; r/c are offsets from row_beg / the first column.
template <uint32_t NW, typename Emit>
__device__ __forceinline__ void ThinStagedGemm(
    const float* X, uint64_t in_stride, uint32_t row_beg, uint32_t rows,
    const __nv_bfloat16* const (&W)[NW], uint64_t w_stride, uint32_t w_col_beg,
    uint32_t cols, uint32_t K, uint32_t linear_id, Emit emit)
{
    constexpr uint32_t kThreads = (uint32_t)N_THREADS_PER_WORKER;
    constexpr uint32_t kPairsPerThread = kThinStagedMaxRows;   // rows*cols <= 4*threads
    extern __shared__ __align__(16) unsigned char thin_staged_smem[];

    const uint32_t kb = ThinStagedKb(NW, rows, cols, K);
    const uint32_t n_blocks = K / kb;
    const uint32_t w_chunks_per_row = cols / 8u;             // 16-B chunks per weight k-row
    const uint32_t w_chunks = NW * kb * w_chunks_per_row;
    const uint32_t x_chunks_per_row = kb / 4u;
    const uint32_t x_chunks = rows * x_chunks_per_row;
    // Slot layout: [NW][kb][cols] bf16, then [rows][kb] f32.
    const uint32_t w_slot_elems = NW * kb * cols;
    const uint32_t slot_bytes = w_slot_elems * 2u + rows * kb * 4u;

    auto slot_ptr = [&](uint32_t slot) {
        return thin_staged_smem + (uint64_t)slot * slot_bytes;
    };
    auto issue = [&](uint32_t block) {
        unsigned char* base = slot_ptr(block % kThinStagedSlots);
        const uint64_t k0 = (uint64_t)block * kb;
        for (uint32_t i = linear_id; i < w_chunks + x_chunks; i += kThreads) {
            if (i < w_chunks) {
                const uint32_t w = i / (kb * w_chunks_per_row);
                const uint32_t rem = i % (kb * w_chunks_per_row);
                const uint32_t k = rem / w_chunks_per_row;
                const uint32_t c8 = (rem % w_chunks_per_row) * 8u;
                thin_detail::CpAsync16(
                    base + ((uint64_t)(w * kb + k) * cols + c8) * 2u,
                    W[w] + (k0 + k) * w_stride + w_col_beg + c8);
            } else {
                const uint32_t j = i - w_chunks;
                const uint32_t r = j / x_chunks_per_row;
                const uint32_t k4 = (j % x_chunks_per_row) * 4u;
                thin_detail::CpAsync16(
                    base + (uint64_t)w_slot_elems * 2u + ((uint64_t)r * kb + k4) * 4u,
                    X + (uint64_t)(row_beg + r) * in_stride + k0 + k4);
            }
        }
    };

    // Consumer pairs p = linear_id + j*threads, (r, c) = (p / cols, p % cols).
    const uint32_t n_pairs = rows * cols;
    float acc[kPairsPerThread][NW];
    #pragma unroll
    for (uint32_t j = 0u; j < kPairsPerThread; j++) {
        #pragma unroll
        for (uint32_t w = 0u; w < NW; w++) acc[j][w] = 0.f;
    }

    #pragma unroll
    for (uint32_t s = 0u; s + 1u < kThinStagedSlots; s++) {
        if (s < n_blocks) issue(s);
        thin_detail::CpAsyncCommit();
    }
    for (uint32_t b = 0u; b < n_blocks; b++) {
        // Groups committed so far: (slots-1) + b; block b is group b.
        thin_detail::CpAsyncWaitSlotsMinus2();
        __syncthreads();   // block b visible to all; everyone is done with block b-1
        if (b + kThinStagedSlots - 1u < n_blocks) issue(b + kThinStagedSlots - 1u);
        thin_detail::CpAsyncCommit();

        const unsigned char* base = slot_ptr(b % kThinStagedSlots);
        const __nv_bfloat16* sW = reinterpret_cast<const __nv_bfloat16*>(base);
        const float* sX = reinterpret_cast<const float*>(base + (uint64_t)w_slot_elems * 2u);
        #pragma unroll
        for (uint32_t j = 0u; j < kPairsPerThread; j++) {
            const uint32_t p = linear_id + j * kThreads;
            if (p >= n_pairs) break;
            const uint32_t r = p / cols;
            const uint32_t c = p % cols;
            const float* xr = sX + (uint64_t)r * kb;
            // kb is a multiple of 8: unroll so the shared-memory loads of an
            // 8-k run issue ahead of the (serial, k-ordered) FMA chain.
            for (uint32_t k0 = 0u; k0 < kb; k0 += 8u) {
                #pragma unroll
                for (uint32_t d = 0u; d < 8u; d++) {
                    const uint32_t k = k0 + d;
                    const float a = xr[k];
                    #pragma unroll
                    for (uint32_t w = 0u; w < NW; w++) {
                        acc[j][w] += a * __bfloat162float(sW[(w * kb + k) * cols + c]);
                    }
                }
            }
        }
    }
    // Drain (only empty groups can remain) so no copy outlives the body.
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();

    #pragma unroll
    for (uint32_t j = 0u; j < kPairsPerThread; j++) {
        const uint32_t p = linear_id + j * kThreads;
        if (p >= n_pairs) break;
        emit(p / cols, p % cols, acc[j]);
    }
}

}  // namespace tapid

#endif  // TAPID_THIN_GEMM_CUH
