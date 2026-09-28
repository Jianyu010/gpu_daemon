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
// Staged thin GEMM (small-batch H2 v5, docs/results/2026-09-29-small-batch-single-card.md).
//
// The thin body above is latency-bound PER THREAD: a thread walks its column's
// K chain with U register loads in flight, so a job costs the same whatever its
// width and a T<=4 stage cannot use more workers by narrowing its columns.
// Here the CTA is warp-specialised:
//   * warps 0..1 CONSUME: thread t owns columns t, t+64, t+128, t+192 of the job,
//     every row (<= kThinStagedMaxRows) and every weight -- ONE accumulator per
//     (row, col, weight), zero-initialised, updated acc += x * w in increasing k
//     with the same operand conversions as Column1/Column2, so outputs are
//     bit-identical to the thin and micro-tile paths;
//   * warps 2..7 PRODUCE: 16-B cp.async chunks of the weight k-rows and of the X
//     k-block into a shared-memory ring; each producer thread signals the slot's
//     `full` mbarrier with cp.async.mbarrier.arrive.noinc, consumers release the
//     slot through its `empty` mbarrier.
// The copy rate scales with the number of issuing warps and the consumer's
// k-chain (~4.7 cycles/k) hides underneath it (stream_probe v4-v7).
//
// Must be called by EVERY thread of the worker CTA, and only when
// ThinStagedEligible() holds. BF16 weights, F32 activations.
// ============================================================================

constexpr uint32_t kThinStagedMaxRows = 16u;
constexpr uint32_t kThinStagedConsumerThreads = 64u;
// One column per consumer thread: per-job time grows with columns per consumer
// thread (op_body_bench v5b: down 1x48 155 us, 1x120 353 us, 1x256 949 us vs
// thin 352 us), so the staged path only pays for jobs <= 64 columns wide.
constexpr uint32_t kThinStagedColsPerThread = 1u;
constexpr uint32_t kThinStagedMaxCols =
    kThinStagedConsumerThreads * kThinStagedColsPerThread;       // 64
constexpr uint32_t kThinStagedHeaderBytes = 256u;                 // mbarriers
constexpr uint32_t kThinStagedRingBytes = 48u * 1024u - kThinStagedHeaderBytes;
constexpr uint32_t kThinStagedMinSlots = 3u;
constexpr uint32_t kThinStagedMaxSlots = 8u;
constexpr uint32_t kThinStagedMinKb = 16u;
constexpr uint32_t kThinStagedMaxKb = 256u;
static_assert(kThinStagedHeaderBytes + kThinStagedRingBytes <= 48u * 1024u,
              "staged thin ring must stay inside the worker smem reservation");
static_assert((uint32_t)N_THREADS_PER_WORKER > kThinStagedConsumerThreads + 32u,
              "staged thin GEMM needs producer warps");

// Consumer template bucket for a job's row count (1, 2, 3, 4, 8, 16). A slot
// reserves X space for the whole bucket so a bucket row past `rows` reads
// (unused) ring bytes inside its own slot.
__host__ __device__ inline uint32_t ThinStagedRowBucket(uint32_t rows)
{
    return rows <= 4u ? rows : (rows <= 8u ? 8u : 16u);
}

__host__ __device__ inline uint32_t ThinStagedSlotBytes(
    uint32_t n_weights, uint32_t rows, uint32_t cols, uint32_t kb)
{
    return n_weights * kb * cols * 2u + ThinStagedRowBucket(rows) * kb * 4u;
}

// Largest power-of-two K block in [16, 256] that divides K and leaves at least
// kThinStagedMinSlots slots in the ring; 0 when none does.
__host__ __device__ inline uint32_t ThinStagedKb(
    uint32_t n_weights, uint32_t rows, uint32_t cols, uint32_t K)
{
    for (uint32_t kb = kThinStagedMaxKb; kb >= kThinStagedMinKb; kb >>= 1u) {
        if (K % kb != 0u) continue;
        if (ThinStagedSlotBytes(n_weights, rows, cols, kb) * kThinStagedMinSlots <=
            kThinStagedRingBytes) return kb;
    }
    return 0u;
}

__host__ __device__ inline bool ThinStagedShapeOk(
    uint32_t n_weights, uint32_t rows, uint32_t cols, uint32_t K)
{
    return rows != 0u && rows <= kThinStagedMaxRows && cols != 0u &&
           cols <= kThinStagedMaxCols && cols % 8u == 0u &&
           ThinStagedKb(n_weights, rows, cols, K) != 0u;
}

namespace thin_detail {

__device__ __forceinline__ uint32_t SmemU32(const void* p)
{
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void CpAsync16(void* smem_dst, const void* gmem_src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(SmemU32(smem_dst)), "l"(gmem_src) : "memory");
}
__device__ __forceinline__ void MbarInit(uint64_t* b, uint32_t count)
{
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(SmemU32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void MbarInval(uint64_t* b)
{
    asm volatile("mbarrier.inval.shared.b64 [%0];\n" :: "r"(SmemU32(b)) : "memory");
}
__device__ __forceinline__ void MbarArrive(uint64_t* b)
{
    asm volatile("{ .reg .b64 st; mbarrier.arrive.shared.b64 st, [%0]; }\n"
                 :: "r"(SmemU32(b)) : "memory");
}
__device__ __forceinline__ void MbarCpAsyncArrive(uint64_t* b)
{
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n"
                 :: "r"(SmemU32(b)) : "memory");
}
__device__ __forceinline__ void MbarWait(uint64_t* b, uint32_t parity)
{
    uint32_t done = 0u;
    do {
        asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2;"
                     " selp.u32 %0, 1, 0, p; }\n"
                     : "=r"(done) : "r"(SmemU32(b)), "r"(parity) : "memory");
    } while (done == 0u);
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

namespace thin_detail {

// One consumer thread, one column c, RR rows, NW weights over a staged block:
// acc[r][w] += X[r][k] * W[w][k][c] for k = 0..kb-1 in order. X is read as
// float4 per 4 k (broadcast), W by a pointer stepped one k-row at a time.
template <uint32_t RR, uint32_t NW>
__device__ __forceinline__ void StagedConsumeColumn(
    const __nv_bfloat16* sW, const float* sX, uint32_t kb, uint32_t cols,
    uint32_t c, float (&acc)[RR][NW])
{
    const __nv_bfloat16* wp = sW + c;
    const uint32_t w_plane = kb * cols;
    for (uint32_t k4 = 0u; k4 < kb; k4 += 4u) {
        float4 xv[RR];
        #pragma unroll
        for (uint32_t r = 0u; r < RR; r++)
            xv[r] = *reinterpret_cast<const float4*>(sX + r * kb + k4);
        #pragma unroll
        for (uint32_t d = 0u; d < 4u; d++) {
            float wv[NW];
            #pragma unroll
            for (uint32_t w = 0u; w < NW; w++)
                wv[w] = __bfloat162float(wp[w * w_plane + d * cols]);
            #pragma unroll
            for (uint32_t r = 0u; r < RR; r++) {
                const float a = d == 0u ? xv[r].x : d == 1u ? xv[r].y
                              : d == 2u ? xv[r].z : xv[r].w;
                #pragma unroll
                for (uint32_t w = 0u; w < NW; w++) acc[r][w] += a * wv[w];
            }
        }
        wp += 4u * cols;
    }
}

}  // namespace thin_detail

// emit(r, c, acc) once per valid (row r, col c) of the job, acc[NW] the
// per-weight dot products; r/c are offsets from row_beg / the first column.
template <uint32_t RR, uint32_t NW, typename Emit>
__device__ __forceinline__ void ThinStagedGemmRows(
    const float* X, uint64_t in_stride, uint32_t row_beg, uint32_t rows,
    const __nv_bfloat16* const (&W)[NW], uint64_t w_stride, uint32_t w_col_beg,
    uint32_t cols, uint32_t K, uint32_t linear_id, Emit emit)
{
    constexpr uint32_t kThreads = (uint32_t)N_THREADS_PER_WORKER;
    // Buckets of >= 8 rows split each column's rows over two consumer thread
    // groups (4 consumer warps), halving the per-thread k-chain work.
    constexpr uint32_t kRowGroups = RR >= 8u ? 2u : 1u;
    constexpr uint32_t kCons = kThinStagedConsumerThreads * kRowGroups;
    constexpr uint32_t kProd = kThreads - kCons;
    constexpr uint32_t kR = RR / kRowGroups;   // rows per consumer thread
    static_assert(kThinStagedColsPerThread == 1u, "one column per consumer thread");
    extern __shared__ __align__(16) unsigned char thin_staged_smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(thin_staged_smem);
    uint64_t* empty = full + kThinStagedMaxSlots;
    unsigned char* ring = thin_staged_smem + kThinStagedHeaderBytes;

    const uint32_t kb = ThinStagedKb(NW, rows, cols, K);
    const uint32_t slot_bytes = ThinStagedSlotBytes(NW, rows, cols, kb);
    uint32_t n_slots = kThinStagedRingBytes / slot_bytes;
    if (n_slots > kThinStagedMaxSlots) n_slots = kThinStagedMaxSlots;
    const uint32_t n_blocks = K / kb;
    const uint32_t w_slot_elems = NW * kb * cols;

    if (linear_id == 0u) {
        for (uint32_t s = 0u; s < n_slots; s++) {
            thin_detail::MbarInit(&full[s], kProd);
            thin_detail::MbarInit(&empty[s], kCons);
        }
    }
    __syncthreads();

    // Consumer thread -> (column c, row group g): rows [g*kR, g*kR + kR).
    const uint32_t c = linear_id % kThinStagedConsumerThreads;
    const uint32_t r_off = (linear_id / kThinStagedConsumerThreads) * kR;
    float acc[kR][NW];
    #pragma unroll
    for (uint32_t r = 0u; r < kR; r++)
        #pragma unroll
        for (uint32_t w = 0u; w < NW; w++) acc[r][w] = 0.f;

    if (linear_id >= kCons) {
        // Producer: chunks of block b into slot b % n_slots.
        const uint32_t p = linear_id - kCons;
        const uint32_t w_chunks_per_row = cols / 8u;
        const uint32_t w_chunks_per_w = kb * w_chunks_per_row;
        const uint32_t w_chunks = NW * w_chunks_per_w;
        const uint32_t x_chunks_per_row = kb / 4u;
        const uint32_t total = w_chunks + rows * x_chunks_per_row;
        for (uint32_t b = 0u; b < n_blocks; b++) {
            const uint32_t s = b % n_slots;
            if (b >= n_slots) thin_detail::MbarWait(&empty[s], ((b / n_slots) - 1u) & 1u);
            unsigned char* base = ring + (uint64_t)s * slot_bytes;
            const uint64_t k0 = (uint64_t)b * kb;
            for (uint32_t i = p; i < total; i += kProd) {
                if (i < w_chunks) {
                    const uint32_t w = i / w_chunks_per_w;
                    const uint32_t rem = i - w * w_chunks_per_w;
                    const uint32_t k = rem / w_chunks_per_row;
                    const uint32_t c8 = (rem - k * w_chunks_per_row) * 8u;
                    thin_detail::CpAsync16(
                        base + ((uint64_t)(w * kb + k) * cols + c8) * 2u,
                        W[w] + (k0 + k) * w_stride + w_col_beg + c8);
                } else {
                    const uint32_t j = i - w_chunks;
                    const uint32_t r = j / x_chunks_per_row;
                    const uint32_t k4 = (j - r * x_chunks_per_row) * 4u;
                    thin_detail::CpAsync16(
                        base + (uint64_t)w_slot_elems * 2u + ((uint64_t)r * kb + k4) * 4u,
                        X + (uint64_t)(row_beg + r) * in_stride + k0 + k4);
                }
            }
            thin_detail::MbarCpAsyncArrive(&full[s]);
        }
        asm volatile("cp.async.wait_all;\n" ::: "memory");
    } else {
        // Consumer: column c, rows r_off.., every weight, k order.
        for (uint32_t b = 0u; b < n_blocks; b++) {
            const uint32_t s = b % n_slots;
            thin_detail::MbarWait(&full[s], (b / n_slots) & 1u);
            const unsigned char* base = ring + (uint64_t)s * slot_bytes;
            const __nv_bfloat16* sW = reinterpret_cast<const __nv_bfloat16*>(base);
            const float* sX = reinterpret_cast<const float*>(base + (uint64_t)w_slot_elems * 2u);
            if (c < cols)
                thin_detail::StagedConsumeColumn<kR, NW>(sW, sX + r_off * kb, kb, cols, c, acc);
            thin_detail::MbarArrive(&empty[s]);
        }
    }
    __syncthreads();
    if (linear_id == 0u) {
        for (uint32_t s = 0u; s < n_slots; s++) {
            thin_detail::MbarInval(&full[s]);
            thin_detail::MbarInval(&empty[s]);
        }
    }
    if (linear_id < kCons && c < cols) {
        #pragma unroll
        for (uint32_t r = 0u; r < kR; r++) {
            if (r_off + r < rows) emit(r_off + r, c, acc[r]);
        }
    }
}

// The >= 8-row buckets (T = 5..16) are kept out of line so their larger
// bodies do not change code generation of the inlined rows <= 4 path.
template <uint32_t RR, uint32_t NW, typename Emit>
__device__ __noinline__ void ThinStagedGemmRowsOutOfLine(
    const float* X, uint64_t in_stride, uint32_t row_beg, uint32_t rows,
    const __nv_bfloat16* const (&W)[NW], uint64_t w_stride, uint32_t w_col_beg,
    uint32_t cols, uint32_t K, uint32_t linear_id, Emit emit)
{
    ThinStagedGemmRows<RR, NW>(X, in_stride, row_beg, rows, W, w_stride, w_col_beg,
                               cols, K, linear_id, emit);
}

// emit(r, c, acc) once per valid (row r, col c) of the job, acc[NW] the
// per-weight dot products; r/c are offsets from row_beg / the first column.
template <uint32_t NW, typename Emit>
__device__ __forceinline__ void ThinStagedGemm(
    const float* X, uint64_t in_stride, uint32_t row_beg, uint32_t rows,
    const __nv_bfloat16* const (&W)[NW], uint64_t w_stride, uint32_t w_col_beg,
    uint32_t cols, uint32_t K, uint32_t linear_id, Emit emit)
{
    // Row count as a template for the consumer's float4 X loads. Rows 5..8 and
    // 9..16 run the 8-/16-row body: slots past `rows` read unstaged ring bytes
    // into accumulators that are never emitted.
    if (rows == 1u)       ThinStagedGemmRows<1u, NW>(X, in_stride, row_beg, rows, W, w_stride, w_col_beg, cols, K, linear_id, emit);
    else if (rows == 2u)  ThinStagedGemmRows<2u, NW>(X, in_stride, row_beg, rows, W, w_stride, w_col_beg, cols, K, linear_id, emit);
    else if (rows == 3u)  ThinStagedGemmRows<3u, NW>(X, in_stride, row_beg, rows, W, w_stride, w_col_beg, cols, K, linear_id, emit);
    else if (rows == 4u)  ThinStagedGemmRows<4u, NW>(X, in_stride, row_beg, rows, W, w_stride, w_col_beg, cols, K, linear_id, emit);
    else if (rows <= 8u)  ThinStagedGemmRowsOutOfLine<8u, NW>(X, in_stride, row_beg, rows, W, w_stride, w_col_beg, cols, K, linear_id, emit);
    else                  ThinStagedGemmRowsOutOfLine<16u, NW>(X, in_stride, row_beg, rows, W, w_stride, w_col_beg, cols, K, linear_id, emit);
}

}  // namespace tapid

#endif  // TAPID_THIN_GEMM_CUH
