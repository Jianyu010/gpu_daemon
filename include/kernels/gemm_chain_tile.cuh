#ifndef KERNELS_GEMM_CHAIN_TILE_CUH
#define KERNELS_GEMM_CHAIN_TILE_CUH

// ====================================================================
// gemm_chain_tile.cuh — ONE FP32 SGEMM tile body, shared verbatim by the
// standalone-kernel baselines and by the TAPID WorkerOP.
//
// The whole point of the experiment on this branch is to compare
// ORCHESTRATION, not arithmetic. So both sides call this exact function:
// same tile shape, same shared-memory layout, same vectorisation, same
// instruction schedule. Any wall-clock difference between "four kernel
// launches" and "one TAPID graph" is therefore scheduling, not math.
//
// Shape (classic 128x128x8 register-blocked SGEMM):
//   block   256 threads, laid out 16 x 16 (matches N_THREADS_PER_WORKER and
//           WORKER_BLOCK_X/Y so the TAPID persistent worker can host it)
//   tile    kBM x kBN = 128 x 128 output elements per block
//   thread  kTM x kTN = 8 x 8 accumulators, read as two float4 halves so
//           every shared-memory read is conflict-free
//   K-block kBK = 8, double buffered: the global loads for K-block i+1 sit in
//           registers while K-block i is being multiplied
//   smem    2 * 8 * (128 + 128) * 4 B = 16 KiB, which fits inside the
//           WORKER_OP_MAX_SMEM_BYTES (40 KiB) the persistent launch reserves
//
// Y[row, col] = sum_k X[row, k] * W[k, col]
//   X is [M, K] row-major, stride ldx
//   W is [K, N] row-major (K-major, i.e. already "transposed" the way TAPID's
//     DenseWeight layout stores a projection), stride ldw
//   Y is [M, N] row-major, stride ldy
// ====================================================================

#include <cstdint>

namespace gemm_chain {

inline constexpr uint32_t kBM      = 128u;
inline constexpr uint32_t kBN      = 128u;
inline constexpr uint32_t kBK      = 8u;
inline constexpr uint32_t kTM      = 8u;
inline constexpr uint32_t kTN      = 8u;
inline constexpr uint32_t kThreads = 256u;

// [2][kBK][kBM] for A plus [2][kBK][kBN] for B.
inline constexpr uint32_t kSmemFloats = 2u * kBK * (kBM + kBN);   // 4096
inline constexpr uint32_t kSmemBytes  = kSmemFloats * 4u;         // 16 KiB

struct TileArgs {
    const float* X;
    const float* W;
    float*       Y;
    uint32_t     ldx;
    uint32_t     ldw;
    uint32_t     ldy;
    uint32_t     K;
    uint32_t     row_beg;
    uint32_t     row_end;
    uint32_t     col_beg;
    uint32_t     col_end;
};

// `smem` must point at kSmemFloats floats of 16-byte-aligned shared memory.
// `tid` must be the 0..255 linear thread id inside the 16x16 block.
__device__ __forceinline__ void Tile(const TileArgs& a, float* smem, uint32_t tid)
{
    float* const sA = smem;                            // [2][kBK][kBM]
    float* const sB = smem + 2u * kBK * kBM;           // [2][kBK][kBN]

    const uint32_t tile_h = a.row_end - a.row_beg;     // <= kBM
    const uint32_t tile_w = a.col_end - a.col_beg;     // <= kBN

    // Staging coordinates. 256 threads x float4 covers a 128x8 A tile and an
    // 8x128 B tile in exactly one vector load each.
    const uint32_t a_row = tid >> 1;                   // 0..127
    const uint32_t a_k   = (tid & 1u) << 2u;           // 0 or 4
    const uint32_t b_k   = tid >> 5;                   // 0..7
    const uint32_t b_col = (tid & 31u) << 2u;          // 0,4,..,124

    // Compute coordinates: an 8x8 accumulator split into two float4 halves,
    // the lower half at +0 and the upper at +64, so consecutive threads read
    // consecutive float4s out of shared memory.
    const uint32_t tx = tid & 15u;
    const uint32_t ty = tid >> 4;
    const uint32_t a_lo = ty * 4u;
    const uint32_t b_lo = tx * 4u;

    float acc[kTM][kTN];
    #pragma unroll
    for (uint32_t i = 0u; i < kTM; i++) {
        #pragma unroll
        for (uint32_t j = 0u; j < kTN; j++) acc[i][j] = 0.0f;
    }

    float ra[4];
    float rb[4];

    // Global -> register for the K-block starting at kb.
    auto stage_global = [&](uint32_t kb) {
        const bool row_live = a_row < tile_h;
        if (row_live && kb + a_k + 3u < a.K) {
            const float4 v = *reinterpret_cast<const float4*>(
                a.X + (uint64_t)(a.row_beg + a_row) * a.ldx + kb + a_k);
            ra[0] = v.x; ra[1] = v.y; ra[2] = v.z; ra[3] = v.w;
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; i++) {
                ra[i] = (row_live && kb + a_k + i < a.K)
                    ? a.X[(uint64_t)(a.row_beg + a_row) * a.ldx + kb + a_k + i]
                    : 0.0f;
            }
        }
        const bool k_live = kb + b_k < a.K;
        if (k_live && b_col + 3u < tile_w) {
            const float4 v = *reinterpret_cast<const float4*>(
                a.W + (uint64_t)(kb + b_k) * a.ldw + a.col_beg + b_col);
            rb[0] = v.x; rb[1] = v.y; rb[2] = v.z; rb[3] = v.w;
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; j++) {
                rb[j] = (k_live && b_col + j < tile_w)
                    ? a.W[(uint64_t)(kb + b_k) * a.ldw + a.col_beg + b_col + j]
                    : 0.0f;
            }
        }
    };

    // Register -> shared. A is stored TRANSPOSED (k-major) so the inner loop
    // reads 128 contiguous row values for one k.
    auto commit_smem = [&](uint32_t buf) {
        float* const pa = sA + buf * kBK * kBM;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; i++) pa[(a_k + i) * kBM + a_row] = ra[i];
        float* const pb = sB + buf * kBK * kBN;
        *reinterpret_cast<float4*>(pb + b_k * kBN + b_col) =
            make_float4(rb[0], rb[1], rb[2], rb[3]);
    };

    stage_global(0u);
    commit_smem(0u);
    __syncthreads();

    uint32_t buf = 0u;
    for (uint32_t kb = 0u; kb < a.K; kb += kBK) {
        const uint32_t next = kb + kBK;
        const bool has_next = next < a.K;
        if (has_next) stage_global(next);

        const float* const pa = sA + buf * kBK * kBM;
        const float* const pb = sB + buf * kBK * kBN;
        #pragma unroll
        for (uint32_t kk = 0u; kk < kBK; kk++) {
            const float4 a0 = *reinterpret_cast<const float4*>(pa + kk * kBM + a_lo);
            const float4 a1 = *reinterpret_cast<const float4*>(pa + kk * kBM + 64u + a_lo);
            const float4 b0 = *reinterpret_cast<const float4*>(pb + kk * kBN + b_lo);
            const float4 b1 = *reinterpret_cast<const float4*>(pb + kk * kBN + 64u + b_lo);
            const float av[kTM] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float bv[kTN] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (uint32_t i = 0u; i < kTM; i++) {
                #pragma unroll
                for (uint32_t j = 0u; j < kTN; j++) acc[i][j] += av[i] * bv[j];
            }
        }

        if (has_next) {
            // Safe without a preceding barrier: every thread cleared the read
            // of buffer `buf^1` before the __syncthreads() that closed the
            // previous iteration.
            commit_smem(buf ^ 1u);
            __syncthreads();
            buf ^= 1u;
        }
    }

    // Epilogue. The two column halves are each 4 contiguous floats, so a full
    // tile writes two float4s per accumulator row.
    #pragma unroll
    for (uint32_t i = 0u; i < kTM; i++) {
        const uint32_t r = (i < 4u) ? (a_lo + i) : (64u + a_lo + (i - 4u));
        if (r >= tile_h) continue;
        float* const yr = a.Y + (uint64_t)(a.row_beg + r) * a.ldy + a.col_beg;
        #pragma unroll
        for (uint32_t half = 0u; half < 2u; half++) {
            const uint32_t c0 = half == 0u ? b_lo : (64u + b_lo);
            const uint32_t j0 = half * 4u;
            if (c0 + 3u < tile_w) {
                *reinterpret_cast<float4*>(yr + c0) = make_float4(
                    acc[i][j0], acc[i][j0 + 1u], acc[i][j0 + 2u], acc[i][j0 + 3u]);
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; j++) {
                    if (c0 + j < tile_w) yr[c0 + j] = acc[i][j0 + j];
                }
            }
        }
    }
}

}  // namespace gemm_chain

#endif  // KERNELS_GEMM_CHAIN_TILE_CUH
