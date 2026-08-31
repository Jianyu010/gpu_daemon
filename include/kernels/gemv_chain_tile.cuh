#ifndef KERNELS_GEMV_CHAIN_TILE_CUH
#define KERNELS_GEMV_CHAIN_TILE_CUH

// ====================================================================
// gemv_chain_tile.cuh — ONE FP32 column-parallel GEMV tile body, shared
// verbatim by the standalone-kernel baselines and by the TAPID WorkerOP.
//
// The whole point of the experiment on this branch is to compare
// ORCHESTRATION, not arithmetic. So both sides call this exact function:
// same column partition, same reduction order, same instruction schedule.
// Any wall-clock difference between "four kernel launches" and "one TAPID
// graph" is therefore scheduling, not math.
//
// Shape (column-parallel GEMV, the decode regime):
//   block   256 threads, laid out 16 x 16 (matches N_THREADS_PER_WORKER and
//           WORKER_BLOCK_X/Y so the TAPID persistent worker can host it)
//   tile    one row x kTileCols output columns per block. rows = 1 (a GEMV);
//           Standard2D with rows=1 yields one row group, so every block
//           owns row 0 and a contiguous [col_beg, col_end) column range.
//   K       the full reduction length. Each block walks ALL of K for its own
//           columns -- there is no split-K here, by construction. (A real
//           optimized GEMV would partition K as well to fill the GPU; that
//           decomposition is not expressible in TAPID's rect completion ABI,
//           which supports exactly one producer per output tile. That is
//           trap (b) in the handoff, and it is the point: L0 measures the
//           split-K roofline separately, L1-L4 measure the TAPID-expressible
//           column partition.)
//   smem    none. x is one row of K floats (~32 KiB); every thread reads the
//           same x[k] each iteration, served as an L2 broadcast. Caching it
//           in shared would save 32 KiB of L2 traffic against 4 MiB of W
//           reads per 128-column tile -- not worth the carve-out coupling.
//
//   y[0, col] = sum_k x[0, k] * W[k, col]
//     X is [1, K] row-major, stride ldx  (the activation, row 0)
//     W is [K, N] row-major (K-major, i.e. already "transposed" the way
//       TAPID's DenseWeight layout stores a projection), stride ldw
//     Y is [1, N] row-major, stride ldy
//
// Bit-identical output is structural: the k loop runs 0..K-1 in the same
// order on every rung, so the float accumulation order is identical across
// L1/L2/L2i/L2d/L2x/L3/L4. L0 (split-K) reduces in a different order and is
// NOT expected to match -- it is the roofline, not a controlled rung.
// ====================================================================

#include <cstdint>

namespace gemv_chain {

// 256 threads, 16x16, matching the TAPID persistent worker block exactly so
// the body sees an identical ThreadLayout on both sides of the comparison.
inline constexpr uint32_t kThreads = 256u;

// Output-column tile width. Default 128 matches COL_DIM_PER_BLOCK so the
// stock Standard2D plan yields 8192/128 = 64 jobs per stage. The job-count
// sweep overrides COL_DIM_PER_BLOCK (and therefore this constant via the
// config) to 64/32/16, producing 128/256/512 jobs. The body handles an
// arbitrary [col_beg, col_end), so it needs no change as the tile narrows.
inline constexpr uint32_t kTileCols = 128u;

// No shared memory is used by this body. Declared for API symmetry with the
// GEMM tile (and so the bench can request the carrier's carve-out to match
// the megakernel, which the GEMM run found was worth 0.05%).
inline constexpr uint32_t kSmemFloats = 0u;
inline constexpr uint32_t kSmemBytes  = 0u;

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

// `smem` is unused (kSmemBytes = 0); the parameter exists only so the
// standalone baselines and the WorkerOP adapter can call the SAME function
// signature the GEMM tile uses, which is what makes "only orchestration
// differs" airtight. `tid` is the 0..255 linear thread id inside the 16x16
// block.
__device__ __forceinline__ void Tile(const TileArgs& a, float* /*smem*/,
                                     uint32_t tid)
{
    // GEMV: exactly one row per tile. (Standard2D with rows=1 gives one row
    // group, so row_end - row_beg is always 1 here; the general case would
    // loop rows, but this experiment is the decode regime by design.)
    const uint32_t row = a.row_beg;
    const float* const xrow = a.X + (uint64_t)row * a.ldx;
    float* const yrow = a.Y + (uint64_t)row * a.ldy;

    // Each thread owns output columns [col_beg + tid, col_beg + tid + 256, ...)
    // inside this block's column tile. For a 128-wide tile, threads 128..255
    // exit immediately; that is the honest GEMV cost of a column tile
    // narrower than the block, and it is exactly what the job-count sweep
    // exposes (narrower tile -> more jobs -> more idle threads per job).
    for (uint32_t c = a.col_beg + tid; c < a.col_end; c += kThreads) {
        float acc = 0.0f;
        const float* wcol = a.W + (uint64_t)c;                 // W[0, c]
        // Reduction over the full K, in index order. Same order on every
        // rung -> bit-identical accumulation across L1..L4.
        #pragma unroll 8
        for (uint32_t k = 0u; k < a.K; ++k) {
            acc += xrow[k] * wcol[(uint64_t)k * a.ldw];
        }
        yrow[c] = acc;
    }
}

}  // namespace gemv_chain

#endif  // KERNELS_GEMV_CHAIN_TILE_CUH
