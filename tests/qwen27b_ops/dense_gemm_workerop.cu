// tests/qwen27b_ops/dense_gemm_workerop.cu
//
// DenseGemm WorkerOP for the Qwen3.6-27B port (Intern B, task B3).
//
// Descriptor-driven runtime-dim GEMM: Y = X · W with W already in TAPID's
// K-major [in, out] layout (see golden_cases.py §"WEIGHT LAYOUT"). This is the
// workhorse behind every QKV / o_proj / in_proj_* instance — distinct tile_k /
// tile_n at issue time, one body.
//
// Kernel-developer surface: this TU includes ONLY public `tapid/*.cuh` headers
// plus the frozen contract header `models/qwen27b_contract.cuh`. It must keep
// passing `bash tests/sdk_boundary_lint.sh --extra-dropin-dir tests/qwen27b_ops`.
//
// NOTE: issue #70 — `tapid/worker_op.cuh` uses `printf` without `<cstdio>`, so a
// minimal SDK-only TU fails to compile until that core fix lands. The include
// below is the documented workaround; remove it once #70 is merged.
#include <cstdio>

#include "tapid/worker_op.cuh"
#include "models/qwen27b_contract.cuh"

namespace {

// K-tile size for shared-memory K-blocking. Matches the BK the in-tree GEMM and
// the expert-FFN bodies use: sA[BK][ROW_DIM_PER_BLOCK] + sB[BK][COL_DIM_PER_BLOCK]
//   = 2 * 16 * 128 * 4 B = 16 KB per worker block, which fits comfortably under
// the runner's kDefaultSmemBytes reservation (EXPERT_FFN_MAX_SMEM_BYTES, the
// gateup reservation = 24 KB), so no smem_bytes override is needed in the
// kKernels row. The 16 is also the value the production persistent launch
// reserves, so "passes kdev.sh" implies "has the shared memory it will get".
constexpr uint32_t kBK = 16u;

// Y[rows, cols] = X · W over the output tile [row_beg,row_end) × [col_beg,col_end).
// K = inner dim, N = output width. X is [M, K] row-major; W is K-major
// ([K, N], stride N) — the golden stores it already-transposed under *_kmajor.
//
// Tiling/threading matches the in-tree GEMM and the expert-FFN bodies: a
// 256-thread (16×16) block computes one ROW_DIM_PER_BLOCK × COL_DIM_PER_BLOCK
// output tile, each thread owning an 8×8 sub-tile, with BK=16 shared-memory
// K-blocking. Partial tiles (M not a multiple of ROW_DIM_PER_BLOCK, which the
// tiny tier exercises with M=37) are handled by the row/col guards on load and
// store — out-of-range rows/cols read 0 and are never written.
__device__ bool DenseGemmBody(tapid::TileCtx& ctx)
{
    if (ctx.in(0) == nullptr || ctx.weight(0) == nullptr || ctx.out() == nullptr ||
        ctx.K == 0u || ctx.N == 0u) {
        return false;
    }

    const float* X   = ctx.in(0);
    const float* W   = ctx.weight(0);
    float*       Y   = ctx.out();
    const uint32_t K = ctx.K;
    const uint32_t N = ctx.N;
    const ThreadLayout& t = ctx.tl;

    const uint32_t tile_row    = ctx.row_beg;
    const uint32_t tile_col    = ctx.col_beg;
    const uint32_t tile_height = ctx.row_end - ctx.row_beg;
    const uint32_t tile_width  = ctx.col_end - ctx.col_beg;

    // Per-thread 8×8 output accumulator (zero-initialised).
    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    // Shared tiles: sA is transposed for coalesced access during accumulation
    // (indexed [k-within-BK][row-within-tile]); sB is [k-within-BK][col-within-tile].
    extern __shared__ float smem[];
    float* sA = smem;
    float* sB = sA + kBK * ROW_DIM_PER_BLOCK;

    for (uint32_t k_base = 0; k_base < K; k_base += kBK) {

        // Load sA: X rows [tile_row, +height), cols [k_base, +kBK).
        for (uint32_t i = t.linear_id; i < ROW_DIM_PER_BLOCK * kBK; i += t.stride) {
            uint32_t m = i / kBK;          // row within tile
            uint32_t k = i % kBK;          // k within this kBK block
            uint32_t global_row = tile_row + m;
            uint32_t global_k   = k_base  + k;
            sA[k * ROW_DIM_PER_BLOCK + m] =
                (m < tile_height && global_k < K)
                    ? X[(uint64_t)global_row * K + global_k] : 0.f;
        }

        // Load sB: W rows [k_base, +kBK), cols [tile_col, +width). W is K-major
        // (stride N), so W[global_k * N + global_col].
        for (uint32_t i = t.linear_id; i < kBK * COL_DIM_PER_BLOCK; i += t.stride) {
            uint32_t k = i / COL_DIM_PER_BLOCK;   // k within this kBK block
            uint32_t n = i % COL_DIM_PER_BLOCK;   // col within tile
            uint32_t global_k   = k_base   + k;
            uint32_t global_col = tile_col + n;
            sB[k * COL_DIM_PER_BLOCK + n] =
                (global_k < K && n < tile_width)
                    ? W[(uint64_t)global_k * N + global_col] : 0.f;
        }

        __syncthreads();

        // Accumulate this K-tile.
        #pragma unroll
        for (uint32_t k = 0; k < kBK; k++) {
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

    // Write output tile (pure assign — B3 has no residual carrier).
    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + t.y * ROW_DIM_PER_THREAD + r;
        if (global_row >= ctx.row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + t.x * COL_DIM_PER_THREAD + c;
            if (global_col >= ctx.col_end) continue;
            Y[(uint64_t)global_row * ctx.out_stride + global_col] = acc[r][c];
        }
    }
    return true;
}

}  // namespace

// The descriptor is FROZEN in the contract header §4 (do not edit it here):
//   {1 input, 1 weight, RowStripe, GemmLike}
// RowStripe: the next stage waits for all columns of the row (a GEMM output
//   tile must be complete before anything consumes it).
// GemmLike: distinct in/out width — cols = tile_n (output), K = tile_k (inner).
REGISTER_WORKER_OP(qwen27b_dense_gemm,
                   qwen27b::op::DenseGemm,
                   DenseGemmBody,
                   qwen27b::desc::DenseGemm);
