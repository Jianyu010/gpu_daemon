// models/workerop/qwen3_6_27b_dense/dense_gemm_workerop.cu
//
// DenseGemm WorkerOP for the Qwen3.6-27B port (Intern B, task B3).
//
// Descriptor-driven runtime-dim GEMM: Y = X · W with W already in TAPID's
// K-major [in, out] layout (see golden_cases.py §"WEIGHT LAYOUT"). This is the
// workhorse behind every QKV / o_proj / in_proj_* instance — distinct tile_k /
// tile_n at issue time, one body.
//
// Kernel-developer surface: this TU includes ONLY public `tapid/*.cuh` headers
// plus the frozen contract header `models/model_assembly/qwen3_6_27b_dense/model_spec.cuh`. It must keep
// passing `bash tests/ut/source_contracts/sdk_boundary_lint.sh --extra-dropin-dir models/workerop/qwen3_6_27b_dense`.
//
#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"

namespace {

// K-tile size for shared-memory K-blocking. Matches the BK the in-tree GEMM and
// the expert-FFN bodies use: sA[BK][ROW_DIM_PER_BLOCK] + the double-buffered
// sB[2][BK][COL_DIM_PER_BLOCK] = (1 + 2) * 16 * 128 * 4 B = 24 KB per worker
// block, which fits comfortably under the runner's kDefaultSmemBytes reservation
// (WORKER_OP_MAX_SMEM_BYTES = the gateup reservation = 40 KB), so no
// smem_bytes override is needed in the kKernels row. The 16 is also the value
// the production persistent launch reserves, so "passes kdev.sh" implies "has
// the shared memory it will get".
constexpr uint32_t kBK = 16u;

__device__ __forceinline__ float SharedWeightLoad(const float* p, uint32_t i)
{
    return p[i];
}

__device__ __forceinline__ float SharedWeightLoad(
    const __nv_bfloat16* p, uint32_t i)
{
    return __bfloat162float(p[i]);
}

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
__device__ bool DenseGemmMicroBody(tapid::TileCtx& ctx)
{
    if (ctx.in_[0] == nullptr || ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 1u) ||
        ctx.K == 0u || ctx.N == 0u) {
        return false;
    }

    const tapid::RuntimeInput X(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput W(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeOutput Y(ctx.out_, ctx.out_dtype);
    const uint32_t K = ctx.K;
    const ThreadLayout& t = ctx.tl;

    const uint32_t tile_row    = ctx.row_beg;
    const uint32_t tile_col    = ctx.col_beg;
    const uint32_t tile_height = ctx.row_end - ctx.row_beg;
    const uint32_t tile_width  = ctx.col_end - ctx.col_beg;

    // Per-thread 8×8 output accumulator (zero-initialised).
    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    // Shared tiles: sA is transposed for coalesced access during accumulation
    // (indexed [k-within-BK][row-within-tile]); sB is [k-within-BK][col-within-tile]
    // and double-buffered — the K-loop pipelines (same scheme as
    // down_accum_workerop.cu): the B tile for K-block k+1 is issued with
    // cp.async into the other buffer while K-block k accumulates, and the A
    // tile for k+1 is prefetched into registers. K-block order and per-thread
    // FMA order are unchanged, so the result is bitwise identical to the
    // synchronous loop.
    extern __shared__ float smem[];
    float* sA = smem;
    char* sB = reinterpret_cast<char*>(sA + kBK * ROW_DIM_PER_BLOCK);
    const uint32_t b_elements = kBK * COL_DIM_PER_BLOCK;
    auto stage_b = [&](uint32_t k_base, uint32_t stage) {
        auto valid = [&](uint32_t i) -> bool {
            const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
            return i < b_elements && k_base + k < K && n < tile_width;
        };
        if (W.dtype() == DType::F32) {
            float* dst = reinterpret_cast<float*>(sB) + stage * b_elements;
            AsyncStageBTile(b_elements, t, dst,
                [&](uint32_t i) -> const float* {
                    const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    return W.raw_as<float>((uint64_t)(k_base + k) * ctx.weight_stride + tile_col + n);
                }, valid);
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(sB) + stage * b_elements;
            AsyncStageBTile(b_elements, t, dst,
                [&](uint32_t i) -> const __nv_bfloat16* {
                    const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    return W.raw_as<__nv_bfloat16>((uint64_t)(k_base + k) * ctx.weight_stride + tile_col + n);
                }, valid);
        }
    };

    if (K != 0u) {
        // Load sA: X rows [tile_row, +height), cols [0, +kBK).
        StageTile(ROW_DIM_PER_BLOCK * kBK, t,
            [&](uint32_t i) -> float {
                uint32_t m = i / kBK;          // row within tile
                uint32_t k = i % kBK;          // k within this kBK block
                uint32_t global_row = tile_row + m;
                uint32_t global_k   = k;
                return (m < tile_height && global_k < K)
                    ? X[(uint64_t)global_row * ctx.in_stride + global_k] : 0.f;
            },
            [&](uint32_t i, float v) { sA[(i % kBK) * ROW_DIM_PER_BLOCK + i / kBK] = v; });
        stage_b(0u, 0u);
        WaitAsyncStage();
        __syncthreads();

        uint32_t stage = 0u;
        for (uint32_t k_base = 0; k_base < K; k_base += kBK) {
            const uint32_t next_k_base = k_base + kBK;
            const bool has_next = next_k_base < K;
            PrefetchedTile<8> next_a;
            if (has_next) {
                PrefetchTile(ROW_DIM_PER_BLOCK * kBK, t,
                    [&](uint32_t i) -> float {
                        const uint32_t m = i / kBK, k = i % kBK;
                        const uint32_t global_row = tile_row + m;
                        const uint32_t global_k   = next_k_base + k;
                        return (m < tile_height && global_k < K)
                            ? X[(uint64_t)global_row * ctx.in_stride + global_k] : 0.f;
                    }, next_a);
                stage_b(next_k_base, stage ^ 1u);
            }

            // Accumulate this K-tile.
            auto accumulate_b = [&](auto* current_b) {
                #pragma unroll
                for (uint32_t k = 0; k < kBK; k++) {
                    #pragma unroll
                    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                        const float a = sA[k * ROW_DIM_PER_BLOCK + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r];
                        #pragma unroll
                        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                            const uint32_t i = k * COL_DIM_PER_BLOCK +
                                (t.linear_id & 15u) * COL_DIM_PER_THREAD + c;
                            acc[r][c] += a * SharedWeightLoad(current_b, i);
                        }
                    }
                }
            };
            if (W.dtype() == DType::F32) {
                accumulate_b(reinterpret_cast<const float*>(sB) + stage * b_elements);
            } else {
                accumulate_b(reinterpret_cast<const __nv_bfloat16*>(sB) + stage * b_elements);
            }

            __syncthreads();
            if (has_next) {
                CommitPrefetchedTile(ROW_DIM_PER_BLOCK * kBK, t, next_a,
                    [&](uint32_t i, float v) { sA[(i % kBK) * ROW_DIM_PER_BLOCK + i / kBK] = v; });
                WaitAsyncStage();
                __syncthreads();
                stage ^= 1u;
            }
        }
    }

    // Write output tile (pure assign — B3 has no residual carrier).
    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r;
        if (global_row >= ctx.row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + (t.linear_id & 15u) * COL_DIM_PER_THREAD + c;
            if (global_col >= ctx.col_end) continue;
            Y[(uint64_t)global_row * ctx.out_stride + global_col] = acc[r][c];
        }
    }
    return true;
}

__device__ bool DenseGemmBody(tapid::TileCtx& ctx)
{
    bool ok = true;
    for (uint32_t cb = ctx.col_beg; cb < ctx.col_end;
         cb += (uint32_t)COL_DIM_PER_BLOCK) {
        tapid::TileCtx tile = ctx;
        tile.col_beg = cb;
        tile.col_end = min(cb + (uint32_t)COL_DIM_PER_BLOCK, ctx.col_end);
        ok = DenseGemmMicroBody(tile) && ok;
    }
    return ok;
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
