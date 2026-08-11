// tests/qwen27b_ops/down_accum_workerop.cu
//
// DownAccum WorkerOP for the Qwen3.6-27B port (Intern B, task B5).
//
// MLP down projection FUSED with the residual add (contract §5):
//   Y = (H · Wd) + residual
// where the residual is read from ctx.in(1) — the SOP source, stamped as the
// second input for bodies declaring n_inputs=2 (issue #68, FIXED in PR #77).
//
// This is structurally the same runtime-dim GEMM as DenseGemm (task B3): the
// only delta is the epilogue ADDS ctx.in(1) instead of a pure store. The body
// ASSIGNS out[i] = acc + in(1)[i]; it does NOT accumulate into a preseeded sink
// (contract §5: "Bodies ADD ctx.in(1); they do not accumulate into ctx.out()").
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
// the shipped Down body use. sA[BK][ROW_DIM_PER_BLOCK] + sB[BK][COL_DIM_PER_BLOCK]
//   = 16 KB, under the runner's reservation.
constexpr uint32_t kBK = 16u;

// Y[rows, cols] = (H · Wd) + residual over the output tile
// [row_beg,row_end) × [col_beg,col_end). K = inner dim (d_ffn), N = output
// width (d_model). H is [M, K] row-major; Wd is K-major ([K, N], stride N);
// residual is [M, N] row-major.
//
// RESIDUAL STRIDE. ctx.in_stride is the stride of in(0)=H, which is K (the GEMM
// inner dim). The residual in(1) has N columns, so its row stride is ctx.N,
// NOT ctx.in_stride. This is the first 2-input body in the port, so it is the
// first place the two strides diverge — indexing residual with ctx.in_stride
// would read across row boundaries and produce plausible-but-wrong numbers
// that pass neither `expected` nor `expected_if_overwrite_bug`.
//
// Contract convention: out[i] = computed + ctx.in(1)[i] (ASSIGN, not +=). The
// golden runner seeds d_out with `sink_initial` (= residual) for this case; an
// assigning body overwrites that preseed, so it is a no-op here. A body that
// does += would double-count the residual; a body that drops the add matches
// `expected_if_overwrite_bug` and is diagnosed by the runner.
__device__ bool DownAccumBody(tapid::TileCtx& ctx)
{
    // n_in >= 2 is the body's own gate for the residual carrier: a caller that
    // forgets to declare 2 inputs would hand in(1)==nullptr, and reading it
    // below would crash. Fail explicitly instead.
    if (ctx.n_in < 2u || ctx.in(0) == nullptr || ctx.in(1) == nullptr ||
        ctx.weight(0) == nullptr || ctx.out() == nullptr ||
        ctx.K == 0u || ctx.N == 0u) {
        return false;
    }

    const float* H   = ctx.in(0);
    const float* Wd  = ctx.weight(0);
    const float* res = ctx.in(1);
    float*       Y   = ctx.out();
    const uint32_t K = ctx.K;
    const uint32_t N = ctx.N;
    const ThreadLayout& t = ctx.tl;

    const uint32_t tile_row    = ctx.row_beg;
    const uint32_t tile_col    = ctx.col_beg;
    const uint32_t tile_height = ctx.row_end - ctx.row_beg;
    const uint32_t tile_width  = ctx.col_end - ctx.col_beg;

    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    extern __shared__ float smem[];
    float* sA = smem;
    float* sB = sA + kBK * ROW_DIM_PER_BLOCK;

    for (uint32_t k_base = 0; k_base < K; k_base += kBK) {

        // Load sA: H rows [tile_row, +height), cols [k_base, +kBK).
        for (uint32_t i = t.linear_id; i < ROW_DIM_PER_BLOCK * kBK; i += t.stride) {
            uint32_t m = i / kBK;
            uint32_t k = i % kBK;
            uint32_t global_row = tile_row + m;
            uint32_t global_k   = k_base  + k;
            sA[k * ROW_DIM_PER_BLOCK + m] =
                (m < tile_height && global_k < K)
                    ? H[(uint64_t)global_row * K + global_k] : 0.f;
        }

        // Load sB: Wd rows [k_base, +kBK), cols [tile_col, +width). K-major.
        for (uint32_t i = t.linear_id; i < kBK * COL_DIM_PER_BLOCK; i += t.stride) {
            uint32_t k = i / COL_DIM_PER_BLOCK;
            uint32_t n = i % COL_DIM_PER_BLOCK;
            uint32_t global_k   = k_base   + k;
            uint32_t global_col = tile_col + n;
            sB[k * COL_DIM_PER_BLOCK + n] =
                (global_k < K && n < tile_width)
                    ? Wd[(uint64_t)global_k * N + global_col] : 0.f;
        }

        __syncthreads();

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

    // Epilogue: Y = (H·Wd) + residual. Assign, not +=. Residual is indexed
    // with stride N (= ctx.N, the output width), NOT ctx.in_stride (= K).
    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + t.y * ROW_DIM_PER_THREAD + r;
        if (global_row >= ctx.row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + t.x * COL_DIM_PER_THREAD + c;
            if (global_col >= ctx.col_end) continue;
            const uint64_t out_idx = (uint64_t)global_row * ctx.out_stride + global_col;
            Y[out_idx] = acc[r][c] + res[(uint64_t)global_row * N + global_col];
        }
    }
    return true;
}

}  // namespace

// The descriptor is FROZEN in the contract header §4 (do not edit it here):
//   {2 inputs, 1 weight, RowStripe, GemmLike}
// n_inputs = 2 is the OPT-IN for the residual carrier: a body declaring 2
//   inputs at stage > 0 receives the SOP source as in(1) (issue #68).
// RowStripe: GEMM output tile must complete before consumption.
// GemmLike: distinct in/out width.
REGISTER_WORKER_OP(qwen27b_down_accum,
                   qwen27b::op::DownAccum,
                   DownAccumBody,
                   qwen27b::desc::DownAccum);
