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
// the expert-FFN bodies use. sA[3][BK][ROW_DIM_PER_BLOCK] (input dtype) and
// sB[3][BK][COL_DIM_PER_BLOCK] (weight dtype) are all triple-buffered and
// cp.async-staged: ~36 KB per worker block with BF16 weights (the production
// pairing), 48 KB with F32 — under WORKER_OP_MAX_SMEM_BYTES (the gateup
// reservation, 72 KB). The 16 is also the value the production persistent
// launch reserves, so "passes kdev.sh" implies "has the shared memory it will
// get".
constexpr uint32_t kBK = 16u;

// Shared K-tiles, each TRIPLE-BUFFERED (3 * BK * 128 elements per operand):
// sA holds the input tile in its storage dtype, sB the weight tile in its
// storage dtype. Both stream in with cp.async one K-block ahead of the MAC —
// the A tile used to be register-prefetched through a per-load asm barrier,
// which exposed one full global-load latency every K-iter (with one CTA per
// SM there is no second CTA to fill that window). Element copies are linear,
// so the old +4 row padding that defused the transposed StageTile store's
// bank conflicts goes away with the transposed store itself.
constexpr uint32_t kAElements = (uint32_t)ROW_DIM_PER_BLOCK * kBK;
constexpr uint32_t kBElements = kBK * (uint32_t)COL_DIM_PER_BLOCK;

// One thread's 8 consecutive values of a shared-memory row, as 16-byte vector
// loads: two float4 for 8 floats, one float4 for 8 bf16 (exactly 16 bytes).
// B rows: the warp's lanes hit 4 distinct 16-byte windows (broadcast within a
// window). A rows: pure broadcast.
static_assert(ROW_DIM_PER_THREAD == 8u && COL_DIM_PER_THREAD == 8u,
              "the fragment loads are written for the 8x8 micro-tile");
__device__ __forceinline__ void LoadFragment(const float* row, float* dst)
{
    const float4 v0 = *reinterpret_cast<const float4*>(row);
    const float4 v1 = *reinterpret_cast<const float4*>(row + 4u);
    dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
    dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
}

__device__ __forceinline__ void LoadFragment(const __nv_bfloat16* row, float* dst)
{
    // One float4 covers all 8 bf16 values; each float component holds one
    // bf16 pair. (The previous version unpacked two OVERLAPPING float4s and
    // handed the MAC the element sequence 0,1,4,5,4,5,8,9 — wrong weights.)
    const float4 v = *reinterpret_cast<const float4*>(row);
    const float2 f0 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(&v.w));
    dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
    dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
}

// Four k-consecutive values of one sA row in ONE vector load: sA is
// [row][k], so k..k+3 are contiguous (f32: 16 B float4; bf16: 8 B uint2,
// unpacked as two bf16 pairs). Replaces four scalar shared loads per row;
// the values land in the same order, so the MAC is unchanged.
__device__ __forceinline__ void LoadA4(const float* p, float* dst)
{
    const float4 v = *reinterpret_cast<const float4*>(p);
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
}
__device__ __forceinline__ void LoadA4(const __nv_bfloat16* p, float* dst)
{
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    const float2 f0 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(&v.y));
    dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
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

    // Shared tiles, TRIPLE-BUFFERED: sA (input dtype) keeps source order
    // ([row-within-tile][k-within-BK] — cp.async cannot transpose); sB (weight
    // dtype) is [k-within-BK][col-within-tile]. The K-loop pipelines with
    // lookahead 2 (same scheme as down_accum_workerop.cu): K-blocks j and j+1
    // stay in flight while block j accumulates, and block j+2 is issued at the
    // top of iteration j into the buffer block j-1 just vacated.
    // K-block order and per-thread FMA order are unchanged, so the result is
    // bitwise identical to the synchronous loop.
    extern __shared__ float smem[];
    char* sA = reinterpret_cast<char*>(smem);
    char* sB = sA + 3u * kAElements * (X.dtype() == DType::F32 ? 4u : 2u);
    const uint32_t b_elements = kBElements;
    // A tile element i = (m = i / kBK, k = i % kBK): row-major, so the raw copy
    // lands as sA[m][k]. Adjacent elements are k-adjacent — global reads
    // coalesce (64 B runs per 16 lanes) and the BF16 pair path of
    // AsyncStageBTile pairs k-consecutive elements, which are contiguous in X.
    // (A k-major destination layout would need a transpose, which cp.async
    // cannot do — and would pair m-adjacent elements, which are in_stride
    // apart in X.)
    auto stage_a = [&](uint32_t k_base, uint32_t stage) {
        // Interior fast path: a row-full tile staging a full K-block has
        // every element valid and — with the row stride a multiple of the
        // 16 B group and a 16 B-aligned tensor base — every group aligned
        // at both ends. Proving that once here skips valid()'s kVec calls
        // per group inside AsyncStageBTile (~16 divides+compares per thread
        // per K-block of issue overhead; microbench MODE 3 - MODE 4 priced
        // it at ~0.5 us/K-block). Edge tiles and the last K-block fall
        // back; staged bytes are identical either way.
        const uint32_t kVecA = X.dtype() == DType::F32 ? 4u : 8u;
        if (tile_height == ROW_DIM_PER_BLOCK && k_base + kBK <= K &&
            ctx.in_stride % kVecA == 0u &&
            (reinterpret_cast<uintptr_t>(X.raw_as<float>(0u)) & 15u) == 0u) {
            if (X.dtype() == DType::F32) {
                AsyncStageFullBTile(kAElements, t,
                    reinterpret_cast<float*>(sA) + stage * kAElements,
                    [&](uint32_t i) -> const float* {
                        const uint32_t m = i / kBK, k = i % kBK;
                        return X.raw_as<float>(
                            (uint64_t)(tile_row + m) * ctx.in_stride + k_base + k);
                    });
            } else {
                AsyncStageFullBTile(kAElements, t,
                    reinterpret_cast<__nv_bfloat16*>(sA) + stage * kAElements,
                    [&](uint32_t i) -> const __nv_bfloat16* {
                        const uint32_t m = i / kBK, k = i % kBK;
                        return X.raw_as<__nv_bfloat16>(
                            (uint64_t)(tile_row + m) * ctx.in_stride + k_base + k);
                    });
            }
            return;
        }
        auto valid = [&](uint32_t i) -> bool {
            const uint32_t m = i / kBK, k = i % kBK;
            return i < kAElements && m < tile_height && k_base + k < K;
        };
        if (X.dtype() == DType::F32) {
            float* dst = reinterpret_cast<float*>(sA) + stage * kAElements;
            AsyncStageBTile(kAElements, t, dst,
                [&](uint32_t i) -> const float* {
                    const uint32_t m = i / kBK, k = i % kBK;
                    return X.raw_as<float>(
                        (uint64_t)(tile_row + m) * ctx.in_stride + k_base + k);
                }, valid);
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(sA) + stage * kAElements;
            AsyncStageBTile(kAElements, t, dst,
                [&](uint32_t i) -> const __nv_bfloat16* {
                    const uint32_t m = i / kBK, k = i % kBK;
                    return X.raw_as<__nv_bfloat16>(
                        (uint64_t)(tile_row + m) * ctx.in_stride + k_base + k);
                }, valid);
        }
    };
    auto stage_b = [&](uint32_t k_base, uint32_t stage) {
        // Interior fast path: a column-full tile staging a full K-block, a
        // 16 B-aligned weight base and column offset, and a group-multiple
        // weight stride — same proof-once-per-K-block rationale as stage_a.
        const uint32_t kVecB = W.dtype() == DType::F32 ? 4u : 8u;
        if (tile_width == COL_DIM_PER_BLOCK && k_base + kBK <= K &&
            ctx.weight_stride % kVecB == 0u && tile_col % kVecB == 0u &&
            (reinterpret_cast<uintptr_t>(W.raw_as<float>(0u)) & 15u) == 0u) {
            if (W.dtype() == DType::F32) {
                AsyncStageFullBTile(b_elements, t,
                    reinterpret_cast<float*>(sB) + stage * b_elements,
                    [&](uint32_t i) -> const float* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return W.raw_as<float>((uint64_t)(k_base + k) * ctx.weight_stride + tile_col + n);
                    });
            } else {
                AsyncStageFullBTile(b_elements, t,
                    reinterpret_cast<__nv_bfloat16*>(sB) + stage * b_elements,
                    [&](uint32_t i) -> const __nv_bfloat16* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return W.raw_as<__nv_bfloat16>((uint64_t)(k_base + k) * ctx.weight_stride + tile_col + n);
                    });
            }
            return;
        }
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
        // THREE-BUFFER pipeline (lookahead 2): K-blocks j and j+1 are in
        // flight while block j accumulates, and block j+2 is issued at the
        // top of iteration j into the buffer block j-1 just vacated. The wait
        // therefore never blocks on the tile being computed — each staged
        // tile gets TWO K-blocks of MAC (plus both barriers) to land in,
        // which covers the loaded-memory latency tail a 1-deep pipeline
        // exposed every iteration. stage_a/stage_b each commit one cp.async
        // group per call, so two groups are in flight per K-block and the
        // wait prior counts them. K-block order and per-thread FMA order are
        // unchanged, so the result is bitwise identical to the sync loop.
        const uint32_t n_blocks = (K + kBK - 1u) / kBK;
        stage_a(0u, 0u);
        stage_b(0u, 0u);
        if (n_blocks > 1u) {
            stage_a(kBK, 1u);
            stage_b(kBK, 1u);
        }
        for (uint32_t j = 0; j < n_blocks; j++) {
            const uint32_t k_base = j * kBK;
            const bool has_next = j + 1u < n_blocks;
            const bool has_next2 = j + 2u < n_blocks;
            // Wait for K-block j only: keep block j+1 (and j+2, just issued)
            // in flight — 2 groups per block.
            uint32_t prior = has_next ? 2u : 0u;
            if (has_next2) {
                stage_a(k_base + 2u * kBK, (j + 2u) % 3u);
                stage_b(k_base + 2u * kBK, (j + 2u) % 3u);
                prior += 2u;
            }
            WaitAsyncStage(prior);
            __syncthreads();

            // Accumulate this K-tile. sA's dtype is the runtime input dtype and
            // sB's the weight dtype, so the fragment loads dispatch on both.
            auto accumulate = [&](auto* current_a, auto* current_b) {
                // A fragment four k at a time: sA is [row][k], so k..k+3 are
                // contiguous — one vector LDS per row replaces four scalar
                // loads. The 4-k chunk then runs entirely from registers
                // (256 independent FMAs per thread), which hides LDS latency
                // with ILP where 2-warp-per-scheduler occupancy cannot hide
                // it with TLP. B stays hoisted once per k (one 16-byte LDS).
                // Accumulation stays k-ascending per (r, c), so results are
                // bitwise identical to the scalar loop.
                #pragma unroll
                for (uint32_t k4 = 0; k4 < kBK / 4u; k4++) {
                    float a[ROW_DIM_PER_THREAD][4];
                    #pragma unroll
                    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++)
                        LoadA4(current_a +
                                   ((t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r) *
                                       kBK + k4 * 4u, a[r]);
                    #pragma unroll
                    for (uint32_t kk = 0; kk < 4u; kk++) {
                        const uint32_t k = k4 * 4u + kk;
                        float b[COL_DIM_PER_THREAD];
                        LoadFragment(current_b + k * COL_DIM_PER_BLOCK +
                                         (t.linear_id & 15u) * COL_DIM_PER_THREAD, b);
                        #pragma unroll
                        for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                            #pragma unroll
                            for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++)
                                acc[r][c] += a[r][kk] * b[c];
                        }
                    }
                }
            };
            const uint32_t a_off = (j % 3u) * kAElements;
            const uint32_t b_off = (j % 3u) * b_elements;
            if (X.dtype() == DType::F32) {
                const float* ca = reinterpret_cast<const float*>(sA) + a_off;
                if (W.dtype() == DType::F32) {
                    accumulate(ca, reinterpret_cast<const float*>(sB) + b_off);
                } else {
                    accumulate(ca, reinterpret_cast<const __nv_bfloat16*>(sB) + b_off);
                }
            } else {
                const __nv_bfloat16* ca =
                    reinterpret_cast<const __nv_bfloat16*>(sA) + a_off;
                if (W.dtype() == DType::F32) {
                    accumulate(ca, reinterpret_cast<const float*>(sB) + b_off);
                } else {
                    accumulate(ca, reinterpret_cast<const __nv_bfloat16*>(sB) + b_off);
                }
            }

            // All warps done with buffer j%3 — iteration j+1 re-fills it with
            // K-block j+3.
            __syncthreads();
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
