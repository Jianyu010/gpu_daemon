// models/workerop/qwen3_6_27b_dense/down_accum_workerop.cu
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
// plus the frozen contract header `models/model_assembly/qwen3_6_27b_dense/model_spec.cuh`. It must keep
// passing `bash tests/ut/source_contracts/sdk_boundary_lint.sh --extra-dropin-dir models/workerop/qwen3_6_27b_dense`.
//
#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/workerop/common/thin_gemm.cuh"
#include "tools/tile_fragment.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"

namespace {

// Shared K-tiles, each TRIPLE-BUFFERED (3 * kBK * 128 elements per operand):
// sA holds the input tile in its storage dtype, sB the weight tile in its
// storage dtype. Both stream in with cp.async one K-block ahead of the MAC —
// the A tile used to be register-prefetched through a per-load asm barrier,
// which exposed one full global-load latency every K-iter (with one CTA per
// SM there is no second CTA to fill that window). Element copies are linear,
// so the old +4 row padding that defused the transposed StageTile store's
// bank conflicts goes away with the transposed store itself.

// Fragment vector loads are shared, not per-file: LoadFrag8 (the B-side
// 8-wide row fragment) and LoadA4 (the A-side 4-k chunk) come from
// tools/tile_fragment.cuh.
static_assert(ROW_DIM_PER_THREAD == 8u && COL_DIM_PER_THREAD == 8u,
              "the fragment loads are written for the 8x8 micro-tile");

// K-tile size for shared-memory K-blocking. Matches the BK the in-tree GEMM and
// the shipped Down body use. sA[3][BK][ROW_DIM_PER_BLOCK] (input dtype) and
// sB[3][BK][COL_DIM_PER_BLOCK] (weight dtype) are all triple-buffered and
// cp.async-staged: ~36 KB per worker block with BF16 weights (the production
// pairing), 48 KB with F32 — under WORKER_OP_MAX_SMEM_BYTES (the gateup
// reservation, 56 KiB; 8 KiB of headroom).
constexpr uint32_t kBK = 16u;

constexpr uint32_t kAElements = (uint32_t)ROW_DIM_PER_BLOCK * kBK;
constexpr uint32_t kBElements = kBK * (uint32_t)COL_DIM_PER_BLOCK;

// Worst-case staging bytes: 3 buffers x (A tile + B tile) x 4 B (all-f32)
// = 48 KiB — 8 KiB under omni_entry's kWorkerSmemBytes reservation (whose
// 56 KiB maximum is owned by the expert-FFN GateUp body). Compile-time guard:
// if the tile dims or buffer count grow past the reservation, this fails the
// build instead of silently stomping a neighbour's smem at runtime.
static_assert(3u * (kAElements + kBElements) * sizeof(float) <=
                  tapid::capacity::kWorkerSmemBytes,
              "triple-buffered K-tiles must fit omni_entry's reservation");

// Y[rows, cols] = (H · Wd) + residual over the output tile
// [row_beg,row_end) × [col_beg,col_end). K = inner dim (d_ffn), N = output
// width (d_model). H is [M, K] row-major; Wd is K-major ([K, N], stride N);
// residual is [M, N] row-major.
//
// RUNTIME STRIDES. Logical K/N describe active dimensions, while scheduler
// DataBlocks can have a larger physical row capacity. H uses ctx.in_stride;
// residual has the output shape and therefore uses ctx.out_stride; the packed
// dense matrix uses ctx.weight_stride. In scheduler E2E, source/sink DataBlocks
// share the same physical row capacity. In the direct golden harness, the
// strides reduce to K for H and N for residual/output.
//
// Contract convention: out[i] = computed + ctx.in(1)[i] (ASSIGN, not +=). The
// golden runner seeds d_out with `sink_initial` (= residual) for this case; an
// assigning body overwrites that preseed, so it is a no-op here. A body that
// does += would double-count the residual; a body that drops the add matches
// `expected_if_overwrite_bug` and is diagnosed by the runner.
// The 128x128 shared-memory micro-tile path, kept out of line so the thin /
// staged dispatch in DownAccumMicroBody is allocated for its own registers
// (worker-size W1, docs/results/2026-09-29-worker-size.md).
__device__ __noinline__ bool DownAccumMicroTile(tapid::TileCtx& ctx)
{
    // n_in >= 2 is the body's own gate for the residual carrier: a caller that
    // forgets to declare 2 inputs would hand in(1)==nullptr, and reading it
    // below would crash. Fail explicitly instead.
    if (ctx.n_in < 2u || ctx.in_[0] == nullptr || ctx.in_[1] == nullptr ||
        ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 1u) ||
        ctx.K == 0u || ctx.N == 0u) {
        return false;
    }

    const tapid::RuntimeInput H(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput Wd(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeInput res(ctx.in_[1], ctx.in_dtype);
    // Issue #187: under TP only the residual owner adds the residual; the other
    // ranks emit a pure partial so the ordered sum carries it exactly once.
    const bool add_res = ctx.adds_residual();
    const tapid::RuntimeOutput Y(ctx.out_, ctx.out_dtype);
    const uint32_t K = ctx.K;
    const ThreadLayout& t = ctx.tl;

    const uint32_t tile_row    = ctx.row_beg;
    const uint32_t tile_col    = ctx.col_beg;
    const uint32_t tile_height = ctx.row_end - ctx.row_beg;
    const uint32_t tile_width  = ctx.col_end - ctx.col_beg;

    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    // Shared tiles, TRIPLE-BUFFERED: sA (input dtype) keeps source order
    // ([row-within-tile][k-within-BK] — cp.async cannot transpose); sB (weight
    // dtype) is [k-within-BK][col-within-tile]. The K-loop pipelines with
    // lookahead 2: K-blocks j and j+1 stay in flight while block j
    // accumulates, and block j+2 is issued at the top of iteration j into the
    // buffer block j-1 just vacated. K-block order and per-thread FMA order
    // are unchanged, so the result is bitwise identical to the sync loop.
    extern __shared__ float smem[];
    char* sA = reinterpret_cast<char*>(smem);
    char* sB = sA + 3u * kAElements * (H.dtype() == DType::F32 ? 4u : 2u);
    const uint32_t b_elements = kBElements;
    // A tile element i = (m = i / kBK, k = i % kBK): row-major, so the raw copy
    // lands as sA[m][k]. Adjacent elements are k-adjacent — global reads
    // coalesce (64 B runs per 16 lanes) and the BF16 pair path of
    // AsyncStageBTile pairs k-consecutive elements, which are contiguous in H.
    // (A k-major destination layout would need a transpose, which cp.async
    // cannot do — and would pair m-adjacent elements, which are in_stride
    // apart in H.)
    auto stage_a = [&](uint32_t k_base, uint32_t stage) {
        // Interior fast path: a row-full tile staging a full K-block has every
        // element valid and — with the row stride a multiple of the 16 B group
        // and a 16 B-aligned tensor base — every group aligned at both ends.
        // Proving that once here skips valid()'s kVec calls per group inside
        // AsyncStageBTile (~16 divides+compares per thread per K-block of
        // issue overhead; microbench MODE 3 - MODE 4 priced it at ~0.5
        // us/K-block). Edge tiles and the last K-block fall back; staged bytes
        // are identical either way.
        const uint32_t kVecA = H.dtype() == DType::F32 ? 4u : 8u;
        if (tile_height == ROW_DIM_PER_BLOCK && k_base + kBK <= K &&
            ctx.in_stride % kVecA == 0u &&
            (reinterpret_cast<uintptr_t>(H.raw_as<float>(0u)) & 15u) == 0u) {
            if (H.dtype() == DType::F32) {
                AsyncStageFullBTile(kAElements, t,
                    reinterpret_cast<float*>(sA) + stage * kAElements,
                    [&](uint32_t i) -> const float* {
                        const uint32_t m = i / kBK, k = i % kBK;
                        return H.raw_as<float>(
                            (uint64_t)(tile_row + m) * ctx.in_stride + k_base + k);
                    });
            } else {
                AsyncStageFullBTile(kAElements, t,
                    reinterpret_cast<__nv_bfloat16*>(sA) + stage * kAElements,
                    [&](uint32_t i) -> const __nv_bfloat16* {
                        const uint32_t m = i / kBK, k = i % kBK;
                        return H.raw_as<__nv_bfloat16>(
                            (uint64_t)(tile_row + m) * ctx.in_stride + k_base + k);
                    });
            }
            return;
        }
        auto valid = [&](uint32_t i) -> bool {
            const uint32_t m = i / kBK, k = i % kBK;
            return i < kAElements && m < tile_height && k_base + k < K;
        };
        if (H.dtype() == DType::F32) {
            float* dst = reinterpret_cast<float*>(sA) + stage * kAElements;
            AsyncStageBTile(kAElements, t, dst,
                [&](uint32_t i) -> const float* {
                    const uint32_t m = i / kBK, k = i % kBK;
                    return H.raw_as<float>(
                        (uint64_t)(tile_row + m) * ctx.in_stride + k_base + k);
                }, valid);
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(sA) + stage * kAElements;
            AsyncStageBTile(kAElements, t, dst,
                [&](uint32_t i) -> const __nv_bfloat16* {
                    const uint32_t m = i / kBK, k = i % kBK;
                    return H.raw_as<__nv_bfloat16>(
                        (uint64_t)(tile_row + m) * ctx.in_stride + k_base + k);
                }, valid);
        }
    };
    auto stage_b = [&](uint32_t k_base, uint32_t stage) {
        // Interior fast path: a column-full tile staging a full K-block, a
        // 16 B-aligned weight base and column offset, and a group-multiple
        // weight stride — same proof-once-per-K-block rationale as stage_a.
        const uint32_t kVecB = Wd.dtype() == DType::F32 ? 4u : 8u;
        if (tile_width == COL_DIM_PER_BLOCK && k_base + kBK <= K &&
            ctx.weight_stride % kVecB == 0u && tile_col % kVecB == 0u &&
            (reinterpret_cast<uintptr_t>(Wd.raw_as<float>(0u)) & 15u) == 0u) {
            if (Wd.dtype() == DType::F32) {
                AsyncStageFullBTile(b_elements, t,
                    reinterpret_cast<float*>(sB) + stage * b_elements,
                    [&](uint32_t i) -> const float* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return Wd.raw_as<float>((uint64_t)(k_base + k) * ctx.weight_stride + tile_col + n);
                    });
            } else {
                AsyncStageFullBTile(b_elements, t,
                    reinterpret_cast<__nv_bfloat16*>(sB) + stage * b_elements,
                    [&](uint32_t i) -> const __nv_bfloat16* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return Wd.raw_as<__nv_bfloat16>((uint64_t)(k_base + k) * ctx.weight_stride + tile_col + n);
                    });
            }
            return;
        }
        auto valid = [&](uint32_t i) -> bool {
            const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
            return i < b_elements && k_base + k < K && n < tile_width;
        };
        if (Wd.dtype() == DType::F32) {
            float* dst = reinterpret_cast<float*>(sB) + stage * b_elements;
            AsyncStageBTile(b_elements, t, dst,
                [&](uint32_t i) -> const float* {
                    const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    return Wd.raw_as<float>((uint64_t)(k_base + k) * ctx.weight_stride + tile_col + n);
                }, valid);
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(sB) + stage * b_elements;
            AsyncStageBTile(b_elements, t, dst,
                [&](uint32_t i) -> const __nv_bfloat16* {
                    const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    return Wd.raw_as<__nv_bfloat16>((uint64_t)(k_base + k) * ctx.weight_stride + tile_col + n);
                }, valid);
        }
    };

    if (K != 0) {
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
                        LoadFrag8(current_b + k * COL_DIM_PER_BLOCK +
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
            if (H.dtype() == DType::F32) {
                const float* ca = reinterpret_cast<const float*>(sA) + a_off;
                if (Wd.dtype() == DType::F32) {
                    accumulate(ca, reinterpret_cast<const float*>(sB) + b_off);
                } else {
                    accumulate(ca, reinterpret_cast<const __nv_bfloat16*>(sB) + b_off);
                }
            } else {
                const __nv_bfloat16* ca =
                    reinterpret_cast<const __nv_bfloat16*>(sA) + a_off;
                if (Wd.dtype() == DType::F32) {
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

    // Epilogue: Y = (H·Wd) + residual. Assign, not +=. Residual is indexed
    // with the output-shaped physical row stride.
    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r;
        if (global_row >= ctx.row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + (t.linear_id & 15u) * COL_DIM_PER_THREAD + c;
            if (global_col >= ctx.col_end) continue;
            const uint64_t out_idx = (uint64_t)global_row * ctx.out_stride + global_col;
            Y[out_idx] =
                acc[r][c] + (add_res ? res[(uint64_t)global_row * ctx.out_stride + global_col] : 0.f);
        }
    }
    return true;
}

__device__ bool DownAccumMicroBody(tapid::TileCtx& ctx)
{
    // n_in >= 2 is the body's own gate for the residual carrier: a caller that
    // forgets to declare 2 inputs would hand in(1)==nullptr, and reading it
    // below would crash. Fail explicitly instead.
    if (ctx.n_in < 2u || ctx.in_[0] == nullptr || ctx.in_[1] == nullptr ||
        ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 1u) ||
        ctx.K == 0u || ctx.N == 0u) {
        return false;
    }

    const tapid::RuntimeInput H(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput Wd(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeInput res(ctx.in_[1], ctx.in_dtype);
    // Issue #187: under TP only the residual owner adds the residual; the other
    // ranks emit a pure partial so the ordered sum carries it exactly once.
    const bool add_res = ctx.adds_residual();
    const tapid::RuntimeOutput Y(ctx.out_, ctx.out_dtype);
    const uint32_t K = ctx.K;
    const ThreadLayout& t = ctx.tl;

    const uint32_t tile_row    = ctx.row_beg;
    const uint32_t tile_col    = ctx.col_beg;
    const uint32_t tile_height = ctx.row_end - ctx.row_beg;
    const uint32_t tile_width  = ctx.col_end - ctx.col_beg;

    // Staged thin rows (thin_gemm.cuh ThinStagedGemm): the whole CTA streams
    // Wd/H k-blocks into shared memory; one accumulator per (row, col) in k
    // order, bit-identical to the thin and micro-tile paths.
    if (ctx.in_dtype == DType::F32 && Wd.dtype() == DType::BF16) {
        const __nv_bfloat16* const w[1] = {Wd.raw_as<__nv_bfloat16>()};
        const float* x = H.raw_as<float>();
        if (tapid::ThinStagedEligible<1u>(x, ctx.in_stride, tile_height, w,
                                          ctx.weight_stride, tile_col, tile_width, K)) {
            tapid::ThinStagedGemm<1u>(
                x, ctx.in_stride, tile_row, tile_height, w, ctx.weight_stride,
                tile_col, tile_width, K, t.linear_id,
                [&](uint32_t r, uint32_t c, const float* a) {
                    const uint64_t i = (uint64_t)(tile_row + r) * ctx.out_stride + tile_col + c;
                    Y[i] = a[0] + (add_res ? res[i] : 0.f);
                });
            return true;
        }
    }

    // Thin rows (models/workerop/common/thin_gemm.cuh): each thread owns one output column and one
    // row chunk (ThinGemmSlotFor), H and Wd streamed directly, no staging or
    // barriers. Bit-identical to the staged micro-tile path below.
    if (ctx.in_dtype == DType::F32 &&
        tapid::ThinGemmEligible(tile_height, tile_width)) {
        const tapid::ThinGemmSlot s = tapid::ThinGemmSlotFor(
            t.linear_id, ctx.row_beg, ctx.row_end, ctx.col_beg, ctx.col_end);
        if (!s.active) return true;
        auto emit = [&](uint32_t r, float a) {
            const uint64_t i = (uint64_t)(s.row_beg + r) * ctx.out_stride + s.col;
            Y[i] = a + (add_res ? res[i] : 0.f);
        };
        return tapid::ThinGemmColumnTagged(
            H.raw_as<float>(), ctx.in_stride, s.row_beg, s.rows,
            ctx.wt_[0], Wd.dtype(), ctx.weight_stride, s.col, K, emit);
    }

    return DownAccumMicroTile(ctx);
}

__device__ bool DownAccumBody(tapid::TileCtx& ctx)
{
    // A thin rectangle streams whole; only the staged path is bounded by the
    // 128-column shared-memory micro-tile.
    if (ctx.in_dtype == DType::F32 &&
        tapid::ThinGemmEligible(ctx.row_end - ctx.row_beg, ctx.col_end - ctx.col_beg)) {
        return DownAccumMicroBody(ctx);
    }
    bool ok = true;
    for (uint32_t cb = ctx.col_beg; cb < ctx.col_end;
         cb += (uint32_t)COL_DIM_PER_BLOCK) {
        tapid::TileCtx tile = ctx;
        tile.col_beg = cb;
        tile.col_end = min(cb + (uint32_t)COL_DIM_PER_BLOCK, ctx.col_end);
        ok = DownAccumMicroBody(tile) && ok;
    }
    return ok;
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
