// models/workerop/qwen3_6_27b_dense/gdn_out_proj_accum.cu
//
// Stage 6 of the GDN LinearMixer SOP: out_proj [V_DIM→hidden] + residual add.
// n_in=2: in(0)=gated_out [rows, V_DIM], in(1)=residual (SOP source, padded to V_DIM)
// n_wt=1: wd_kmajor [V_DIM, hidden]

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/workerop/common/thin_gemm.cuh"
#include "tools/tile_fragment.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "gdn_prefill_e2e.cuh"

namespace {

static constexpr uint32_t BK = 16u;

// Shared K-tiles, each TRIPLE-BUFFERED (3 * BK * 128 elements per operand):
// sA holds the input tile in its storage dtype, sB the weight tile in its
// storage dtype. Both stream in with cp.async one K-block ahead of the MAC —
// the A tile used to be register-prefetched through a per-load asm barrier,
// which exposed one full global-load latency every K-iter (with one CTA per
// SM there is no second CTA to fill that window). Element copies are linear,
// so the old +4 row padding that defused the transposed StageTile store's
// bank conflicts goes away with the transposed store itself.
constexpr uint32_t kAElements = (uint32_t)ROW_DIM_PER_BLOCK * BK;
constexpr uint32_t kBElements = BK * (uint32_t)COL_DIM_PER_BLOCK;

// Worst-case staging bytes: 3 buffers x (A tile + B tile) x 4 B (all-f32)
// = 48 KiB — 8 KiB under omni_entry's kWorkerSmemBytes reservation (whose
// 56 KiB maximum is owned by the expert-FFN GateUp body). Compile-time guard:
// if the tile dims or buffer count grow past the reservation, this fails the
// build instead of silently stomping a neighbour's smem at runtime.
static_assert(3u * (kAElements + kBElements) * sizeof(float) <=
                  tapid::capacity::kWorkerSmemBytes,
              "triple-buffered K-tiles must fit omni_entry's reservation");

// Fragment vector loads are shared, not per-file: LoadFrag8 (the B-side
// 8-wide row fragment) and LoadA4 (the A-side 4-k chunk) come from
// tools/tile_fragment.cuh.
static_assert(ROW_DIM_PER_THREAD == 8u && COL_DIM_PER_THREAD == 8u,
              "the fragment loads are written for the 8x8 micro-tile");

// The 128x128 shared-memory micro-tile path, kept out of line so the thin /
// staged dispatch in GdnOutProjAccumMicroBody is allocated for its own registers
// (worker-size W1, docs/results/2026-09-29-worker-size.md).
__device__ __noinline__ bool GdnOutProjAccumMicroTile(tapid::TileCtx& ctx)
{
    const bool encoded =
        qwen27b::gdn_e2e::HasEncodedDims(ctx.params.extended.metadata);
    qwen27b::gdn_e2e::Dims dims{};
    if (ctx.in_[0] == nullptr || ctx.in_[1] == nullptr ||
        ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 1u)) return false;
    if (encoded && !qwen27b::gdn_e2e::DecodeParams(
                       ctx.params.extended.metadata, &dims)) return false;

    const uint32_t row_beg = ctx.row_beg, row_end = ctx.row_end;
    const uint32_t col_beg = ctx.col_beg, col_end = ctx.col_end;
    const uint32_t K = ctx.K;  // V_DIM
    const uint32_t N = ctx.N;  // hidden
    if (encoded && (K != dims.nv * dims.dv || N == 0u)) return false;
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput residual(ctx.in_[1], ctx.in_dtype);
    // Issue #187: under TP only the residual owner adds the residual; the other
    // ranks emit a pure partial so the ordered sum carries it exactly once.
    const bool add_res = ctx.adds_residual();
    const tapid::RuntimeInput w_out(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);
    const uint32_t residual_stride = encoded ? (uint32_t)TOKEN_COL_CAP : ctx.in_stride;
    const ThreadLayout& t = ctx.tl;
    const uint32_t tile_h = row_end - row_beg, tile_w = col_end - col_beg;

    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    // K-loop pipelining (same scheme as down_accum_workerop.cu): sA (input
    // dtype) keeps source order ([row][k] — cp.async cannot transpose) and sB
    // (weight dtype) is [k][col]; all TRIPLE-BUFFERED — K-blocks j and j+1
    // stay in flight while block j accumulates, and block j+2 is issued at the
    // top of iteration j into the buffer block j-1 just vacated. K-block order
    // and per-thread FMA order are unchanged, so the result is bitwise
    // identical to the sync loop.
    extern __shared__ float smem[];
    char* sA = reinterpret_cast<char*>(smem);
    char* sB = sA + 3u * kAElements * (input.dtype() == DType::F32 ? 4u : 2u);
    const uint32_t b_elements = kBElements;
    // A tile element i = (m = i / BK, k = i % BK): row-major, so the raw copy
    // lands as sA[m][k]. Adjacent elements are k-adjacent — global reads
    // coalesce (64 B runs per 16 lanes) and the BF16 pair path of
    // AsyncStageBTile pairs k-consecutive elements, which are contiguous in the
    // input. (A k-major destination layout would need a transpose, which
    // cp.async cannot do — and would pair m-adjacent elements, which are
    // in_stride apart in the input.)
    auto stage_a = [&](uint32_t k_base, uint32_t stage) {
        // Interior fast path: a row-full tile staging a full K-block has every
        // element valid and — with the row stride a multiple of the 16 B group
        // and a 16 B-aligned tensor base — every group aligned at both ends.
        // Proving that once here skips valid()'s kVec calls per group inside
        // AsyncStageBTile (~16 divides+compares per thread per K-block of
        // issue overhead; microbench MODE 3 - MODE 4 priced it at ~0.5
        // us/K-block). Edge tiles and the last K-block fall back; staged bytes
        // are identical either way.
        const uint32_t kVecA = input.dtype() == DType::F32 ? 4u : 8u;
        if (tile_h == ROW_DIM_PER_BLOCK && k_base + BK <= K &&
            ctx.in_stride % kVecA == 0u &&
            (reinterpret_cast<uintptr_t>(input.raw_as<float>(0u)) & 15u) == 0u) {
            if (input.dtype() == DType::F32) {
                AsyncStageFullBTile(kAElements, t,
                    reinterpret_cast<float*>(sA) + stage * kAElements,
                    [&](uint32_t i) -> const float* {
                        const uint32_t m = i / BK, k = i % BK;
                        return input.raw_as<float>(
                            (uint64_t)(row_beg + m) * ctx.in_stride + k_base + k);
                    });
            } else {
                AsyncStageFullBTile(kAElements, t,
                    reinterpret_cast<__nv_bfloat16*>(sA) + stage * kAElements,
                    [&](uint32_t i) -> const __nv_bfloat16* {
                        const uint32_t m = i / BK, k = i % BK;
                        return input.raw_as<__nv_bfloat16>(
                            (uint64_t)(row_beg + m) * ctx.in_stride + k_base + k);
                    });
            }
            return;
        }
        auto valid = [&](uint32_t i) -> bool {
            const uint32_t m = i / BK, k = i % BK;
            return i < kAElements && m < tile_h && k_base + k < K;
        };
        if (input.dtype() == DType::F32) {
            float* dst = reinterpret_cast<float*>(sA) + stage * kAElements;
            AsyncStageBTile(kAElements, t, dst,
                [&](uint32_t i) -> const float* {
                    const uint32_t m = i / BK, k = i % BK;
                    return input.raw_as<float>(
                        (uint64_t)(row_beg + m) * ctx.in_stride + k_base + k);
                }, valid);
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(sA) + stage * kAElements;
            AsyncStageBTile(kAElements, t, dst,
                [&](uint32_t i) -> const __nv_bfloat16* {
                    const uint32_t m = i / BK, k = i % BK;
                    return input.raw_as<__nv_bfloat16>(
                        (uint64_t)(row_beg + m) * ctx.in_stride + k_base + k);
                }, valid);
        }
    };
    auto stage_b = [&](uint32_t k_base, uint32_t stage) {
        // Interior fast path: a column-full tile staging a full K-block, a
        // 16 B-aligned weight base and column offset, and a group-multiple
        // weight stride — same proof-once-per-K-block rationale as stage_a.
        // (The weight stride here is N itself.)
        const uint32_t kVecB = w_out.dtype() == DType::F32 ? 4u : 8u;
        if (tile_w == COL_DIM_PER_BLOCK && k_base + BK <= K &&
            N % kVecB == 0u && col_beg % kVecB == 0u &&
            (reinterpret_cast<uintptr_t>(w_out.raw_as<float>(0u)) & 15u) == 0u) {
            if (w_out.dtype() == DType::F32) {
                AsyncStageFullBTile(b_elements, t,
                    reinterpret_cast<float*>(sB) + stage * b_elements,
                    [&](uint32_t i) -> const float* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return w_out.raw_as<float>((uint64_t)(k_base + k) * N + col_beg + n);
                    });
            } else {
                AsyncStageFullBTile(b_elements, t,
                    reinterpret_cast<__nv_bfloat16*>(sB) + stage * b_elements,
                    [&](uint32_t i) -> const __nv_bfloat16* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return w_out.raw_as<__nv_bfloat16>((uint64_t)(k_base + k) * N + col_beg + n);
                    });
            }
            return;
        }
        auto valid = [&](uint32_t i) -> bool {
            const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
            return i < b_elements && k_base + k < K && n < tile_w;
        };
        if (w_out.dtype() == DType::F32) {
            float* dst = reinterpret_cast<float*>(sB) + stage * b_elements;
            AsyncStageBTile(b_elements, t, dst,
                [&](uint32_t i) -> const float* {
                    const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    return w_out.raw_as<float>((uint64_t)(k_base + k) * N + col_beg + n);
                }, valid);
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(sB) + stage * b_elements;
            AsyncStageBTile(b_elements, t, dst,
                [&](uint32_t i) -> const __nv_bfloat16* {
                    const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    return w_out.raw_as<__nv_bfloat16>((uint64_t)(k_base + k) * N + col_beg + n);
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
        const uint32_t n_blocks = (K + BK - 1u) / BK;
        stage_a(0u, 0u);
        stage_b(0u, 0u);
        if (n_blocks > 1u) {
            stage_a(BK, 1u);
            stage_b(BK, 1u);
        }
        for (uint32_t j = 0; j < n_blocks; j++) {
            const uint32_t k_base = j * BK;
            const bool has_next = j + 1u < n_blocks;
            const bool has_next2 = j + 2u < n_blocks;
            // Wait for K-block j only: keep block j+1 (and j+2, just issued)
            // in flight — 2 groups per block.
            uint32_t prior = has_next ? 2u : 0u;
            if (has_next2) {
                stage_a(k_base + 2u * BK, (j + 2u) % 3u);
                stage_b(k_base + 2u * BK, (j + 2u) % 3u);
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
                for (uint32_t k4 = 0; k4 < BK / 4u; k4++) {
                    float a[ROW_DIM_PER_THREAD][4];
                    #pragma unroll
                    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++)
                        LoadA4(current_a +
                                   ((t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r) *
                                       BK + k4 * 4u, a[r]);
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
            if (input.dtype() == DType::F32) {
                const float* ca = reinterpret_cast<const float*>(sA) + a_off;
                if (w_out.dtype() == DType::F32) {
                    accumulate(ca, reinterpret_cast<const float*>(sB) + b_off);
                } else {
                    accumulate(ca, reinterpret_cast<const __nv_bfloat16*>(sB) + b_off);
                }
            } else {
                const __nv_bfloat16* ca =
                    reinterpret_cast<const __nv_bfloat16*>(sA) + a_off;
                if (w_out.dtype() == DType::F32) {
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

    // Write output + residual from in(1) (padded to K columns in golden test)
    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        uint32_t gr = row_beg + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r;
        if (gr >= row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            uint32_t gc = col_beg + (t.linear_id & 15u) * COL_DIM_PER_THREAD + c;
            if (gc >= col_end) continue;
            output[(uint64_t)gr * ctx.out_stride + gc] =
                acc[r][c] + (add_res ? residual[(uint64_t)gr * residual_stride + gc] : 0.f);
        }
    }
    return true;
}

__device__ bool GdnOutProjAccumMicroBody(tapid::TileCtx& ctx)
{
    const bool encoded =
        qwen27b::gdn_e2e::HasEncodedDims(ctx.params.extended.metadata);
    qwen27b::gdn_e2e::Dims dims{};
    if (ctx.in_[0] == nullptr || ctx.in_[1] == nullptr ||
        ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 1u)) return false;
    if (encoded && !qwen27b::gdn_e2e::DecodeParams(
                       ctx.params.extended.metadata, &dims)) return false;

    const uint32_t row_beg = ctx.row_beg, row_end = ctx.row_end;
    const uint32_t col_beg = ctx.col_beg, col_end = ctx.col_end;
    const uint32_t K = ctx.K;  // V_DIM
    const uint32_t N = ctx.N;  // hidden
    if (encoded && (K != dims.nv * dims.dv || N == 0u)) return false;
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput residual(ctx.in_[1], ctx.in_dtype);
    // Issue #187: under TP only the residual owner adds the residual; the other
    // ranks emit a pure partial so the ordered sum carries it exactly once.
    const bool add_res = ctx.adds_residual();
    const tapid::RuntimeInput w_out(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);
    const uint32_t residual_stride = encoded ? (uint32_t)TOKEN_COL_CAP : ctx.in_stride;
    const ThreadLayout& t = ctx.tl;
    const uint32_t tile_h = row_end - row_beg, tile_w = col_end - col_beg;

    // Staged thin rows (thin_gemm.cuh ThinStagedGemm), bit-identical.
    if (ctx.in_dtype == DType::F32 && w_out.dtype() == DType::BF16) {
        const __nv_bfloat16* const w[1] = {w_out.raw_as<__nv_bfloat16>()};
        const float* x = input.raw_as<float>();
        if (tapid::ThinStagedEligible<1u>(x, ctx.in_stride, tile_h, w, N, col_beg, tile_w, K)) {
            tapid::ThinStagedGemm<1u>(
                x, ctx.in_stride, row_beg, tile_h, w, N, col_beg, tile_w, K, t.linear_id,
                [&](uint32_t r, uint32_t c, const float* a) {
                    const uint64_t gr = row_beg + r;
                    const uint64_t gc = col_beg + c;
                    output[gr * ctx.out_stride + gc] =
                        a[0] + (add_res ? residual[gr * residual_stride + gc] : 0.f);
                });
            return true;
        }
    }

    // Thin rows (models/workerop/common/thin_gemm.cuh): each thread owns one output column and one
    // row chunk (ThinGemmSlotFor), input and weight streamed directly, residual
    // added at commit. Bit-identical to the staged micro-tile path below.
    if (ctx.in_dtype == DType::F32 && tapid::ThinGemmEligible(tile_h, tile_w)) {
        const tapid::ThinGemmSlot s =
            tapid::ThinGemmSlotFor(t.linear_id, row_beg, row_end, col_beg, col_end);
        if (!s.active) return true;
        return tapid::ThinGemmColumnTagged(
            input.raw_as<float>(), ctx.in_stride, s.row_beg, s.rows, ctx.wt_[0],
            w_out.dtype(), N, s.col, K,
            [&](uint32_t r, float a) {
                const uint64_t gr = s.row_beg + r;
                output[gr * ctx.out_stride + s.col] =
                    a + (add_res ? residual[gr * residual_stride + s.col] : 0.f);
            });
    }

    return GdnOutProjAccumMicroTile(ctx);
}

__device__ bool GdnOutProjAccumBody(tapid::TileCtx& ctx)
{
    // A thin rectangle streams whole; only the staged path is bounded by the
    // 128-column shared-memory micro-tile.
    if (ctx.in_dtype == DType::F32 &&
        tapid::ThinGemmEligible(ctx.row_end - ctx.row_beg, ctx.col_end - ctx.col_beg)) {
        return GdnOutProjAccumMicroBody(ctx);
    }
    bool ok = true;
    for (uint32_t cb = ctx.col_beg; cb < ctx.col_end;
         cb += (uint32_t)COL_DIM_PER_BLOCK) {
        tapid::TileCtx tile = ctx;
        tile.col_beg = cb;
        tile.col_end = min(cb + (uint32_t)COL_DIM_PER_BLOCK, ctx.col_end);
        ok = GdnOutProjAccumMicroBody(tile) && ok;
    }
    return ok;
}

constexpr tapid::KernelDescriptor GDN_OUT_PROJ_ACCUM_DESC = qwen27b::desc::OutProjAccum;

}  // namespace

REGISTER_WORKER_OP(qwen27b_out_proj_accum,
                   qwen27b::op::OutProjAccum,
                   GdnOutProjAccumBody,
                   GDN_OUT_PROJ_ACCUM_DESC);
