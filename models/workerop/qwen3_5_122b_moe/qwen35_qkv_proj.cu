// models/workerop/qwen3_5_122b_moe/qwen35_qkv_proj.cu
//
// Stage 0 of the FullMixer (FA) SOP: fused QKV projection.
//   hidden_states [rows, hidden] → [q | gate | k | v]
//
// Three weights (k-major, [in, out]):
//   weight(0): Wq [hidden, q_dim + gate_dim]
//   weight(1): Wk [hidden, k_dim]
//   weight(2): Wv [hidden, v_dim]
//
// Output layout: [q(q_dim) | gate(q_dim) | k(k_dim) | v(v_dim)].
//   The q+gate section comes from ONE GEMM with Wq; the golden arranges Wq's
//   columns as [q columns | gate columns] so no reorder happens here.
//
// Production and reduced widths are decoded from the metadata word. DenseWeight
// roles occupy the final KernelParams word, so dimension metadata must not use
// the historical split_k alias.

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/workerop/common/thin_gemm.cuh"
#include "tools/tile_fragment.cuh"
#include "models/model_assembly/qwen3_5_122b_moe/mixer_contract.cuh"
#include "fa_prefill_e2e.cuh"
#include "models/workerop/qwen3_5_122b_moe/hf_projection.cuh"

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

// K-loop pipelining (same scheme as down_accum_workerop.cu): sA (input dtype)
// keeps source order ([row][k] — cp.async cannot transpose) and sB (weight
// dtype) is [k][col]; all TRIPLE-BUFFERED — K-blocks j and j+1 stay in flight
// while block j accumulates, and block j+2 is issued at the top of iteration j
// into the buffer block j-1 just vacated.
// K-block order and per-thread FMA order are unchanged, so the result is
// bitwise identical to the synchronous loop.
__device__ void GemmMicroTile(
    tapid::RuntimeInput X, tapid::RuntimeInput W, tapid::RuntimeOutput Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t out_col_beg, uint32_t out_col_end, uint32_t wt_col_off,
    uint32_t K, uint32_t in_stride, uint32_t weight_stride, uint32_t out_stride,
    const ThreadLayout& t)
{
    const uint32_t tile_h = row_end - row_beg;
    const uint32_t tile_w = out_col_end - out_col_beg;

    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    extern __shared__ float smem[];
    char* sA = reinterpret_cast<char*>(smem);
    char* sB = sA + 3u * kAElements * (X.dtype() == DType::F32 ? 4u : 2u);
    const uint32_t b_elements = kBElements;
    // A tile element i = (m = i / BK, k = i % BK): row-major, so the raw copy
    // lands as sA[m][k]. Adjacent elements are k-adjacent — global reads
    // coalesce (64 B runs per 16 lanes) and the BF16 pair path of
    // AsyncStageBTile pairs k-consecutive elements, which are contiguous in X.
    // (A k-major destination layout would need a transpose, which cp.async
    // cannot do — and would pair m-adjacent elements, which are in_stride
    // apart in X.)
    auto stage_a = [&](uint32_t k_base, uint32_t stage) {
        // Interior fast path: a row-full tile staging a full K-block has every
        // element valid and — with the row stride a multiple of the 16 B group
        // and a 16 B-aligned tensor base — every group aligned at both ends.
        // Proving that once here skips valid()'s kVec calls per group inside
        // AsyncStageBTile (~16 divides+compares per thread per K-block of
        // issue overhead; microbench MODE 3 - MODE 4 priced it at ~0.5
        // us/K-block). Edge tiles and the last K-block fall back; staged bytes
        // are identical either way.
        const uint32_t kVecA = X.dtype() == DType::F32 ? 4u : 8u;
        if (tile_h == ROW_DIM_PER_BLOCK && k_base + BK <= K &&
            in_stride % kVecA == 0u &&
            (reinterpret_cast<uintptr_t>(X.raw_as<float>(0u)) & 15u) == 0u) {
            if (X.dtype() == DType::F32) {
                AsyncStageFullBTile(kAElements, t,
                    reinterpret_cast<float*>(sA) + stage * kAElements,
                    [&](uint32_t i) -> const float* {
                        const uint32_t m = i / BK, k = i % BK;
                        return X.raw_as<float>(
                            (uint64_t)(row_beg + m) * in_stride + k_base + k);
                    });
            } else {
                AsyncStageFullBTile(kAElements, t,
                    reinterpret_cast<__nv_bfloat16*>(sA) + stage * kAElements,
                    [&](uint32_t i) -> const __nv_bfloat16* {
                        const uint32_t m = i / BK, k = i % BK;
                        return X.raw_as<__nv_bfloat16>(
                            (uint64_t)(row_beg + m) * in_stride + k_base + k);
                    });
            }
            return;
        }
        auto valid = [&](uint32_t i) -> bool {
            const uint32_t m = i / BK, k = i % BK;
            return i < kAElements && m < tile_h && k_base + k < K;
        };
        if (X.dtype() == DType::F32) {
            float* dst = reinterpret_cast<float*>(sA) + stage * kAElements;
            AsyncStageBTile(kAElements, t, dst,
                [&](uint32_t i) -> const float* {
                    const uint32_t m = i / BK, k = i % BK;
                    return X.raw_as<float>(
                        (uint64_t)(row_beg + m) * in_stride + k_base + k);
                }, valid);
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(sA) + stage * kAElements;
            AsyncStageBTile(kAElements, t, dst,
                [&](uint32_t i) -> const __nv_bfloat16* {
                    const uint32_t m = i / BK, k = i % BK;
                    return X.raw_as<__nv_bfloat16>(
                        (uint64_t)(row_beg + m) * in_stride + k_base + k);
                }, valid);
        }
    };
    auto stage_b = [&](uint32_t k_base, uint32_t stage) {
        // Interior fast path: a column-full tile staging a full K-block, a
        // 16 B-aligned weight base and column offset, and a group-multiple
        // weight stride — same proof-once-per-K-block rationale as stage_a.
        const uint32_t kVecB = W.dtype() == DType::F32 ? 4u : 8u;
        if (tile_w == COL_DIM_PER_BLOCK && k_base + BK <= K &&
            weight_stride % kVecB == 0u && wt_col_off % kVecB == 0u &&
            (reinterpret_cast<uintptr_t>(W.raw_as<float>(0u)) & 15u) == 0u) {
            if (W.dtype() == DType::F32) {
                AsyncStageFullBTile(b_elements, t,
                    reinterpret_cast<float*>(sB) + stage * b_elements,
                    [&](uint32_t i) -> const float* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return W.raw_as<float>((uint64_t)(k_base + k) * weight_stride + wt_col_off + n);
                    });
            } else {
                AsyncStageFullBTile(b_elements, t,
                    reinterpret_cast<__nv_bfloat16*>(sB) + stage * b_elements,
                    [&](uint32_t i) -> const __nv_bfloat16* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return W.raw_as<__nv_bfloat16>((uint64_t)(k_base + k) * weight_stride + wt_col_off + n);
                    });
            }
            return;
        }
        auto valid = [&](uint32_t i) -> bool {
            const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
            return i < b_elements && k_base + k < K && n < tile_w;
        };
        if (W.dtype() == DType::F32) {
            float* dst = reinterpret_cast<float*>(sB) + stage * b_elements;
            AsyncStageBTile(b_elements, t, dst,
                [&](uint32_t i) -> const float* {
                    const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    return W.raw_as<float>((uint64_t)(k_base + k) * weight_stride + wt_col_off + n);
                }, valid);
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(sB) + stage * b_elements;
            AsyncStageBTile(b_elements, t, dst,
                [&](uint32_t i) -> const __nv_bfloat16* {
                    const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    return W.raw_as<__nv_bfloat16>((uint64_t)(k_base + k) * weight_stride + wt_col_off + n);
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

    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        uint32_t gr = row_beg + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r;
        if (gr >= row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            uint32_t gc = out_col_beg + (t.linear_id & 15u) * COL_DIM_PER_THREAD + c;
            if (gc >= out_col_end) continue;
            Y[(uint64_t)gr * out_stride + gc] = acc[r][c];
        }
    }
}

__device__ void GemmTile(
    tapid::RuntimeInput X, tapid::RuntimeInput W, tapid::RuntimeOutput Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t out_col_beg, uint32_t out_col_end, uint32_t wt_col_off,
    uint32_t K, uint32_t in_stride, uint32_t weight_stride, uint32_t out_stride,
    const ThreadLayout& t)
{
    // Thin rows (models/workerop/common/thin_gemm.cuh): each thread owns one section column and
    // one row chunk (ThinGemmSlotFor); X and W are streamed directly.
    // Bit-identical to the staged micro-tile path below.
    const uint32_t tile_h = row_end - row_beg;
    const uint32_t tile_w = out_col_end - out_col_beg;
    // Staged thin rows (thin_gemm.cuh ThinStagedGemm), bit-identical.
    if (X.dtype() == DType::F32 && W.dtype() == DType::BF16) {
        const __nv_bfloat16* const w[1] = {W.raw_as<__nv_bfloat16>()};
        const float* x = X.raw_as<float>();
        if (tapid::ThinStagedEligible<1u>(x, in_stride, tile_h, w, weight_stride,
                                          wt_col_off, tile_w, K)) {
            tapid::ThinStagedGemm<1u>(
                x, in_stride, row_beg, tile_h, w, weight_stride, wt_col_off, tile_w, K,
                t.linear_id,
                [&](uint32_t r, uint32_t c, const float* a) {
                    Y[(uint64_t)(row_beg + r) * out_stride + out_col_beg + c] = a[0];
                });
            return;
        }
    }
    if (X.dtype() == DType::F32 && tapid::ThinGemmEligible(tile_h, tile_w)) {
        const tapid::ThinGemmSlot s = tapid::ThinGemmSlotFor(
            t.linear_id, row_beg, row_end, out_col_beg, out_col_end);
        if (!s.active) return;
        tapid::ThinGemmColumnTagged(
            X.raw_as<float>(), in_stride, s.row_beg, s.rows,
            W.dtype() == DType::BF16 ? (const void*)W.raw_as<__nv_bfloat16>()
                                     : (const void*)W.raw_as<float>(),
            W.dtype(),
            weight_stride, wt_col_off + (s.col - out_col_beg), K,
            [&](uint32_t r, float a) {
                Y[(uint64_t)(s.row_beg + r) * out_stride + s.col] = a;
            });
        return;
    }

    for (uint32_t cb = out_col_beg; cb < out_col_end; cb += COL_DIM_PER_BLOCK) {
        const uint32_t ce = min(cb + (uint32_t)COL_DIM_PER_BLOCK, out_col_end);
        GemmMicroTile(X, W, Y, row_beg, row_end, cb, ce,
                      wt_col_off + cb - out_col_beg, K, in_stride,
                      weight_stride, out_stride, t);
    }
}

__device__ bool QkvProjBody(tapid::TileCtx& ctx)
{
    qwen35_122b::mixer::fa_e2e::Dims dims{};
    const bool has_dims = qwen35_122b::mixer::fa_e2e::DecodeParams(
        ctx.params.extended.metadata, &dims);
    if (ctx.in_[0] == nullptr || ctx.out_ == nullptr ||
        ctx.wt_[0] == nullptr || ctx.wt_[1] == nullptr ||
        ctx.wt_[2] == nullptr || !tapid::RuntimeTileStorageSupported(ctx, 3u)) {
        return false;
    }
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput w_q(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeInput w_k(ctx.wt_[1], ctx.weight_dtype(1));
    const tapid::RuntimeInput w_v(ctx.wt_[2], ctx.weight_dtype(2));
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);

    const uint32_t row_beg = ctx.row_beg, row_end = ctx.row_end;
    const uint32_t col_beg = ctx.col_beg, col_end = ctx.col_end;
    const uint32_t K = ctx.K;   // hidden

    const uint32_t NQ  = has_dims ? dims.nq  : qwen35_122b::mixer::kNumQHeads;
    const uint32_t NKV = has_dims ? dims.nkv : qwen35_122b::mixer::kNumKVHeads;
    const uint32_t HD  = has_dims ? dims.hd  : qwen35_122b::mixer::kHeadDim;
    const uint32_t Q_DIM  = NQ * HD;
    const uint32_t GATE_DIM = Q_DIM;
    const uint32_t K_DIM  = NKV * HD;
    const uint32_t V_DIM  = K_DIM;
    const uint32_t QG_SECTION = Q_DIM + GATE_DIM;   // 2*q_dim
    const uint32_t K_SECTION_BEG = QG_SECTION;
    const uint32_t V_SECTION_BEG = QG_SECTION + K_DIM;

#if defined(TAPID_FA_HF_OPERANDS) && TAPID_FA_HF_OPERANDS
    // Pinned Qwen MoE prefill K/V uses eight outer K splits in HF.
    const bool hf_kv=K==3072u && K_DIM==512u && ctx.input_block_[0]!=nullptr &&
        ctx.input_block_[0]->token_row_n==1024u && ctx.in_dtype==DType::F32 &&
        ctx.out_dtype==DType::F32 && ctx.weight_dtype(1)==DType::BF16 && ctx.weight_dtype(2)==DType::BF16;
#else
    constexpr bool hf_kv=false;
#endif

    // q+gate section
    if (col_beg < QG_SECTION) {
        uint32_t end = col_end < QG_SECTION ? col_end : QG_SECTION;
        GemmTile(input, w_q, output, row_beg, row_end, col_beg, end, col_beg,
                 K, ctx.in_stride, QG_SECTION, ctx.out_stride, ctx.tl);
    }
    // k section
    if (col_end > K_SECTION_BEG && col_beg < V_SECTION_BEG) {
        uint32_t beg = col_beg > K_SECTION_BEG ? col_beg : K_SECTION_BEG;
        uint32_t end = col_end < V_SECTION_BEG ? col_end : V_SECTION_BEG;
        if(hf_kv)tapid::accuracy::SplitProjection(ctx.in_as<float>(0),ctx.wt_as<__nv_bfloat16>(1),ctx.out_as<float>(),
            row_beg,row_end,beg,end,beg-K_SECTION_BEG,K,ctx.in_stride,K_DIM,ctx.out_stride,384u);
        else GemmTile(input, w_k, output, row_beg, row_end, beg, end, beg - K_SECTION_BEG,
                      K, ctx.in_stride, K_DIM, ctx.out_stride, ctx.tl);
    }
    // v section
    if (col_end > V_SECTION_BEG) {
        uint32_t beg = col_beg > V_SECTION_BEG ? col_beg : V_SECTION_BEG;
        if(hf_kv)tapid::accuracy::SplitProjection(ctx.in_as<float>(0),ctx.wt_as<__nv_bfloat16>(2),ctx.out_as<float>(),
            row_beg,row_end,beg,col_end,beg-V_SECTION_BEG,K,ctx.in_stride,V_DIM,ctx.out_stride,384u);
        else GemmTile(input, w_v, output, row_beg, row_end, beg, col_end, beg - V_SECTION_BEG,
                      K, ctx.in_stride, V_DIM, ctx.out_stride, ctx.tl);
    }
    return true;
}

constexpr tapid::KernelDescriptor QKV_PROJ_DESC = qwen35_122b::mixer::desc::QkvProj;

}  // namespace

REGISTER_WORKER_OP(qwen35_122b_qkv_proj,
                   qwen35_122b::op::QkvProj,
                   QkvProjBody,
                   QKV_PROJ_DESC);
