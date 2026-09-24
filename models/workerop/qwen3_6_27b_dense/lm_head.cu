// models/workerop/qwen3_6_27b_dense/lm_head.cu
//
// LmHead WorkerOP for the Qwen3.6-27B output head.
//
// [rows, 5120] x [5120, 248320] with the vocab chunked: logits never fit a
// stage carrier (kVocab > TOKEN_COL_CAP), so one job covers one vocab chunk
// (kLmHeadChunk; ctx.col_beg/2 is the chunk id) and the chunk-local
// (max, argmax) is fused into the job's 2 output columns instead of
// materializing logits. ArgmaxReduce reduces the kLmHeadPartialCols-wide
// partial row.
//
// The micro-kernel (256-thread 8x8 micro-tile, BK=16 cp.async triple-buffered
// K loop) matches dense_gemm_workerop.cu; the differences are the epilogue
// and the weight column mapping, which is the body's own contract (desc::LmHead
// carries WeightExtentRule::OpDefined for exactly this reason).
#include "tapid/worker_op.cuh"
#include "tools/tile_fragment.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"

namespace {

constexpr uint32_t kBK = 16u;

constexpr uint32_t kAElements = (uint32_t)ROW_DIM_PER_BLOCK * kBK;
constexpr uint32_t kBElements = kBK * (uint32_t)COL_DIM_PER_BLOCK;

static_assert(3u * (kAElements + kBElements) * sizeof(float) <=
                  tapid::capacity::kWorkerSmemBytes,
              "triple-buffered K-tiles must fit omni_entry's reservation");
static_assert(ROW_DIM_PER_THREAD == 8u && COL_DIM_PER_THREAD == 8u,
              "the fragment loads are written for the 8x8 micro-tile");

// One 128-column weight sub-tile of the job's vocab chunk. The thread's
// per-row running (max, argmax) lives in registers: rows are partitioned by
// (t.linear_id >> 4), so no cross-thread reduction is needed within the job.
__device__ bool LmHeadMicroTile(tapid::TileCtx& ctx, uint32_t weight_col_base,
                                uint32_t sub_cols, float* best,
                                uint32_t* best_idx)
{
    const tapid::RuntimeInput X(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput W(ctx.wt_[0], ctx.weight_dtype(0));
    const uint32_t K = ctx.K;
    const ThreadLayout& t = ctx.tl;

    const uint32_t tile_row    = ctx.row_beg;
    const uint32_t tile_height = ctx.row_end - ctx.row_beg;
    const uint32_t tile_width  = sub_cols;

    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    extern __shared__ float smem[];
    char* sA = reinterpret_cast<char*>(smem);
    char* sB = sA + 3u * kAElements * (X.dtype() == DType::F32 ? 4u : 2u);
    const uint32_t b_elements = kBElements;
    auto stage_a = [&](uint32_t k_base, uint32_t stage) {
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
    // The weight tile comes from the job's vocab chunk, not from the job's
    // output columns: weight columns [weight_col_base, weight_col_base +
    // tile_width) hold the logits of vocab positions
    // [chunk_base + cb, ...) — see LmHeadBody.
    auto stage_b = [&](uint32_t k_base, uint32_t stage) {
        const uint32_t kVecB = W.dtype() == DType::F32 ? 4u : 8u;
        if (tile_width == COL_DIM_PER_BLOCK && k_base + kBK <= K &&
            ctx.weight_stride % kVecB == 0u && weight_col_base % kVecB == 0u &&
            (reinterpret_cast<uintptr_t>(W.raw_as<float>(0u)) & 15u) == 0u) {
            if (W.dtype() == DType::F32) {
                AsyncStageFullBTile(b_elements, t,
                    reinterpret_cast<float*>(sB) + stage * b_elements,
                    [&](uint32_t i) -> const float* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return W.raw_as<float>((uint64_t)(k_base + k) * ctx.weight_stride + weight_col_base + n);
                    });
            } else {
                AsyncStageFullBTile(b_elements, t,
                    reinterpret_cast<__nv_bfloat16*>(sB) + stage * b_elements,
                    [&](uint32_t i) -> const __nv_bfloat16* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return W.raw_as<__nv_bfloat16>((uint64_t)(k_base + k) * ctx.weight_stride + weight_col_base + n);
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
                    return W.raw_as<float>((uint64_t)(k_base + k) * ctx.weight_stride + weight_col_base + n);
                }, valid);
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(sB) + stage * b_elements;
            AsyncStageBTile(b_elements, t, dst,
                [&](uint32_t i) -> const __nv_bfloat16* {
                    const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    return W.raw_as<__nv_bfloat16>((uint64_t)(k_base + k) * ctx.weight_stride + weight_col_base + n);
                }, valid);
        }
    };

    if (K != 0u) {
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
            uint32_t prior = has_next ? 2u : 0u;
            if (has_next2) {
                stage_a(k_base + 2u * kBK, (j + 2u) % 3u);
                stage_b(k_base + 2u * kBK, (j + 2u) % 3u);
                prior += 2u;
            }
            WaitAsyncStage(prior);
            __syncthreads();

            auto accumulate = [&](auto* current_a, auto* current_b) {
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

            __syncthreads();
        }
    }

    // Argmax epilogue instead of a store: ascending vocab order with a strict
    // > keeps the lowest index on ties, matching torch.argmax's contract.
    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r;
        if (global_row >= ctx.row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t local_col = (t.linear_id & 15u) * COL_DIM_PER_THREAD + c;
            if (local_col >= tile_width) continue;
            if (acc[r][c] > best[r]) {
                best[r] = acc[r][c];
                best_idx[r] = weight_col_base + local_col;
            }
        }
    }
    return true;
}

__device__ bool LmHeadBody(tapid::TileCtx& ctx)
{
    // A job IS one vocab chunk's partial slot: 2 output columns
    // (max, argmax), and the chunk id recovers the weight column range.
    if (ctx.in_[0] == nullptr || ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 1u) ||
        ctx.K == 0u || ctx.col_beg % 2u != 0u ||
        ctx.col_end - ctx.col_beg != 2u) {
        return false;
    }
    const uint32_t chunk = ctx.col_beg / 2u;
    if (chunk >= qwen27b::kLmHeadChunks) {
        return false;
    }
    const uint32_t chunk_base = chunk * qwen27b::kLmHeadChunk;
    const uint32_t chunk_cols = min(qwen27b::kLmHeadChunk,
                                    qwen27b::kVocab - chunk_base);

    const ThreadLayout& t = ctx.tl;
    float best[ROW_DIM_PER_THREAD];
    uint32_t best_idx[ROW_DIM_PER_THREAD];
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        best[r] = -INFINITY;
        best_idx[r] = 0u;
    }

    for (uint32_t cb = 0; cb < chunk_cols; cb += (uint32_t)COL_DIM_PER_BLOCK) {
        tapid::TileCtx tile = ctx;
        tile.col_beg = cb;
        tile.col_end = min(cb + (uint32_t)COL_DIM_PER_BLOCK, chunk_cols);
        LmHeadMicroTile(tile, chunk_base + cb, tile.col_end - tile.col_beg,
                        best, best_idx);
    }

    // kVocab < 2^24: the token id is exactly representable as F32, so the
    // partial pair rides the stage's F32 carrier without an int side channel.
    const tapid::RuntimeOutput out(ctx.out_, ctx.out_dtype);
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = ctx.row_beg + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r;
        if (global_row >= ctx.row_end) continue;
        const uint64_t o = (uint64_t)global_row * ctx.out_stride + ctx.col_beg;
        out[o] = best[r];
        out[o + 1u] = (float)best_idx[r];
    }
    return true;
}

}  // namespace

// {1 input, 1 weight, RowStripe, GemmLike} — descriptor frozen in the
// contract header §4. RowStripe: ArgmaxReduce may read a row's partial only
// once every chunk slot of that row is written.
REGISTER_WORKER_OP(qwen27b_lm_head,
                   qwen27b::op::LmHead,
                   LmHeadBody,
                   qwen27b::desc::LmHead);
