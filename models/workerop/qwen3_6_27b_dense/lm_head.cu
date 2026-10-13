// models/workerop/qwen3_6_27b_dense/lm_head.cu
//
// LmHead WorkerOP for the Qwen3.6-27B output head.
//
// [rows, 5120] x [5120, 248320] with the vocab split into kLmHeadSubBlock-wide
// weight sub-blocks: logits never fit a stage carrier (kVocab >
// TOKEN_COL_CAP), so sub-block s's (max, argmax) is fused into output
// columns 2s/2s+1 and ArgmaxReduce picks the final token. A job covers
// consecutive sub-blocks [col_beg/2, col_end/2) — one per job on the thin
// path, several on the staged path (kMaxJobsPerStage forces wider jobs at
// large row counts).
//
// Two bodies, matching the GEMM-family split (dense_gemm_workerop.cu):
//   * thin (rows <= 32): one thread per weight column streamed straight from
//     HBM (models/workerop/common/thin_gemm.cuh), then a block-wide
//     (max, argmax) reduce — no staging, no padding;
//   * staged: the 128x128 cp.async micro-tile; each thread keeps the max of
//     its own 8 columns in registers and the row group's 16 lanes reduce it
//     by warp shuffle.
//
// The micro-kernel matches dense_gemm_workerop.cu; the differences are the
// epilogue and the weight column mapping, which is the body's own contract
// (desc::LmHead carries WeightExtentRule::OpDefined for exactly this reason).
#include "tapid/worker_op.cuh"
#include "tools/tile_fragment.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/workerop/common/thin_gemm.cuh"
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

constexpr unsigned kFull = 0xFFFFFFFFu;

// (max, argmax) packed into one orderable 64-bit word so a shared-memory
// atomicMax reduces both at once: the high half maps float order onto
// unsigned order, the low half is the BIT-INVERTED token id (kVocab < 2^32).
// The inversion matters on an exact float tie: atomicMax keeps the larger
// word, and a larger ~idx is a SMALLER vocab index — so the tie-break lands
// on the lowest vocab position, matching torch.argmax's first-occurrence
// contract and the staged path's strict-> column scan. (A plain idx would
// hand ties to the highest index, and the winner would depend on nothing
// but which columns tied.)
__device__ __forceinline__ unsigned long long PackArgmax(float v, uint32_t idx)
{
    const uint32_t u = __float_as_uint(v);
    const uint32_t key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)key << 32) | (uint32_t)~idx;
}

__device__ __forceinline__ float UnpackArgmaxValue(unsigned long long p)
{
    const uint32_t key = (uint32_t)(p >> 32);
    return __uint_as_float((key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key);
}

// One kLmHeadSubBlock-column weight sub-tile of the job. The thread's
// per-row max over its own 8 columns stays in registers (rows are
// partitioned by (t.linear_id >> 4)); the caller reduces across the row
// group's 16 lanes and commits the sub-block's 2 output columns.
__device__ void LmHeadMicroTile(tapid::TileCtx& ctx, uint32_t weight_col_base,
                                float* best, uint32_t* best_idx)
{
    const tapid::RuntimeInput X(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput W(ctx.wt_[0], ctx.weight_dtype(0));
    const uint32_t K = ctx.K;
    const ThreadLayout& t = ctx.tl;

    const uint32_t tile_row    = ctx.row_beg;
    const uint32_t tile_height = ctx.row_end - ctx.row_beg;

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
    // The weight tile comes from the job's vocab sub-block, not from the
    // job's output columns: weight columns [weight_col_base, weight_col_base
    // + kLmHeadSubBlock) hold the logits of those vocab positions — see
    // LmHeadBody.
    auto stage_b = [&](uint32_t k_base, uint32_t stage) {
        const uint32_t kVecB = W.dtype() == DType::F32 ? 4u : 8u;
        if (k_base + kBK <= K &&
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
            const uint32_t k = i / COL_DIM_PER_BLOCK;
            return i < b_elements && k_base + k < K;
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

    // Per-thread max over the thread's own 8 columns. Ascending column order
    // with a strict > keeps the lowest vocab index on ties, matching
    // torch.argmax's contract.
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r;
        float v = -INFINITY;
        uint32_t idx = 0u;
        if (global_row < ctx.row_end) {
            #pragma unroll
            for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                if (acc[r][c] > v) {
                    v = acc[r][c];
                    idx = weight_col_base + (t.linear_id & 15u) * COL_DIM_PER_THREAD + c;
                }
            }
        }
        best[r] = v;
        best_idx[r] = idx;
    }
}

// Thin rows: every thread computes one weight column's logits for its row
// chunk straight from HBM, then a shared-memory atomicMax over packed
// (max, argmax) words reduces the sub-block. Output columns [col_beg,
// col_beg+1) hold the pair.
__device__ bool LmHeadThin(tapid::TileCtx& ctx, uint32_t sub_begin)
{
    const ThreadLayout& t = ctx.tl;
    const uint32_t rows = ctx.row_end - ctx.row_beg;
    const uint32_t wcol_base = sub_begin * qwen27b::kLmHeadSubBlock;

    const tapid::RuntimeInput X(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput W(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeOutput out(ctx.out_, ctx.out_dtype);

    extern __shared__ float smem[];
    unsigned long long* s_best = reinterpret_cast<unsigned long long*>(smem);

    const tapid::ThinGemmSlot s = tapid::ThinGemmSlotFor(
        t.linear_id, ctx.row_beg, ctx.row_end, wcol_base,
        wcol_base + qwen27b::kLmHeadSubBlock);

    if (t.linear_id < rows)
        s_best[t.linear_id] = PackArgmax(-INFINITY, 0u);
    __syncthreads();

    const bool streamed = [&]() {
        if (!s.active) return true;
        auto emit = [&](uint32_t r, float a) {
            atomicMax(s_best + (s.row_beg - ctx.row_beg) + r, PackArgmax(a, s.col));
        };
        return tapid::ThinGemmColumnTagged(
            X.raw_as<float>(), ctx.in_stride, s.row_beg, s.rows,
            ctx.wt_[0], W.dtype(), ctx.weight_stride, s.col, ctx.K, emit);
    }();
    __syncthreads();

    if (t.linear_id < rows) {
        const unsigned long long p = s_best[t.linear_id];
        const uint64_t o = (uint64_t)(ctx.row_beg + t.linear_id) * ctx.out_stride + ctx.col_beg;
        out[o] = UnpackArgmaxValue(p);
        out[o + 1u] = (float)(uint32_t)~(uint32_t)(p & 0xFFFFFFFFu);
    }
    return streamed;
}

// Staged rows: one 128x128 micro-tile per sub-block; the row group's 16
// lanes (t.linear_id>>4 owns the row group, t.linear_id&15 its 16 column
// slices) shuffle-reduce the per-thread max and lane 0 commits the
// sub-block's 2 output columns.
__device__ bool LmHeadStaged(tapid::TileCtx& ctx, uint32_t sub_begin,
                             uint32_t sub_count)
{
    const ThreadLayout& t = ctx.tl;
    const tapid::RuntimeOutput out(ctx.out_, ctx.out_dtype);

    float best[ROW_DIM_PER_THREAD];
    uint32_t best_idx[ROW_DIM_PER_THREAD];

    for (uint32_t sb = 0; sb < sub_count; sb++) {
        LmHeadMicroTile(ctx, sub_begin * qwen27b::kLmHeadSubBlock +
                                 sb * qwen27b::kLmHeadSubBlock,
                        best, best_idx);
        #pragma unroll
        for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
            float v = best[r];
            uint32_t idx = best_idx[r];
            #pragma unroll
            for (uint32_t off = 8u; off > 0u; off >>= 1) {
                const float ov = __shfl_down_sync(kFull, v, off, 16u);
                const uint32_t oi = __shfl_down_sync(kFull, idx, off, 16u);
                // Tie-break toward the LOWEST vocab position. A descending
                // -offset shuffle tree combines lanes in a fixed non-ascending
                // order (lane 0 folds 8,4,12,2,... before 1), so strict > on
                // an exact float tie keeps whichever index the tree happened
                // to reach first, not the smallest column. Compare (value,
                // index) lexicographically, as WarpArgMax does for the same
                // reason in the partials reducer.
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            const uint32_t global_row = ctx.row_beg + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r;
            if ((t.linear_id & 15u) == 0u && global_row < ctx.row_end) {
                const uint64_t o = (uint64_t)global_row * ctx.out_stride + ctx.col_beg + 2u * sb;
                out[o] = v;
                out[o + 1u] = (float)idx;
            }
        }
    }
    return true;
}

__device__ bool LmHeadBody(tapid::TileCtx& ctx)
{
    // A job's output columns [col_beg, col_end) are its sub-block slots:
    // output cols 2s/2s+1 hold weight sub-block s's fused (max, argmax),
    // s = col_beg/2. One sub-block = kLmHeadSubBlock weight columns.
    if (ctx.in_[0] == nullptr || ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 1u) ||
        ctx.K == 0u || ctx.col_beg % 2u != 0u ||
        (ctx.col_end - ctx.col_beg) % 2u != 0u) {
        return false;
    }
    const uint32_t sub_begin = ctx.col_beg / 2u;
    const uint32_t sub_count = (ctx.col_end - ctx.col_beg) / 2u;
    if (sub_begin >= qwen27b::kLmHeadSubBlocks ||
        sub_begin + sub_count > qwen27b::kLmHeadSubBlocks) {
        return false;
    }

    const uint32_t tile_height = ctx.row_end - ctx.row_beg;
    if (sub_count == 1u && ctx.in_dtype == DType::F32 &&
        tapid::ThinGemmEligible(tile_height, qwen27b::kLmHeadSubBlock)) {
        return LmHeadThin(ctx, sub_begin);
    }
    return LmHeadStaged(ctx, sub_begin, sub_count);
}

}  // namespace

// {1 input, 1 weight, RowStripe, GemmLike} — descriptor frozen in the
// contract header §4. RowStripe: ArgmaxReduce may read a row's partial only
// once every sub-block slot of that row is written.
REGISTER_WORKER_OP(qwen27b_lm_head,
                   qwen27b::op::LmHead,
                   LmHeadBody,
                   qwen27b::desc::LmHead);
