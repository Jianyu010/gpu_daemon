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
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"

namespace {

// sA row stride padded +4: the transposed StageTile store ((i%16)*128 is
// always bank 0) was a 16-way bank conflict; with +4 every lane lands on its
// own bank, and every fragment read below stays 16-byte aligned for float4.
constexpr uint32_t kSAStride = (uint32_t)ROW_DIM_PER_BLOCK + 4u;

// One thread's 8 consecutive values of a shared-memory row, as two 16-byte
// loads. B rows: the warp's lanes hit 4 distinct 16-byte windows (broadcast
// within a window) — full smem bandwidth. A rows: pure broadcast. The scalar
// loop this replaces re-read B once per (r, c) at a 4-way conflict.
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
    const float4 v0 = *reinterpret_cast<const float4*>(row);
    const float4 v1 = *reinterpret_cast<const float4*>(row + 4u);
    const float2 f00 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(&v0.x));
    const float2 f01 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(&v0.z));
    const float2 f10 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(&v1.x));
    const float2 f11 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(&v1.z));
    dst[0] = f00.x; dst[1] = f00.y; dst[2] = f01.x; dst[3] = f01.y;
    dst[4] = f10.x; dst[5] = f10.y; dst[6] = f11.x; dst[7] = f11.y;
}

// K-tile size for shared-memory K-blocking. Matches the BK the in-tree GEMM and
// the shipped Down body use. sA[BK][ROW_DIM_PER_BLOCK+4] (padded against the
// transposed-store bank conflict) + the double-buffered sB[2][BK][COL_DIM_PER_BLOCK]
//   = (16x132 + 2x16x128) x 4 B ~= 24.8 KB, under the runner's reservation.
constexpr uint32_t kBK = 16u;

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
    const tapid::RuntimeOutput Y(ctx.out_, ctx.out_dtype);
    const uint32_t K = ctx.K;
    const ThreadLayout& t = ctx.tl;

    const uint32_t tile_row    = ctx.row_beg;
    const uint32_t tile_col    = ctx.col_beg;
    const uint32_t tile_height = ctx.row_end - ctx.row_beg;
    const uint32_t tile_width  = ctx.col_end - ctx.col_beg;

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
            Y[i] = a + res[i];
        };
        return tapid::ThinGemmColumnTagged(
            H.raw_as<float>(), ctx.in_stride, s.row_beg, s.rows,
            ctx.wt_[0], Wd.dtype(), ctx.weight_stride, s.col, K, emit);
    }

    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    extern __shared__ float smem[];
    float* sA = smem;
    char* sB = reinterpret_cast<char*>(sA + kBK * kSAStride);
    const uint32_t b_elements = kBK * COL_DIM_PER_BLOCK;
    auto stage_b = [&](uint32_t k_base, uint32_t stage) {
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
        StageTile(ROW_DIM_PER_BLOCK * kBK, t,
            [&](uint32_t i) -> float {
                uint32_t m = i / kBK;
                uint32_t k = i % kBK;
                uint32_t global_row = tile_row + m;
                uint32_t global_k   = k;
                return (m < tile_height && global_k < K)
                    ? H[(uint64_t)global_row * ctx.in_stride + global_k] : 0.f;
            },
            [&](uint32_t i, float v) { sA[(i % kBK) * kSAStride + i / kBK] = v; });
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
                        const uint32_t global_k = next_k_base + k;
                        return (m < tile_height && global_k < K)
                            ? H[(uint64_t)global_row * ctx.in_stride + global_k] : 0.f;
                    }, next_a);
                stage_b(next_k_base, stage ^ 1u);
            }

            auto accumulate_b = [&](auto* current_b) {
                #pragma unroll
                for (uint32_t k = 0; k < kBK; k++) {
                    // Hoist both fragments into registers once per k: the B row
                    // (this thread's 8 consecutive columns) is loaded ONCE
                    // instead of once per (r, c), and every LDS is a 16-byte
                    // vector access. Accumulation stays k-ascending per
                    // (r, c), so results are bitwise identical.
                    float b[COL_DIM_PER_THREAD];
                    LoadFragment(current_b + k * COL_DIM_PER_BLOCK +
                                     (t.linear_id & 15u) * COL_DIM_PER_THREAD, b);
                    float a[ROW_DIM_PER_THREAD];
                    LoadFragment(sA + k * kSAStride +
                                     (t.linear_id >> 4u) * ROW_DIM_PER_THREAD, a);
                    #pragma unroll
                    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                        #pragma unroll
                        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++)
                            acc[r][c] += a[r] * b[c];
                    }
                }
            };
            if (Wd.dtype() == DType::F32) {
                accumulate_b(reinterpret_cast<const float*>(sB) + stage * b_elements);
            } else {
                accumulate_b(reinterpret_cast<const __nv_bfloat16*>(sB) + stage * b_elements);
            }

            __syncthreads();
            if (has_next) {
                CommitPrefetchedTile(ROW_DIM_PER_BLOCK * kBK, t, next_a,
                    [&](uint32_t i, float v) { sA[(i % kBK) * kSAStride + i / kBK] = v; });
                WaitAsyncStage();
                __syncthreads();
                stage ^= 1u;
            }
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
                acc[r][c] + res[(uint64_t)global_row * ctx.out_stride + global_col];
        }
    }
    return true;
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
