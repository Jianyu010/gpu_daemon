// models/workerop/qwen3_6_27b_dense/qkv_proj.cu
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
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "fa_prefill_e2e.cuh"

namespace {

static constexpr uint32_t BK = 16u;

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

// K-loop pipelining (same scheme as down_accum_workerop.cu): the B tile for
// K-block k+1 is issued with cp.async into the other shared buffer while
// K-block k accumulates, and the A tile for k+1 is prefetched into registers.
// Staging latency and one of the two barriers per iteration are thereby hidden
// behind the MAC. K-block order and per-thread FMA order are unchanged, so the
// result is bitwise identical to the synchronous loop.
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
    float* sA = smem;
    // sB is double-buffered: 2 * BK * COL_DIM_PER_BLOCK elements of the weight
    // dtype. (16x132 + 2x16x128) x 4 B ~= 24.8 KB sits under
    // WORKER_OP_MAX_SMEM_BYTES.
    char* sB = reinterpret_cast<char*>(sA + BK * kSAStride);
    const uint32_t b_elements = BK * COL_DIM_PER_BLOCK;
    auto stage_b = [&](uint32_t k_base, uint32_t stage) {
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
        StageTile(ROW_DIM_PER_BLOCK * BK, t,
            [&](uint32_t i) -> float {
                uint32_t m = i / BK, k = i % BK;
                uint32_t gr = row_beg + m, gk = k;
                return (m < tile_h && gk < K) ? X[(uint64_t)gr * in_stride + gk] : 0.f;
            },
            [&](uint32_t i, float v) { sA[(i % BK) * kSAStride + i / BK] = v; });
        stage_b(0u, 0u);
        WaitAsyncStage();
        __syncthreads();

        uint32_t stage = 0u;
        for (uint32_t k_base = 0; k_base < K; k_base += BK) {
            const uint32_t next_k_base = k_base + BK;
            const bool has_next = next_k_base < K;
            PrefetchedTile<8> next_a;
            if (has_next) {
                PrefetchTile(ROW_DIM_PER_BLOCK * BK, t,
                    [&](uint32_t i) -> float {
                        const uint32_t m = i / BK, k = i % BK;
                        const uint32_t gr = row_beg + m, gk = next_k_base + k;
                        return (m < tile_h && gk < K) ? X[(uint64_t)gr * in_stride + gk] : 0.f;
                    }, next_a);
                stage_b(next_k_base, stage ^ 1u);
            }

            auto accumulate_b = [&](auto* current_b) {
                #pragma unroll
                for (uint32_t k = 0; k < BK; k++) {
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
            if (W.dtype() == DType::F32) {
                accumulate_b(reinterpret_cast<const float*>(sB) + stage * b_elements);
            } else {
                accumulate_b(reinterpret_cast<const __nv_bfloat16*>(sB) + stage * b_elements);
            }

            __syncthreads();
            if (has_next) {
                CommitPrefetchedTile(ROW_DIM_PER_BLOCK * BK, t, next_a,
                    [&](uint32_t i, float v) { sA[(i % BK) * kSAStride + i / BK] = v; });
                WaitAsyncStage();
                __syncthreads();
                stage ^= 1u;
            }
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
    qwen27b::fa_e2e::Dims dims{};
    const bool has_dims = qwen27b::fa_e2e::DecodeParams(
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

    const uint32_t NQ  = has_dims ? dims.nq  : qwen27b::kNumQHeads;
    const uint32_t NKV = has_dims ? dims.nkv : qwen27b::kNumKVHeads;
    const uint32_t HD  = has_dims ? dims.hd  : qwen27b::kHeadDim;
    const uint32_t Q_DIM  = NQ * HD;
    const uint32_t GATE_DIM = Q_DIM;
    const uint32_t K_DIM  = NKV * HD;
    const uint32_t V_DIM  = K_DIM;
    const uint32_t QG_SECTION = Q_DIM + GATE_DIM;   // 2*q_dim
    const uint32_t K_SECTION_BEG = QG_SECTION;
    const uint32_t V_SECTION_BEG = QG_SECTION + K_DIM;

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
        GemmTile(input, w_k, output, row_beg, row_end, beg, end, beg - K_SECTION_BEG,
                 K, ctx.in_stride, K_DIM, ctx.out_stride, ctx.tl);
    }
    // v section
    if (col_end > V_SECTION_BEG) {
        uint32_t beg = col_beg > V_SECTION_BEG ? col_beg : V_SECTION_BEG;
        GemmTile(input, w_v, output, row_beg, row_end, beg, col_end, beg - V_SECTION_BEG,
                 K, ctx.in_stride, V_DIM, ctx.out_stride, ctx.tl);
    }
    return true;
}

constexpr tapid::KernelDescriptor QKV_PROJ_DESC = qwen27b::desc::QkvProj;

}  // namespace

REGISTER_WORKER_OP(qwen27b_qkv_proj,
                   qwen27b::op::QkvProj,
                   QkvProjBody,
                   QKV_PROJ_DESC);
