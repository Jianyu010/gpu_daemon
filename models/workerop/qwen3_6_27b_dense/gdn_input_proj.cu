// models/workerop/qwen3_6_27b_dense/gdn_input_proj.cu
//
// Stage 1 of the GDN LinearMixer SOP: fused qkvz + ba projection.
// Takes RMSNorm output, produces [qkv | z | ba] in one pass.
//
// 2 weights:
//   weight(0): w_qkvz_kmajor [K, QKVZ_DIM]  (real: [5120, 16384])
//   weight(1): w_ba_kmajor   [K, BA_DIM]    (real: [5120, 96])
// Output: [qkv(QKV_DIM) | z(V_DIM) | ba(BA_DIM)]
//   real: qkv=10240, z=6144, ba=96, total=16480
//
// Column layout:
//   cols [0, QKVZ_DIM):      GEMM with weight(0)  — q+k+v+z
//   cols [QKVZ_DIM, N):      GEMM with weight(1)  — b+a

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/workerop/common/thin_gemm.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "gdn_prefill_e2e.cuh"

namespace {

static constexpr uint32_t BK = 16u;  // K-tile size for shared-memory GEMM blocking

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

// Tiled GEMM with separate weight/output column offsets.
// out_col: where the result goes in Y. wt_off: column offset within W.
//
// K-loop pipelining (same scheme as down_accum_workerop.cu): the B tile for
// K-block k+1 is issued with cp.async into the other shared buffer while
// K-block k accumulates, and the A tile for k+1 is prefetched into registers.
// K-block order and per-thread FMA order are unchanged, so the result is
// bitwise identical to the synchronous loop.
__device__ void GemmMicroTile(
    tapid::RuntimeInput X, tapid::RuntimeInput W, tapid::RuntimeOutput Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t out_col_beg, uint32_t out_col_end, uint32_t wt_col_off,
    uint32_t K, uint32_t in_stride, uint32_t weight_stride, uint32_t out_stride,
    const ThreadLayout& t)
{
    const uint32_t tile_row = row_beg;
    const uint32_t tile_h   = row_end - row_beg;
    const uint32_t tile_w   = out_col_end - out_col_beg;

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
                uint32_t gr = tile_row + m, gk = k;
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
                        const uint32_t gr = tile_row + m, gk = next_k_base + k;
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
        uint32_t gr = tile_row + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r;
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

__device__ bool GdnInputProjBody(tapid::TileCtx& ctx)
{
    const bool encoded =
        qwen27b::gdn_e2e::HasEncodedDims(ctx.params.extended.metadata);
    qwen27b::gdn_e2e::Dims dims{};
    if (ctx.in_[0] == nullptr || ctx.wt_[0] == nullptr ||
        ctx.wt_[1] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 2u) ||
        (encoded && !qwen27b::gdn_e2e::DecodeParams(
                       ctx.params.extended.metadata, &dims))) {
        return false;
    }

    const uint32_t row_beg  = ctx.row_beg;
    const uint32_t row_end  = ctx.row_end;
    const uint32_t col_beg  = ctx.col_beg;
    const uint32_t col_end  = ctx.col_end;
    const uint32_t K_raw    = ctx.K;           // input width (may include tail)
    const uint32_t N        = ctx.N;           // total output width
    const bool has_tail = !encoded && (K_raw != qwen27b::kHidden);
    const uint32_t K = has_tail ? (K_raw - 2u) : K_raw;
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput w_qkvz(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeInput w_ba(ctx.wt_[1], ctx.weight_dtype(1));
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);

    // weight(0): qkvz_proj [K, QKVZ_DIM]. We derive QKVZ_DIM from N and BA_DIM.
    // BA_DIM = 2 * num_v_heads, which for real model is 96.
    // For robustness we read BA_DIM from the golden's weight shape via N.
    // Actually, the contract defines: N = qkv_dim + value_dim + 2*num_v_heads.
    // For testing, we let the caller supply the split via the descriptor.
    const uint32_t QKV_DIM = encoded
        ? 2u * dims.nk * dims.dk + dims.nv * dims.dv
        : qwen27b::kLinQkvDim;
    const uint32_t V_DIM = encoded
        ? dims.nv * dims.dv
        : qwen27b::kLinVDim;
    const uint32_t QKVZ_DIM = has_tail
        ? (uint32_t)input[K_raw - 2u]
        : QKV_DIM + V_DIM;
    const uint32_t BA_DIM = has_tail
        ? (uint32_t)input[K_raw - 1u]
        : (encoded ? 2u * dims.nv : qwen27b::kLinValueHeads * 2u);
    const uint32_t DATA_DIM = QKVZ_DIM + BA_DIM;
    if (encoded && (K == 0u || N != DATA_DIM + 4u)) {
        return false;
    }

    // Dispatch to the correct weight based on column range.
    if (col_beg < QKVZ_DIM) {
        uint32_t w0_end = col_end;
        if (w0_end > QKVZ_DIM) w0_end = QKVZ_DIM;
        GemmTile(input, w_qkvz, output,
                 row_beg, row_end, col_beg, w0_end, col_beg,
                 K, ctx.in_stride, QKVZ_DIM, ctx.out_stride, ctx.tl);
    }
    if (col_end > QKVZ_DIM && col_beg < DATA_DIM) {
        uint32_t out_beg = (col_beg > QKVZ_DIM) ? col_beg : QKVZ_DIM;
        uint32_t out_end = (col_end < DATA_DIM) ? col_end : DATA_DIM;
        uint32_t wt_beg  = (col_beg > QKVZ_DIM) ? (col_beg - QKVZ_DIM) : 0u;
        GemmTile(input, w_ba, output,
                 row_beg, row_end, out_beg, out_end, wt_beg,
                 K, ctx.in_stride, BA_DIM, ctx.out_stride, ctx.tl);
    }
    if (encoded && col_end > DATA_DIM) {
        const uint32_t meta_beg = col_beg > DATA_DIM ? col_beg : DATA_DIM;
        const uint32_t meta_end = col_end < DATA_DIM + 4u ? col_end : DATA_DIM + 4u;
        const float meta[4] = {
            (float)dims.nk, (float)dims.dk, (float)dims.nv, (float)dims.dv};
        for (uint32_t i = ctx.tl.linear_id;
             i < (row_end - row_beg) * (meta_end - meta_beg);
             i += ctx.tl.stride) {
            const uint32_t r = row_beg + i / (meta_end - meta_beg);
            const uint32_t c = meta_beg + i % (meta_end - meta_beg);
            output[(uint64_t)r * ctx.out_stride + c] = meta[c - DATA_DIM];
        }
    }
    return true;
}

constexpr tapid::KernelDescriptor GDN_INPUT_PROJ_DESC =
    qwen27b::desc::GdnInputProj;

}  // namespace

REGISTER_WORKER_OP(qwen27b_gdn_input_proj,
                   qwen27b::op::GdnInputProj,
                   GdnInputProjBody,
                   GDN_INPUT_PROJ_DESC);
