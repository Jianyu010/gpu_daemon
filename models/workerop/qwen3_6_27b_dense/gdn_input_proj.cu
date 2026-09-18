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

// Tiled GEMM with separate weight/output column offsets.
// out_col: where the result goes in Y. wt_off: column offset within W.
//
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
    const uint32_t tile_row = row_beg;
    const uint32_t tile_h   = row_end - row_beg;
    const uint32_t tile_w   = out_col_end - out_col_beg;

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
                            (uint64_t)(tile_row + m) * in_stride + k_base + k);
                    });
            } else {
                AsyncStageFullBTile(kAElements, t,
                    reinterpret_cast<__nv_bfloat16*>(sA) + stage * kAElements,
                    [&](uint32_t i) -> const __nv_bfloat16* {
                        const uint32_t m = i / BK, k = i % BK;
                        return X.raw_as<__nv_bfloat16>(
                            (uint64_t)(tile_row + m) * in_stride + k_base + k);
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
                        (uint64_t)(tile_row + m) * in_stride + k_base + k);
                }, valid);
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(sA) + stage * kAElements;
            AsyncStageBTile(kAElements, t, dst,
                [&](uint32_t i) -> const __nv_bfloat16* {
                    const uint32_t m = i / BK, k = i % BK;
                    return X.raw_as<__nv_bfloat16>(
                        (uint64_t)(tile_row + m) * in_stride + k_base + k);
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
