#ifndef KERNELS_EXPERT_FFN_CUH
#define KERNELS_EXPERT_FFN_CUH

#include <cuda_bf16.h>   // __nv_bfloat16 storage + conversions (issue #71 step 5)

#include <type_traits>

#include "thin_gemm.cuh"
#include "tapid/worker_op.cuh"
#include "tools/tile_staging.cuh"

// ---------------------------------------------------------------------------
// Storage-type adapters (issue #71). Storage type is a property of the OPERAND;
// compute type is always float. Every load widens and every store narrows here,
// so the GEMM body below is written once and reads identically for any dtype.
//
// BF16 conversions (not BF16 arithmetic) keep this portable: __float2bfloat16 and
// __bfloat162float exist on every arch CUDA 11+ supports, whereas native bf16 math
// needs sm_80. The A100 has it; the code does not depend on having it.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ElemLoad(const float* p, uint64_t i) { return p[i]; }
__device__ __forceinline__ float ElemLoad(const __nv_bfloat16* p, uint64_t i)
{
    return __bfloat162float(p[i]);
}
__device__ __forceinline__ void ElemStore(float* p, uint64_t i, float v) { p[i] = v; }
__device__ __forceinline__ void ElemStore(__nv_bfloat16* p, uint64_t i, float v)
{
    p[i] = __float2bfloat16(v);
}

// One thread's 8 consecutive values of a shared-memory row as vector loads
// (two float4 for 8 floats, one uint4 for 8 bf16). Replaces 8 scalar
// ElemLoad reads per fragment per k.
template <typename T>
__device__ __forceinline__ void LoadFrag8(const T* p, float* dst)
{
    if constexpr (sizeof(T) == 4u) {
        const float4 v0 = *reinterpret_cast<const float4*>(p);
        const float4 v1 = *reinterpret_cast<const float4*>(p + 4u);
        dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
        dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
    } else {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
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
}

static constexpr uint32_t EXPERT_FFN_BK = 16u;
// GateUp TRIPLE-buffers the A tile (cold activations, the long-latency side)
// and DOUBLE-buffers both weight tiles (L2-resident weights, lookahead 1
// suffices): sA[3][BK][ROW_DIM_PER_BLOCK] + sBg[2][BK][COL_DIM_PER_BLOCK] +
// sBu[2][BK][COL_DIM_PER_BLOCK]. Worst case (TA=TG=TU=float) is
// (3*BK*ROW + 4*BK*COL) * 4 B = 56 KB — deliberately under 64 KB: the A100's
// L1/smem carveout is bucketed, and reserving 72 KB for a full triple buffer
// pushed the persistent kernel from the 64 KB bucket to the 100 KB bucket,
// cutting every other body's L1 by a third (spill-heavy gdn_scan regressed
// 2.3x that way). The persistent launch already opts in via
// cudaFuncAttributeMaxDynamicSharedMemorySize.
static constexpr size_t EXPERT_FFN_GATEUP_SMEM_BYTES =
    (3u * EXPERT_FFN_BK * ROW_DIM_PER_BLOCK +
     4u * EXPERT_FFN_BK * COL_DIM_PER_BLOCK) * sizeof(float);
static constexpr size_t EXPERT_FFN_DOWN_SMEM_BYTES =
    (EXPERT_FFN_BK * ROW_DIM_PER_BLOCK + 2u * EXPERT_FFN_BK * COL_DIM_PER_BLOCK) * sizeof(float);
// Full attention stages one 8x256 K block and one equally sized V block.
// omni_entry is a single persistent kernel, so its dynamic reservation must
// cover the largest registered WorkerOP body, not only the expert FFN bodies.
static constexpr size_t FULL_ATTN_PREFILL_SMEM_BYTES =
    2u * 8u * 256u * sizeof(float);
static constexpr size_t WORKER_OP_MAX_SMEM_BYTES =
    FULL_ATTN_PREFILL_SMEM_BYTES > EXPERT_FFN_GATEUP_SMEM_BYTES
        ? FULL_ATTN_PREFILL_SMEM_BYTES
        : EXPERT_FFN_GATEUP_SMEM_BYTES;
// omni_entry's dynamic-smem launch reserves tapid::capacity::kWorkerSmemBytes
// (core-owned, capacity.cuh) directly and no longer includes this header to
// get it. Keep the two in lockstep: if a future WorkerOP body needs more than
// the largest body known here, this assert catches the mismatch at compile
// time instead of a silent under-reservation on the device.
static_assert(WORKER_OP_MAX_SMEM_BYTES == tapid::capacity::kWorkerSmemBytes,
              "omni_entry reserves kWorkerSmemBytes; the largest registered body must match it");
// Compatibility name for out-of-tree tests that included this header before
// the reservation became WorkerOP-wide.
static constexpr size_t EXPERT_FFN_MAX_SMEM_BYTES = WORKER_OP_MAX_SMEM_BYTES;

// Actual staging bytes for one instantiation. The FP32 case equals the constants
// above; a BF16 tile is half. Callers may reserve the max and use less -- the
// persistent worker launch does exactly that, because one reservation has to cover
// every body it might run, FP32 included.
template <typename TA, typename TG, typename TU>
__host__ __device__ constexpr size_t ExpertFfnGateUpSmemBytes()
{
    return 3u * sizeof(TA) * EXPERT_FFN_BK * ROW_DIM_PER_BLOCK +
           2u * (sizeof(TG) + sizeof(TU)) * EXPERT_FFN_BK * COL_DIM_PER_BLOCK;
}
template <typename TA, typename TB>
__host__ __device__ constexpr size_t ExpertFfnGateUpSmemBytes()
{
    return ExpertFfnGateUpSmemBytes<TA, TB, TB>();
}
template <typename TA, typename TB>
__host__ __device__ constexpr size_t ExpertFfnDownSmemBytes()
{
    return sizeof(TA) * EXPERT_FFN_BK * ROW_DIM_PER_BLOCK +
           2u * sizeof(TB) * EXPERT_FFN_BK * COL_DIM_PER_BLOCK;
}

// ============================================================================
// Expert FFN — the two fused stages of a DeepSeek-style SwiGLU MoE expert.
//
// Decomposition (see doc/phase5_engine/DESIGN_moe_layer.md):
//   Stage 0  GateUpSwiGLU:  H = SiLU(X · Wg) ⊙ (X · Wu)     [M, d_ffn]
//   Stage 1  Down:          Y = H · Wd                       [M, d_model]
//
// Both are single-input / single-output / tile-independent at the scheduler level
// (the SwiGLU "two inputs" gate and up are both formed from X *inside* stage 0, so
// no multi-producer dependency is needed). Down depends on stage 0 by RowStripe:
// a down output tile reduces over all of d_ffn, so it needs the full H row.
//
// These cores take explicit pointers + runtime dims (K, N) and a ThreadLayout, so
// they are reusable by the daemon worker wrappers AND testable standalone without
// DeviceConfig. Tiling/threading matches the existing Gemm kernel: a 256-thread
// (16×16) block computes one ROW_DIM_PER_BLOCK × COL_DIM_PER_BLOCK output tile,
// each thread owning an 8×8 sub-tile, with BK=16 shared-memory K-blocking.
//
// Layout conventions (row-major):
//   X  : [M, K]        stride K   (K = d_model for stage 0)
//   Wg : [K, N]        stride N   (N = d_ffn   for stage 0)
//   Wu : [K, N]        stride N
//   H  : [M, N]        stride N
//   Wd : [K, N]        stride N   (K = d_ffn, N = d_model for stage 1)
//   Y  : [M, N]        stride N
// ============================================================================

// K-tile size for dynamic shared-memory blocking (matches gemm.cu). Lives here with
// the templates that use it -- it also sizes EXPERT_FFN_*_SMEM_BYTES above.
static constexpr uint32_t BK = EXPERT_FFN_BK;

// ---------------------------------------------------------------------------
// Templated tile cores. TA/TB/TC are STORAGE types (activations in / weights /
// output); the accumulator is float regardless -- BF16 storage with an FP32
// accumulator is the standard pairing, and accumulating in BF16 would lose the
// inner product long before the epilogue.
//
// SHARED MEMORY HOLDS THE STORAGE TYPE, NOT FP32. The staged tile stays BF16 all the
// way from HBM to the point of use:
//
//     HBM (BF16) -> L2 (BF16) -> SMEM (BF16) -> register operand -> FP32 accumulator
//
// Widening at the SMEM store would keep the HBM and L2 win (that is where the
// 100 GiB -> 50 GiB lives) but throw away the SMEM half of it: twice the staging
// bytes and twice the LDS/STS traffic for the same tile. It would also foreclose the
// tensor-core path, because a bf16 mma instruction takes BF16 operands -- you cannot
// feed it an FP32 tile. Converting on the way in would have to be undone first.
//
// The accumulator is float because that is what a BF16 GEMM IS, not a compromise:
// tensor-core mma with BF16 inputs has an FP32 accumulator by hardware definition,
// and cuBLAS/CUTLASS/PyTorch all accumulate BF16 products in FP32. Accumulating in
// BF16 would lose the dot product long before the epilogue.
//
// What is still missing versus a production BF16 GEMM is the tensor core itself:
// this is plain SIMT FMA (it does not use tensor cores for FP32 either), so the
// register operands are FP32 scalars widened one element at a time rather than
// packed BF16 mma fragments. Closing that needs ldmatrix + fragment layouts, i.e.
// a kernel rewrite -- but the data path above is now the one that rewrite wants.
//
// The dynamic SMEM RESERVATION does not shrink: omni_entry is one persistent launch
// that reserves EXPERT_FFN_MAX_SMEM_BYTES for every body it may run, and the FP32
// path still needs the full amount. So this buys traffic, not occupancy, until the
// launch stops having to cover FP32 too.
// ---------------------------------------------------------------------------
template <typename TA, typename TG, typename TU, typename TC>
__device__ void GateUpSwiGLUMicroTileStridedT(
    const TA* X, const TG* Wg, const TU* Wu, TC* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N,
    uint32_t input_stride, uint32_t output_stride, uint32_t weight_stride,
    const ThreadLayout& t)
{
    const uint32_t tile_row    = row_beg;
    const uint32_t tile_col    = col_beg;
    const uint32_t tile_height = row_end - row_beg;
    const uint32_t tile_width  = col_end - col_beg;

    float accg[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};
    float accu[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    // One raw byte region carved into independently typed spans: activations,
    // gate weights and up weights may all have different storage dtypes. The A
    // span is TRIPLE-BUFFERED so the K-loop runs lookahead 2 on the cold
    // activation side: A-blocks j and j+1 are in flight while block j
    // accumulates and block j+2 is issued into the buffer block j-1 just
    // vacated (with one CTA per SM there is no second CTA to fill the window,
    // and the loaded-memory latency tail a 1-deep pipeline exposed every
    // iteration needs two K-blocks of MAC to hide). Both weight spans are
    // DOUBLE-BUFFERED with lookahead 1: weights stream from L2, whose latency
    // one K-block of MAC already hides, and keeping them at 2 buffers holds
    // the worst-case carve to 56 KB — inside the A100's 64 KB carveout bucket
    // (see EXPERT_FFN_GATEUP_SMEM_BYTES).
    constexpr uint32_t kAElements = BK * ROW_DIM_PER_BLOCK;
    constexpr uint32_t kBElements = BK * COL_DIM_PER_BLOCK;
    extern __shared__ char ffn_smem[];
    TA* sA0 = reinterpret_cast<TA*>(ffn_smem);
    TA* sA1 = sA0 + kAElements;
    TA* sA2 = sA1 + kAElements;
    TG* sBg0 = reinterpret_cast<TG*>(ffn_smem + 3u * sizeof(TA) * kAElements);
    TG* sBg1 = sBg0 + kBElements;
    TU* sBu0 = reinterpret_cast<TU*>(
        ffn_smem + 3u * sizeof(TA) * kAElements +
        2u * sizeof(TG) * kBElements);
    TU* sBu1 = sBu0 + kBElements;

    if (K != 0) {
        // A tile element i = (m = i / BK, k = i % BK): row-major, so the raw
        // copy lands as sA[m][k] — SOURCE order. cp.async copies contiguous
        // runs and cannot transpose, and adjacent elements being k-adjacent
        // is exactly what the staging wants: global reads coalesce and every
        // staged run stays contiguous in X. No conversion on the way in; the
        // MAC widens at the point of use.
        auto stage_a = [&](uint32_t k_base, uint32_t stage) {
            TA* dst = stage == 0u ? sA0 : (stage == 1u ? sA1 : sA2);
            // Interior fast path: a row-full tile staging a full K-block has
            // every element valid and — with the row stride a multiple of the
            // 16 B group and a 16 B-aligned tensor base — every group aligned
            // at both ends. Proving that once here skips valid()'s kVec calls
            // per group inside AsyncStageBTile (~16 divides+compares per
            // thread per K-block of issue overhead; microbench MODE 3 -
            // MODE 4 priced it at ~0.5 us/K-block). Edge tiles and the last
            // K-block fall back; staged bytes are identical either way.
            constexpr uint32_t kVecA = 16u / (uint32_t)sizeof(TA);
            if (tile_height == ROW_DIM_PER_BLOCK && k_base + BK <= K &&
                input_stride % kVecA == 0u &&
                (reinterpret_cast<uintptr_t>(X) & 15u) == 0u) {
                AsyncStageFullBTile(kAElements, t, dst,
                    [&](uint32_t i) -> const TA* {
                        const uint32_t m = i / BK, k = i % BK;
                        return X + (uint64_t)(tile_row + m) * input_stride + k_base + k;
                    });
                return;
            }
            auto valid = [&](uint32_t i) -> bool {
                const uint32_t m = i / BK, k = i % BK;
                return i < kAElements && m < tile_height && k_base + k < K;
            };
            AsyncStageBTile(kAElements, t, dst,
                [&](uint32_t i) -> const TA* {
                    const uint32_t m = i / BK, k = i % BK;
                    return X + (uint64_t)(tile_row + m) * input_stride + k_base + k;
                }, valid);
        };
        auto valid_b = [&](uint32_t base, uint32_t i) -> bool {
            const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
            return i < kBElements && base + k < K && n < tile_width;
        };
        // Weight fast paths: same proof-once-per-K-block rationale — a
        // column-full tile staging a full K-block, a group-multiple weight
        // stride and 16 B-aligned weight base and column offset.
        constexpr uint32_t kVecG = 16u / (uint32_t)sizeof(TG);
        constexpr uint32_t kVecU = 16u / (uint32_t)sizeof(TU);
        const bool weights_full =
            tile_width == COL_DIM_PER_BLOCK && weight_stride % 8u == 0u &&
            tile_col % 8u == 0u &&
            (reinterpret_cast<uintptr_t>(Wg) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(Wu) & 15u) == 0u;
        static_assert(kVecG == kVecU,
                      "gate and up tiles share one fast-path condition");
        auto stage_bg = [&](uint32_t k_base, uint32_t stage) {
            TG* dst = stage == 0u ? sBg0 : sBg1;
            if (weights_full && k_base + BK <= K) {
                AsyncStageFullBTile(kBElements, t, dst,
                    [&](uint32_t i) -> const TG* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return Wg + (uint64_t)(k_base + k) * weight_stride + tile_col + n;
                    });
                return;
            }
            AsyncStageBTile(kBElements, t, dst,
                [&](uint32_t i) -> const TG* {
                    const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    return Wg + (uint64_t)(k_base + k) * weight_stride + tile_col + n;
                }, [&](uint32_t i) -> bool { return valid_b(k_base, i); });
        };
        auto stage_bu = [&](uint32_t k_base, uint32_t stage) {
            TU* dst = stage == 0u ? sBu0 : sBu1;
            if (weights_full && k_base + BK <= K) {
                AsyncStageFullBTile(kBElements, t, dst,
                    [&](uint32_t i) -> const TU* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return Wu + (uint64_t)(k_base + k) * weight_stride + tile_col + n;
                    });
                return;
            }
            AsyncStageBTile(kBElements, t, dst,
                [&](uint32_t i) -> const TU* {
                    const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                    return Wu + (uint64_t)(k_base + k) * weight_stride + tile_col + n;
                }, [&](uint32_t i) -> bool { return valid_b(k_base, i); });
        };

        // Prologue: A-blocks 0 and 1 in flight, weight-block 0 in flight; the
        // loop's first wait covers block 0. Three cp.async groups are
        // committed per K-block (A, gate, up), which is what the wait prior
        // counts.
        const uint32_t n_blocks = (K + BK - 1u) / BK;
        stage_a(0u, 0u);
        stage_bg(0u, 0u);
        stage_bu(0u, 0u);
        if (n_blocks > 1u) {
            stage_a(BK, 1u);
        }
        for (uint32_t j = 0; j < n_blocks; j++) {
            const uint32_t k_base = j * BK;
            const bool has_next = j + 1u < n_blocks;
            const bool has_next2 = j + 2u < n_blocks;
            // Top of iteration j: stage weight-block j+1 into the ping-pong
            // buffer block j-1 just vacated, and A-block j+2 into the 3-cycle
            // A buffer.
            if (has_next) {
                stage_bg(k_base + BK, (j + 1u) % 2u);
                stage_bu(k_base + BK, (j + 1u) % 2u);
            }
            if (has_next2) {
                stage_a(k_base + 2u * BK, (j + 2u) % 3u);
            }
            // Outstanding groups after these commits: A(j+1) [1] + gate/up of
            // j+1 [2] + A(j+2) [1] = 4 in steady state; 3 once A(j+2) doesn't
            // exist; 0 on the last iteration.
            uint32_t prior = has_next2 ? 4u : (has_next ? 3u : 0u);
            WaitAsyncStage(prior);
            __syncthreads();

            // GateUp owns two 8x8 accumulator fragments and sits at the
            // register ceiling (254/255 with __launch_bounds__(256,1)). The
            // MAC was previously 128 scalar B loads per k per thread — its
            // dominant issue cost. Both fragments are now hoisted once per k
            // (one 16 B vector LDS each) and A is read 4 k at a time (one
            // vector LDS per row), riding on the k4 chunking to keep the live
            // A fragment bounded. Watch ptxas spill numbers: if the two 8-float
            // fragments push past the ceiling, this is the first thing to
            // revert. K-block order and FMA order are unchanged.
            const uint32_t buf = j % 3u;
            const uint32_t bbuf = j % 2u;
            TA* current_a = buf == 0u ? sA0 : (buf == 1u ? sA1 : sA2);
            TG* current_bg = bbuf == 0u ? sBg0 : sBg1;
            TU* current_bu = bbuf == 0u ? sBu0 : sBu1;
            #pragma unroll
            for (uint32_t k4 = 0; k4 < BK / 4u; k4++) {
                float a[ROW_DIM_PER_THREAD][4];
                #pragma unroll
                for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                    const TA* pa = current_a +
                        ((t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r) * BK + k4 * 4u;
                    if constexpr (sizeof(TA) == 4u) {
                        const float4 v = *reinterpret_cast<const float4*>(pa);
                        a[r][0] = v.x; a[r][1] = v.y; a[r][2] = v.z; a[r][3] = v.w;
                    } else {
                        const uint2 v = *reinterpret_cast<const uint2*>(pa);
                        const float2 f0 = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&v.x));
                        const float2 f1 = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&v.y));
                        a[r][0] = f0.x; a[r][1] = f0.y; a[r][2] = f1.x; a[r][3] = f1.y;
                    }
                }
                #pragma unroll
                for (uint32_t kk = 0; kk < 4u; kk++) {
                    const uint32_t k = k4 * 4u + kk;
                    float bg[COL_DIM_PER_THREAD];
                    float bu[COL_DIM_PER_THREAD];
                    LoadFrag8(current_bg + k * COL_DIM_PER_BLOCK +
                                  (t.linear_id & 15u) * COL_DIM_PER_THREAD, bg);
                    LoadFrag8(current_bu + k * COL_DIM_PER_BLOCK +
                                  (t.linear_id & 15u) * COL_DIM_PER_THREAD, bu);
                    #pragma unroll
                    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                        const float ar = a[r][kk];
                        #pragma unroll
                        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                            accg[r][c] += ar * bg[c];
                            accu[r][c] += ar * bu[c];
                        }
                    }
                }
            }

            // All warps done with A buffer j%3 and weight buffer j%2 —
            // iteration j+1 re-fills the weight buffer with weight-block j+2
            // and the A buffer with A-block j+3.
            __syncthreads();
        }
    }

    // SwiGLU epilogue: H = SiLU(g) * u, with SiLU(g) = g / (1 + exp(-g)).
    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r;
        if (global_row >= row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + (t.linear_id & 15u) * COL_DIM_PER_THREAD + c;
            if (global_col >= col_end) continue;
            const float g    = accg[r][c];
            const float silu = g / (1.f + expf(-g));
            ElemStore(H, (uint64_t)global_row * output_stride + global_col,
                      silu * accu[r][c]);
        }
    }
}

// A Job rectangle is chosen by the SOP strategy and may be wider/taller than
// the compiled shared-memory micro-tile. WorkerOP owns that SIMT subdivision.
template <typename TA, typename TG, typename TU, typename TC>
__device__ void GateUpSwiGLUTileStridedT(
    const TA* X, const TG* Wg, const TU* Wu, TC* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N,
    uint32_t input_stride, uint32_t output_stride, uint32_t weight_stride,
    const ThreadLayout& t)
{
    // Thin rows (thin_gemm.cuh): every thread owns one output column and
    // row chunk (ThinGemmSlotFor) and streams X and the gate/up weights
    // directly -- no staging, no barriers. Bit-identical to the micro-tile path
    // below. F32 activations only: that is the production instantiation, and it
    // keeps the megakernel from growing a thin copy for every activation dtype.
    if constexpr (std::is_same<TA, float>::value && std::is_same<TC, float>::value) {
        if (tapid::ThinGemmEligible(row_end - row_beg, col_end - col_beg)) {
            const tapid::ThinGemmSlot s = tapid::ThinGemmSlotFor(
                t.linear_id, row_beg, row_end, col_beg, col_end);
            if (s.active) {
                tapid::ThinGemmColumn2(
                    X, input_stride, s.row_beg, s.rows, Wg, Wu,
                    weight_stride, s.col, K,
                    [&](uint32_t r, float g, float u) {
                        const float silu = g / (1.f + expf(-g));
                        H[(uint64_t)(s.row_beg + r) * output_stride + s.col] = silu * u;
                    });
            }
            return;
        }
    }
    for (uint32_t rb = row_beg; rb < row_end; rb += ROW_DIM_PER_BLOCK) {
        const uint32_t re = min(rb + (uint32_t)ROW_DIM_PER_BLOCK, row_end);
        for (uint32_t cb = col_beg; cb < col_end; cb += COL_DIM_PER_BLOCK) {
            const uint32_t ce = min(cb + (uint32_t)COL_DIM_PER_BLOCK, col_end);
            GateUpSwiGLUMicroTileStridedT(
                X, Wg, Wu, H, rb, re, cb, ce, K, N,
                input_stride, output_stride, weight_stride, t);
            __syncthreads();
        }
    }
}

// Source-compatible convenience for expert pools, whose Wg and Wu share one dtype.
template <typename TA, typename TB, typename TC>
__device__ void GateUpSwiGLUTileStridedT(
    const TA* X, const TB* Wg, const TB* Wu, TC* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N,
    uint32_t input_stride, uint32_t output_stride, uint32_t weight_stride,
    const ThreadLayout& t)
{
    GateUpSwiGLUTileStridedT<TA, TB, TB, TC>(
        X, Wg, Wu, H, row_beg, row_end, col_beg, col_end, K, N,
        input_stride, output_stride, weight_stride, t);
}

template <typename TA, typename TG, typename TU, typename TC>
__device__ void GateUpSwiGLUTileT(
    const TA* X, const TG* Wg, const TU* Wu, TC* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t)
{
    GateUpSwiGLUTileStridedT(
        X, Wg, Wu, H, row_beg, row_end, col_beg, col_end,
        K, N, K, N, N, t);
}

template <typename TA, typename TB, typename TC>
__device__ void GateUpSwiGLUTileT(
    const TA* X, const TB* Wg, const TB* Wu, TC* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t)
{
    GateUpSwiGLUTileT<TA, TB, TB, TC>(
        X, Wg, Wu, H, row_beg, row_end, col_beg, col_end, K, N, t);
}

template <typename TA, typename TB, typename TC>
__device__ void DownMicroTileStridedT(
    const TA* Hin, const TB* Wd, TC* Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N,
    uint32_t input_stride, uint32_t output_stride, uint32_t weight_stride,
    const ThreadLayout& t)
{
    const uint32_t tile_row    = row_beg;
    const uint32_t tile_col    = col_beg;
    const uint32_t tile_height = row_end - row_beg;
    const uint32_t tile_width  = col_end - col_beg;

    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    extern __shared__ char ffn_smem[];
    TA* sA = reinterpret_cast<TA*>(ffn_smem);
    TB* sB = reinterpret_cast<TB*>(ffn_smem + sizeof(TA) * BK * ROW_DIM_PER_BLOCK);

    if (K != 0) {
        StageTile(ROW_DIM_PER_BLOCK * BK, t,
            [&](uint32_t i) -> float {
                uint32_t m = i / BK;
                uint32_t k = i % BK;
                uint32_t global_row = tile_row + m;
                uint32_t global_k   = k;
                return (m < tile_height && global_k < K)
                    ? ElemLoad(Hin, (uint64_t)global_row * input_stride + global_k) : 0.f;
            },
            [&](uint32_t i, float v) { ElemStore(sA, (i % BK) * ROW_DIM_PER_BLOCK + i / BK, v); });
        auto valid_b = [&](uint32_t base, uint32_t i) -> bool {
            const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
            return i < BK * COL_DIM_PER_BLOCK && base + k < K && n < tile_width;
        };
        AsyncStageBTile(BK * COL_DIM_PER_BLOCK, t, sB,
            [&](uint32_t i) -> const TB* {
                const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                return Wd + (uint64_t)k * weight_stride + tile_col + n;
            }, [&](uint32_t i) -> bool { return valid_b(0u, i); });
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
                        const uint32_t global_row = tile_row + m;
                        const uint32_t global_k = next_k_base + k;
                        return (m < tile_height && global_k < K)
                            ? ElemLoad(Hin, (uint64_t)global_row * input_stride + global_k) : 0.f;
                    }, next_a);
                AsyncStageBTile(BK * COL_DIM_PER_BLOCK, t,
                    sB + (stage ^ 1u) * BK * COL_DIM_PER_BLOCK,
                    [&](uint32_t i) -> const TB* {
                        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
                        return Wd + (uint64_t)(next_k_base + k) * weight_stride + tile_col + n;
                    }, [&](uint32_t i) -> bool { return valid_b(next_k_base, i); });
            }

            TB* current_b = sB + stage * BK * COL_DIM_PER_BLOCK;
            #pragma unroll
            for (uint32_t k = 0; k < BK; k++) {
                #pragma unroll
                for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                    const float a = ElemLoad(sA, k * ROW_DIM_PER_BLOCK + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r);
                    #pragma unroll
                    for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                        acc[r][c] += a * ElemLoad(current_b, k * COL_DIM_PER_BLOCK + (t.linear_id & 15u) * COL_DIM_PER_THREAD + c);
                    }
                }
            }

            __syncthreads();
            if (has_next) {
                CommitPrefetchedTile(ROW_DIM_PER_BLOCK * BK, t, next_a,
                    [&](uint32_t i, float v) { ElemStore(sA, (i % BK) * ROW_DIM_PER_BLOCK + i / BK, v); });
                WaitAsyncStage();
                __syncthreads();
                stage ^= 1u;
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + (t.linear_id >> 4u) * ROW_DIM_PER_THREAD + r;
        if (global_row >= row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + (t.linear_id & 15u) * COL_DIM_PER_THREAD + c;
            if (global_col >= col_end) continue;
            ElemStore(Y, (uint64_t)global_row * output_stride + global_col, acc[r][c]);
        }
    }
}

template <typename TA, typename TB, typename TC>
__device__ void DownTileStridedT(
    const TA* Hin, const TB* Wd, TC* Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N,
    uint32_t input_stride, uint32_t output_stride, uint32_t weight_stride,
    const ThreadLayout& t)
{
    for (uint32_t rb = row_beg; rb < row_end; rb += ROW_DIM_PER_BLOCK) {
        const uint32_t re = min(rb + (uint32_t)ROW_DIM_PER_BLOCK, row_end);
        for (uint32_t cb = col_beg; cb < col_end; cb += COL_DIM_PER_BLOCK) {
            const uint32_t ce = min(cb + (uint32_t)COL_DIM_PER_BLOCK, col_end);
            DownMicroTileStridedT(
                Hin, Wd, Y, rb, re, cb, ce, K, N,
                input_stride, output_stride, weight_stride, t);
            __syncthreads();
        }
    }
}

template <typename TA, typename TB, typename TC>
__device__ void DownTileT(
    const TA* Hin, const TB* Wd, TC* Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t)
{
    DownTileStridedT(
        Hin, Wd, Y, row_beg, row_end, col_beg, col_end,
        K, N, K, N, N, t);
}


// Stage 0: H[rows, cols] = SiLU(X·Wg) ⊙ (X·Wu) over the output tile
// [row_beg,row_end) × [col_beg,col_end). K = inner dim (d_model), N = H width (d_ffn).
__device__ void GateUpSwiGLUTile(
    const float* X, const float* Wg, const float* Wu, float* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t);

// Stage 1: Y[rows, cols] = H·Wd over the output tile [row_beg,row_end) × [col_beg,col_end).
// Runtime-dim GEMM. K = inner dim (d_ffn), N = Y width (d_model).
__device__ void DownTile(
    const float* H, const float* Wd, float* Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t);

__device__ bool GateUpSwiGLUBody(tapid::TileCtx& ctx);
__device__ bool DownBody(tapid::TileCtx& ctx);

#endif // KERNELS_EXPERT_FFN_CUH
