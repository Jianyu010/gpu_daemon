#ifndef KERNELS_EXPERT_FFN_CUH
#define KERNELS_EXPERT_FFN_CUH

#include <cuda_bf16.h>   // __nv_bfloat16 storage + conversions (issue #71 step 5)
#include <type_traits>

#include "auxiliary.cuh"
#include "buffer_types.cuh"
#include "tapid/worker_op.cuh"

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

// Keep storage-typed next tiles compact. BF16 values are paired in one 32-bit
// register; widening an entire next tile to FP32 made GateUp hit the register
// ceiling before any latency could be hidden.
template <typename T>
struct PrefetchedStorageTile {
    using Word = typename std::conditional<sizeof(T) == 2, uint32_t, T>::type;
    static constexpr uint32_t kSlots = sizeof(T) == 2 ? 4u : 8u;
    Word values[kSlots];
};

template <typename T>
__device__ __forceinline__ uint16_t StorageBits16(T value)
{
    union { T typed; uint16_t bits; } u;
    u.typed = value;
    return u.bits;
}

template <typename T>
__device__ __forceinline__ T StorageFromBits16(uint16_t bits)
{
    union { T typed; uint16_t bits; } u;
    u.bits = bits;
    return u.typed;
}

template <typename T, typename Load>
__device__ __forceinline__ void PrefetchTileStorage(
    uint32_t total, const ThreadLayout& t, Load load,
    PrefetchedStorageTile<T>& prefetched)
{
    if constexpr (sizeof(T) == 2) {
        #pragma unroll
        for (uint32_t slot = 0; slot < 4; slot++) {
            const uint32_t lo_i = t.linear_id + (2u * slot) * t.stride;
            const uint32_t hi_i = lo_i + t.stride;
            const uint16_t lo = lo_i < total ? StorageBits16(load(lo_i)) : 0u;
            const uint16_t hi = hi_i < total ? StorageBits16(load(hi_i)) : 0u;
            uint32_t packed = (uint32_t)lo | ((uint32_t)hi << 16);
            HoldPrefetched(packed);
            prefetched.values[slot] = packed;
        }
    } else {
        #pragma unroll
        for (uint32_t slot = 0; slot < 8; slot++) {
            const uint32_t i = t.linear_id + slot * t.stride;
            T value{};
            if (i < total) value = load(i);
            HoldPrefetched(value);
            prefetched.values[slot] = value;
        }
    }
}

template <typename T, typename Store>
__device__ __forceinline__ void CommitPrefetchedTileStorage(
    uint32_t total, const ThreadLayout& t,
    const PrefetchedStorageTile<T>& prefetched, Store store)
{
    if constexpr (sizeof(T) == 2) {
        #pragma unroll
        for (uint32_t slot = 0; slot < 4; slot++) {
            const uint32_t lo_i = t.linear_id + (2u * slot) * t.stride;
            const uint32_t hi_i = lo_i + t.stride;
            const uint32_t packed = prefetched.values[slot];
            if (lo_i < total) store(lo_i, StorageFromBits16<T>((uint16_t)packed));
            if (hi_i < total) store(hi_i, StorageFromBits16<T>((uint16_t)(packed >> 16)));
        }
    } else {
        #pragma unroll
        for (uint32_t slot = 0; slot < 8; slot++) {
            const uint32_t i = t.linear_id + slot * t.stride;
            if (i < total) store(i, prefetched.values[slot]);
        }
    }
}

static constexpr uint32_t EXPERT_FFN_BK = 16u;
static constexpr size_t EXPERT_FFN_GATEUP_SMEM_BYTES =
    (EXPERT_FFN_BK * ROW_DIM_PER_BLOCK + 2u * EXPERT_FFN_BK * COL_DIM_PER_BLOCK) * sizeof(float);
static constexpr size_t EXPERT_FFN_DOWN_SMEM_BYTES =
    (EXPERT_FFN_BK * ROW_DIM_PER_BLOCK + EXPERT_FFN_BK * COL_DIM_PER_BLOCK) * sizeof(float);
static constexpr size_t EXPERT_FFN_MAX_SMEM_BYTES = EXPERT_FFN_GATEUP_SMEM_BYTES;

// Actual staging bytes for one instantiation. The FP32 case equals the constants
// above; a BF16 tile is half. Callers may reserve the max and use less -- the
// persistent worker launch does exactly that, because one reservation has to cover
// every body it might run, FP32 included.
template <typename TA, typename TG, typename TU>
__host__ __device__ constexpr size_t ExpertFfnGateUpSmemBytes()
{
    return sizeof(TA) * EXPERT_FFN_BK * ROW_DIM_PER_BLOCK +
           (sizeof(TG) + sizeof(TU)) * EXPERT_FFN_BK * COL_DIM_PER_BLOCK;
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
           sizeof(TB) * EXPERT_FFN_BK * COL_DIM_PER_BLOCK;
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

    // One raw byte region carved into independently typed spans: activations, gate
    // weights and up weights may all have different storage dtypes.
    extern __shared__ char ffn_smem[];
    TA* sA  = reinterpret_cast<TA*>(ffn_smem);
    TG* sBg = reinterpret_cast<TG*>(ffn_smem + sizeof(TA) * BK * ROW_DIM_PER_BLOCK);
    TU* sBu = reinterpret_cast<TU*>(
        ffn_smem + sizeof(TA) * BK * ROW_DIM_PER_BLOCK +
        sizeof(TG) * BK * COL_DIM_PER_BLOCK);

    auto load_a = [&](uint32_t base, uint32_t i) -> float {
                uint32_t m = i / BK;   // row within tile
                uint32_t k = i % BK;   // k within this BK block
                uint32_t global_row = tile_row + m;
                uint32_t global_k   = base + k;
                return (m < tile_height && global_k < K)
                    ? ElemLoad(X, (uint64_t)global_row * input_stride + global_k) : 0.f;
    };
    auto store_a = [&](uint32_t i, float v) {
        ElemStore(sA, (i % BK) * ROW_DIM_PER_BLOCK + i / BK, v);
    };
    auto load_b = [&](uint32_t base, uint32_t i) -> float2 {
                uint32_t k = i / COL_DIM_PER_BLOCK;   // k within this BK block
                uint32_t n = i % COL_DIM_PER_BLOCK;   // col within tile
                uint32_t global_k   = base + k;
                uint32_t global_col = tile_col + n;
                bool ok = (global_k < K && n < tile_width);
                return make_float2(
                    ok ? ElemLoad(Wg, (uint64_t)global_k * weight_stride + global_col) : 0.f,
                    ok ? ElemLoad(Wu, (uint64_t)global_k * weight_stride + global_col) : 0.f);
    };
    auto store_b = [&](uint32_t i, float2 v) {
        ElemStore(sBg, i, v.x);
        ElemStore(sBu, i, v.y);
    };
    auto load_a_storage = [&](uint32_t base, uint32_t i) -> TA {
        const uint32_t m = i / BK, k = i % BK;
        const uint32_t global_row = tile_row + m, global_k = base + k;
        return (m < tile_height && global_k < K)
            ? X[(uint64_t)global_row * input_stride + global_k] : TA{};
    };
    auto load_bg_storage = [&](uint32_t base, uint32_t i) -> TG {
        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
        const uint32_t global_k = base + k, global_col = tile_col + n;
        return (global_k < K && n < tile_width)
            ? Wg[(uint64_t)global_k * weight_stride + global_col] : TG{};
    };
    auto load_bu_storage = [&](uint32_t base, uint32_t i) -> TU {
        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
        const uint32_t global_k = base + k, global_col = tile_col + n;
        return (global_k < K && n < tile_width)
            ? Wu[(uint64_t)global_k * weight_stride + global_col] : TU{};
    };

    if (K != 0) {
        StageTile(ROW_DIM_PER_BLOCK * BK, t,
            [&](uint32_t i) -> float { return load_a(0, i); }, store_a);
        StageTileU<TAPID_STAGE_UNROLL, float2>(BK * COL_DIM_PER_BLOCK, t,
            [&](uint32_t i) -> float2 { return load_b(0, i); }, store_b);
        __syncthreads();

        for (uint32_t k_base = 0; k_base < K; k_base += BK) {
            const uint32_t next_k_base = k_base + BK;
            const bool has_next = next_k_base < K;
            PrefetchedStorageTile<TA> next_a;
            PrefetchedStorageTile<TG> next_bg;
            PrefetchedStorageTile<TU> next_bu;
            if (has_next) {
                PrefetchTileStorage<TA>(ROW_DIM_PER_BLOCK * BK, t,
                    [&](uint32_t i) -> TA { return load_a_storage(next_k_base, i); }, next_a);
                PrefetchTileStorage<TG>(BK * COL_DIM_PER_BLOCK, t,
                    [&](uint32_t i) -> TG { return load_bg_storage(next_k_base, i); }, next_bg);
                PrefetchTileStorage<TU>(BK * COL_DIM_PER_BLOCK, t,
                    [&](uint32_t i) -> TU { return load_bu_storage(next_k_base, i); }, next_bu);
            }

            #pragma unroll
            for (uint32_t k = 0; k < BK; k++) {
                #pragma unroll
                for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                    const float a = ElemLoad(sA, k * ROW_DIM_PER_BLOCK + t.y * ROW_DIM_PER_THREAD + r);
                    #pragma unroll
                    for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                        accg[r][c] += a * ElemLoad(sBg, k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c);
                        accu[r][c] += a * ElemLoad(sBu, k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c);
                    }
                }
            }

            __syncthreads();
            if (has_next) {
                CommitPrefetchedTileStorage<TA>(ROW_DIM_PER_BLOCK * BK, t, next_a,
                    [&](uint32_t i, TA v) { sA[(i % BK) * ROW_DIM_PER_BLOCK + i / BK] = v; });
                CommitPrefetchedTileStorage<TG>(BK * COL_DIM_PER_BLOCK, t, next_bg,
                    [&](uint32_t i, TG v) { sBg[i] = v; });
                CommitPrefetchedTileStorage<TU>(BK * COL_DIM_PER_BLOCK, t, next_bu,
                    [&](uint32_t i, TU v) { sBu[i] = v; });
                __syncthreads();
            }
        }
    }

    // SwiGLU epilogue: H = SiLU(g) * u, with SiLU(g) = g / (1 + exp(-g)).
    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + t.y * ROW_DIM_PER_THREAD + r;
        if (global_row >= row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + t.x * COL_DIM_PER_THREAD + c;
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

    auto load_a = [&](uint32_t base, uint32_t i) -> float {
                uint32_t m = i / BK;
                uint32_t k = i % BK;
                uint32_t global_row = tile_row + m;
                uint32_t global_k   = base + k;
                return (m < tile_height && global_k < K)
                    ? ElemLoad(Hin, (uint64_t)global_row * input_stride + global_k) : 0.f;
    };
    auto store_a = [&](uint32_t i, float v) {
        ElemStore(sA, (i % BK) * ROW_DIM_PER_BLOCK + i / BK, v);
    };
    auto load_b = [&](uint32_t base, uint32_t i) -> float {
                uint32_t k = i / COL_DIM_PER_BLOCK;
                uint32_t n = i % COL_DIM_PER_BLOCK;
                uint32_t global_k   = base + k;
                uint32_t global_col = tile_col + n;
                return (global_k < K && n < tile_width)
                    ? ElemLoad(Wd, (uint64_t)global_k * weight_stride + global_col) : 0.f;
    };
    auto store_b = [&](uint32_t i, float v) { ElemStore(sB, i, v); };
    auto load_a_storage = [&](uint32_t base, uint32_t i) -> TA {
        const uint32_t m = i / BK, k = i % BK;
        const uint32_t global_row = tile_row + m, global_k = base + k;
        return (m < tile_height && global_k < K)
            ? Hin[(uint64_t)global_row * input_stride + global_k] : TA{};
    };
    auto load_b_storage = [&](uint32_t base, uint32_t i) -> TB {
        const uint32_t k = i / COL_DIM_PER_BLOCK, n = i % COL_DIM_PER_BLOCK;
        const uint32_t global_k = base + k, global_col = tile_col + n;
        return (global_k < K && n < tile_width)
            ? Wd[(uint64_t)global_k * weight_stride + global_col] : TB{};
    };

    if (K != 0) {
        StageTile(ROW_DIM_PER_BLOCK * BK, t,
            [&](uint32_t i) -> float { return load_a(0, i); }, store_a);
        StageTile(BK * COL_DIM_PER_BLOCK, t,
            [&](uint32_t i) -> float { return load_b(0, i); }, store_b);
        __syncthreads();

        for (uint32_t k_base = 0; k_base < K; k_base += BK) {
            const uint32_t next_k_base = k_base + BK;
            const bool has_next = next_k_base < K;
            PrefetchedStorageTile<TA> next_a;
            PrefetchedStorageTile<TB> next_b;
            if (has_next) {
                PrefetchTileStorage<TA>(ROW_DIM_PER_BLOCK * BK, t,
                    [&](uint32_t i) -> TA { return load_a_storage(next_k_base, i); }, next_a);
                PrefetchTileStorage<TB>(BK * COL_DIM_PER_BLOCK, t,
                    [&](uint32_t i) -> TB { return load_b_storage(next_k_base, i); }, next_b);
            }

            #pragma unroll
            for (uint32_t k = 0; k < BK; k++) {
                #pragma unroll
                for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                    const float a = ElemLoad(sA, k * ROW_DIM_PER_BLOCK + t.y * ROW_DIM_PER_THREAD + r);
                    #pragma unroll
                    for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                        acc[r][c] += a * ElemLoad(sB, k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c);
                    }
                }
            }

            __syncthreads();
            if (has_next) {
                CommitPrefetchedTileStorage<TA>(ROW_DIM_PER_BLOCK * BK, t, next_a,
                    [&](uint32_t i, TA v) { sA[(i % BK) * ROW_DIM_PER_BLOCK + i / BK] = v; });
                CommitPrefetchedTileStorage<TB>(BK * COL_DIM_PER_BLOCK, t, next_b,
                    [&](uint32_t i, TB v) { sB[i] = v; });
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + t.y * ROW_DIM_PER_THREAD + r;
        if (global_row >= row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + t.x * COL_DIM_PER_THREAD + c;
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
