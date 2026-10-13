// stream_probe -- per-CTA weight-streaming rate of thin-GEMM loading schemes (small-batch H2).
//
// Each CTA (256 threads) streams its own [K x C] BF16 column slab of a [K x N] weight
// (row stride N) and computes one k-ordered dot product per column against x[K] (rows=1),
// the Qwen thin-GEMM access pattern. Modes:
//   thin      : production thin body -- one thread per column, U=64 register loads in flight
//   ring<S>   : cp.async 16-B ring of S slots, kb k-rows per slot, consumer walks smem
//   ringnc<S> : same ring, consumer skipped (pure copy rate)
// Reports us per CTA and GB/s per CTA; sweep --ctas to see device-level contention.
//
// Build: nvcc -O2 -arch=sm_89 -std=c++17 scripts/benchmark/stream_probe.cu -o build/stream_probe
#include <cuda_bf16.h>
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("cuda %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr int kThreads = 256;
#ifndef TMA_BUILT
#define TMA_BUILT 0   // pass -DTMA_BUILT=1 with -arch=sm_90
#endif
constexpr bool tma_built = TMA_BUILT;

__global__ void ThinKernel(const float* x, const __nv_bfloat16* W, float* y,
                           int K, int N, int C)
{
    const int col = blockIdx.x * C + threadIdx.x;
    if (threadIdx.x >= C) return;
    constexpr int U = 64;
    float acc = 0.f;
    int k = 0;
    for (; k + U <= K; k += U) {
        #pragma unroll
        for (int d = 0; d < U; d++) {
            const float w = __bfloat162float(W[(size_t)(k + d) * N + col]);
            acc += x[k + d] * w;
        }
    }
    y[col] = acc;
}

__device__ __forceinline__ void Cp16(void* s, const void* g)
{
    const unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(g));
}

template <int S, bool CONSUME>
__global__ void RingKernel(const float* x, const __nv_bfloat16* W, float* y,
                           int K, int N, int C, int kb)
{
    extern __shared__ __align__(16) unsigned char smem[];
    const int col0 = blockIdx.x * C;
    const int cpr = C / 8;                   // 16-B chunks per k-row
    const int wch = kb * cpr;
    const int xch = kb / 4;
    const int slot = kb * C * 2 + kb * 4;
    const int nb = K / kb;
    const int t = threadIdx.x;
    auto issue = [&](int b) {
        unsigned char* base = smem + (size_t)(b % S) * slot;
        const size_t k0 = (size_t)b * kb;
        for (int i = t; i < wch + xch; i += kThreads) {
            if (i < wch) {
                const int k = i / cpr, c8 = (i % cpr) * 8;
                Cp16(base + ((size_t)k * C + c8) * 2, W + (k0 + k) * N + col0 + c8);
            } else {
                const int k4 = (i - wch) * 4;
                Cp16(base + (size_t)kb * C * 2 + k4 * 4, x + k0 + k4);
            }
        }
    };
    float acc = 0.f;
    #pragma unroll
    for (int s = 0; s < S - 1; s++) { if (s < nb) issue(s); asm volatile("cp.async.commit_group;\n"); }
    for (int b = 0; b < nb; b++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(S - 2));
        __syncthreads();
        if (b + S - 1 < nb) issue(b + S - 1);
        asm volatile("cp.async.commit_group;\n");
        if (CONSUME && t < C) {
            const unsigned char* base = smem + (size_t)(b % S) * slot;
            const __nv_bfloat16* sW = (const __nv_bfloat16*)base;
            const float* sX = (const float*)(base + (size_t)kb * C * 2);
            for (int k0 = 0; k0 < kb; k0 += 8) {
                #pragma unroll
                for (int d = 0; d < 8; d++)
                    acc += sX[k0 + d] * __bfloat162float(sW[(k0 + d) * C + t]);
            }
        }
    }
    asm volatile("cp.async.wait_all;\n");
    if (t < C) y[col0 + t] = acc;
}


// ---- warp-specialised producer/consumer ring (H2 v3) ----
__device__ __forceinline__ unsigned SmemAddr(const void* p)
{
    return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void MbarInit(unsigned long long* b, unsigned count)
{
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(SmemAddr(b)), "r"(count));
}
__device__ __forceinline__ void MbarArrive(unsigned long long* b)
{
    asm volatile("{ .reg .b64 st; mbarrier.arrive.shared.b64 st, [%0]; }\n" :: "r"(SmemAddr(b)) : "memory");
}
__device__ __forceinline__ void MbarCpAsyncArrive(unsigned long long* b)
{
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(SmemAddr(b)) : "memory");
}
__device__ __forceinline__ void MbarWait(unsigned long long* b, unsigned parity)
{
    unsigned done = 0;
    while (!done) {
        asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
                     : "=r"(done) : "r"(SmemAddr(b)), "r"(parity) : "memory");
    }
}
template <int NS>
__device__ __forceinline__ void MbarWaitSleep(unsigned long long* b, unsigned parity)
{
    unsigned done = 0;
    while (true) {
        asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
                     : "=r"(done) : "r"(SmemAddr(b)), "r"(parity) : "memory");
        if (done) break;
        __nanosleep(NS);
    }
}
__device__ __forceinline__ void MbarInval(unsigned long long* b)
{
    asm volatile("mbarrier.inval.shared.b64 [%0];\n" :: "r"(SmemAddr(b)));
}

template <int S>
__global__ void WsKernel(const float* x, const __nv_bfloat16* W, float* y,
                         int K, int N, int C, int kb, int cons_warps)
{
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned long long* full = (unsigned long long*)smem;
    unsigned long long* empty = full + S;
    unsigned char* ring = smem + 256;
    const int col0 = blockIdx.x * C;
    const int cpr = C / 8, wch = kb * cpr, xch = kb / 4;
    const int slot = kb * C * 2 + kb * 4;
    const int nb = K / kb;
    const int t = threadIdx.x;
    const int n_cons = cons_warps * 32;
    const int n_prod = kThreads - n_cons;
    if (t == 0) {
        for (int s = 0; s < S; s++) { MbarInit(&full[s], n_prod); MbarInit(&empty[s], n_cons); }
    }
    __syncthreads();
    float acc = 0.f;
    if (t >= n_cons) {                                   // producer
        const int p = t - n_cons;
        for (int b = 0; b < nb; b++) {
            const int s = b % S;
            if (b >= S) MbarWait(&empty[s], ((b / S) - 1) & 1);
            unsigned char* base = ring + (size_t)s * slot;
            const size_t k0 = (size_t)b * kb;
            for (int i = p; i < wch + xch; i += n_prod) {
                if (i < wch) {
                    const int k = i / cpr, c8 = (i % cpr) * 8;
                    Cp16(base + ((size_t)k * C + c8) * 2, W + (k0 + k) * N + col0 + c8);
                } else {
                    const int k4 = (i - wch) * 4;
                    Cp16(base + (size_t)kb * C * 2 + k4 * 4, x + k0 + k4);
                }
            }
            MbarCpAsyncArrive(&full[s]);
        }
        asm volatile("cp.async.wait_all;\n");
    } else {                                             // consumer
        for (int b = 0; b < nb; b++) {
            const int s = b % S;
            MbarWait(&full[s], (b / S) & 1);
            if (t < C) {
                const unsigned char* base = ring + (size_t)s * slot;
                const __nv_bfloat16* sW = (const __nv_bfloat16*)base;
                const float* sX = (const float*)(base + (size_t)kb * C * 2);
                for (int k0 = 0; k0 < kb; k0 += 8) {
                    #pragma unroll
                    for (int d = 0; d < 8; d++)
                        acc += sX[k0 + d] * __bfloat162float(sW[(k0 + d) * C + t]);
                }
            }
            MbarArrive(&empty[s]);
        }
    }
    __syncthreads();
    if (t == 0) for (int s = 0; s < S; s++) { MbarInval(&full[s]); MbarInval(&empty[s]); }
    if (t < C) y[col0 + t] = acc;
}

// ---- v4: tight consumer (compile-time KB, float4 X, pointer-stepped W) ----
template <int KB>
__device__ __forceinline__ float ConsumeBlock(const unsigned char* base, int C, int t, float acc)
{
    const __nv_bfloat16* wp = (const __nv_bfloat16*)base + t;
    const float4* xp = (const float4*)(base + (size_t)KB * C * 2);
    #pragma unroll
    for (int k4 = 0; k4 < KB / 4; k4++) {
        const float4 xv = xp[k4];
        acc += xv.x * __bfloat162float(wp[0]);
        acc += xv.y * __bfloat162float(wp[C]);
        acc += xv.z * __bfloat162float(wp[2 * C]);
        acc += xv.w * __bfloat162float(wp[3 * C]);
        wp += 4 * C;
    }
    return acc;
}

template <int S, int KB>
__global__ void Ws2Kernel(const float* x, const __nv_bfloat16* W, float* y,
                          int K, int N, int C, int cons_warps)
{
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned long long* full = (unsigned long long*)smem;
    unsigned long long* empty = full + S;
    unsigned char* ring = smem + 256;
    const int col0 = blockIdx.x * C;
    const int cpr = C / 8, wch = KB * cpr, xch = KB / 4;
    const int slot = KB * C * 2 + KB * 4;
    const int nb = K / KB;
    const int t = threadIdx.x;
    const int n_cons = cons_warps * 32;
    const int n_prod = kThreads - n_cons;
    if (t == 0) {
        for (int s = 0; s < S; s++) { MbarInit(&full[s], n_prod); MbarInit(&empty[s], n_cons); }
    }
    __syncthreads();
    float acc = 0.f;
    if (t >= n_cons) {
        const int p = t - n_cons;
        for (int b = 0; b < nb; b++) {
            const int s = b % S;
            if (b >= S) MbarWait(&empty[s], ((b / S) - 1) & 1);
            unsigned char* base = ring + (size_t)s * slot;
            const size_t k0 = (size_t)b * KB;
            for (int i = p; i < wch + xch; i += n_prod) {
                if (i < wch) {
                    const int k = i / cpr, c8 = (i % cpr) * 8;
                    Cp16(base + ((size_t)k * C + c8) * 2, W + (k0 + k) * N + col0 + c8);
                } else {
                    const int k4 = (i - wch) * 4;
                    Cp16(base + (size_t)KB * C * 2 + k4 * 4, x + k0 + k4);
                }
            }
            MbarCpAsyncArrive(&full[s]);
        }
        asm volatile("cp.async.wait_all;\n");
    } else {
        for (int b = 0; b < nb; b++) {
            const int s = b % S;
            MbarWait(&full[s], (b / S) & 1);
            if (t < C) acc = ConsumeBlock<KB>(ring + (size_t)s * slot, C, t, acc);
            MbarArrive(&empty[s]);
        }
    }
    __syncthreads();
    if (t == 0) for (int s = 0; s < S; s++) { MbarInval(&full[s]); MbarInval(&empty[s]); }
    if (t < C) y[col0 + t] = acc;
}

template <int S, int KB, int NS>
__global__ void Ws3Kernel(const float* x, const __nv_bfloat16* W, float* y,
                          int K, int N, int C, int cons_warps)
{
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned long long* full = (unsigned long long*)smem;
    unsigned long long* empty = full + S;
    unsigned char* ring = smem + 256;
    const int col0 = blockIdx.x * C;
    const int cpr = C / 8, wch = KB * cpr, xch = KB / 4;
    const int slot = KB * C * 2 + KB * 4;
    const int nb = K / KB;
    const int t = threadIdx.x;
    const int n_cons = cons_warps * 32;
    const int n_prod = kThreads - n_cons;
    if (t == 0) {
        for (int s = 0; s < S; s++) { MbarInit(&full[s], n_prod); MbarInit(&empty[s], n_cons); }
    }
    __syncthreads();
    float acc = 0.f;
    if (t >= n_cons) {
        const int p = t - n_cons;
        for (int b = 0; b < nb; b++) {
            const int s = b % S;
            if (b >= S) MbarWaitSleep<NS>(&empty[s], ((b / S) - 1) & 1);
            unsigned char* base = ring + (size_t)s * slot;
            const size_t k0 = (size_t)b * KB;
            for (int i = p; i < wch + xch; i += n_prod) {
                if (i < wch) {
                    const int k = i / cpr, c8 = (i % cpr) * 8;
                    Cp16(base + ((size_t)k * C + c8) * 2, W + (k0 + k) * N + col0 + c8);
                } else {
                    const int k4 = (i - wch) * 4;
                    Cp16(base + (size_t)KB * C * 2 + k4 * 4, x + k0 + k4);
                }
            }
            MbarCpAsyncArrive(&full[s]);
        }
        asm volatile("cp.async.wait_all;\n");
    } else {
        for (int b = 0; b < nb; b++) {
            const int s = b % S;
            MbarWaitSleep<NS>(&full[s], (b / S) & 1);
            if (t < C) acc = ConsumeBlock<KB>(ring + (size_t)s * slot, C, t, acc);
            MbarArrive(&empty[s]);
        }
    }
    __syncthreads();
    if (t == 0) for (int s = 0; s < S; s++) { MbarInval(&full[s]); MbarInval(&empty[s]); }
    if (t < C) y[col0 + t] = acc;
}

// Consumer alone: walk the same smem block nb times (no copies, no barriers) -> cycles/k floor.
template <int KB>
__global__ void ConsumeOnlyKernel(float* y, int K, int C)
{
    extern __shared__ __align__(16) unsigned char smem[];
    const int t = threadIdx.x;
    for (int i = t; i < (KB * C * 2 + KB * 4) / 4; i += kThreads) ((float*)smem)[i] = 1e-3f * (i & 7);
    __syncthreads();
    float acc = 0.f;
    if (t < C) for (int b = 0; b < K / KB; b++) acc = ConsumeBlock<KB>(smem, C, t, acc);
    if (t < C) y[blockIdx.x * C + t] = acc;
}

// ---- v5: TMA bulk copies (sm_90): one producer warp, per-row cp.async.bulk + complete_tx ----
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define HAS_TMA 1
#endif
__device__ __forceinline__ void MbarExpectTx(unsigned long long* b, unsigned bytes)
{
#ifdef HAS_TMA
    asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }\n"
                 :: "r"(SmemAddr(b)), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void BulkG2S(void* dst, const void* src, unsigned bytes, unsigned long long* b)
{
#ifdef HAS_TMA
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(SmemAddr(dst)), "l"(src), "r"(bytes), "r"(SmemAddr(b)) : "memory");
#endif
}

template <int S, int KB>
__global__ void TmaKernel(const float* x, const __nv_bfloat16* W, float* y,
                          int K, int N, int C, int cons_warps)
{
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned long long* full = (unsigned long long*)smem;
    unsigned long long* empty = full + S;
    unsigned char* ring = smem + 256;
    const int col0 = blockIdx.x * C;
    const int slot = KB * C * 2 + KB * 4;
    const int nb = K / KB;
    const int t = threadIdx.x;
    const int n_cons = cons_warps * 32;
    const int prod_warp = kThreads / 32 - 1;
    if (t == 0) {
        for (int s = 0; s < S; s++) { MbarInit(&full[s], 1); MbarInit(&empty[s], n_cons); }
#ifdef HAS_TMA
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
    }
    __syncthreads();
    float acc = 0.f;
    if (t / 32 == prod_warp) {
        const int lane = t & 31;
        for (int b = 0; b < nb; b++) {
            const int s = b % S;
            if (b >= S) MbarWait(&empty[s], ((b / S) - 1) & 1);
            unsigned char* base = ring + (size_t)s * slot;
            const size_t k0 = (size_t)b * KB;
            if (lane == 0) MbarExpectTx(&full[s], (unsigned)slot);
            __syncwarp();
            for (int k = lane; k < KB; k += 32)
                BulkG2S(base + (size_t)k * C * 2, W + (k0 + k) * N + col0, C * 2, &full[s]);
            if (lane == 0) BulkG2S(base + (size_t)KB * C * 2, x + k0, KB * 4, &full[s]);
        }
    } else if (t < n_cons) {
        for (int b = 0; b < nb; b++) {
            const int s = b % S;
            MbarWait(&full[s], (b / S) & 1);
            if (t < C) acc = ConsumeBlock<KB>(ring + (size_t)s * slot, C, t, acc);
            MbarArrive(&empty[s]);
        }
    }
    __syncthreads();
    if (t == 0) for (int s = 0; s < S; s++) { MbarInval(&full[s]); MbarInval(&empty[s]); }
    if (t < C) y[col0 + t] = acc;
}

// ---- v6: 2D TMA tiles (sm_90): one cp.async.bulk.tensor per [KB x C] box ----
template <int S, int KB>
__global__ void Tma2dKernel(const __grid_constant__ CUtensorMap tmap, const float* x, float* y,
                            int K, int C, int cons_warps)
{
    extern __shared__ __align__(128) unsigned char smem_raw[];
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 127) & ~(uintptr_t)127);
    unsigned long long* full = (unsigned long long*)smem;
    unsigned long long* empty = full + S;
    const int wbytes = ((KB * C * 2) + 127) & ~127;
    const int slot = wbytes + ((KB * 4 + 127) & ~127);
    unsigned char* ring = smem + 256;
    const int col0 = blockIdx.x * C;
    const int nb = K / KB;
    const int t = threadIdx.x;
    const int n_cons = cons_warps * 32;
    if (t == 0) {
        for (int s = 0; s < S; s++) { MbarInit(&full[s], 1); MbarInit(&empty[s], n_cons); }
#ifdef HAS_TMA
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
    }
    __syncthreads();
    float acc = 0.f;
    if (t == kThreads - 32) {
        for (int b = 0; b < nb; b++) {
            const int s = b % S;
            if (b >= S) MbarWait(&empty[s], ((b / S) - 1) & 1);
            unsigned char* base = ring + (size_t)s * slot;
            MbarExpectTx(&full[s], (unsigned)(KB * C * 2 + KB * 4));
#ifdef HAS_TMA
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                         " [%0], [%1, {%2, %3}], [%4];\n"
                         :: "r"(SmemAddr(base)), "l"(&tmap), "r"(col0), "r"(b * KB),
                            "r"(SmemAddr(&full[s])) : "memory");
#endif
            BulkG2S(base + wbytes, x + (size_t)b * KB, KB * 4, &full[s]);
        }
    } else if (t < n_cons) {
        for (int b = 0; b < nb; b++) {
            const int s = b % S;
            MbarWait(&full[s], (b / S) & 1);
            if (t < C) {
                // ConsumeBlock expects X right after the W box; point it via a shifted base.
                const unsigned char* base = ring + (size_t)s * slot;
                const __nv_bfloat16* wp = (const __nv_bfloat16*)base + t;
                const float4* xp = (const float4*)(base + wbytes);
                #pragma unroll
                for (int k4 = 0; k4 < KB / 4; k4++) {
                    const float4 xv = xp[k4];
                    acc += xv.x * __bfloat162float(wp[0]);
                    acc += xv.y * __bfloat162float(wp[C]);
                    acc += xv.z * __bfloat162float(wp[2 * C]);
                    acc += xv.w * __bfloat162float(wp[3 * C]);
                    wp += 4 * C;
                }
            }
            MbarArrive(&empty[s]);
        }
    }
    __syncthreads();
    if (t == 0) for (int s = 0; s < S; s++) { MbarInval(&full[s]); MbarInval(&empty[s]); }
    if (t < C) y[col0 + t] = acc;
}

// ---- v8: copy-only ring / plain LDG.128 stream with a runtime CTA size (per-SM ceiling vs warps) ----
template <int S>
__global__ void RingNcNt(const float* x, const __nv_bfloat16* W, float* y, int K, int N, int C, int kb)
{
    extern __shared__ __align__(16) unsigned char smem[];
    const int nt = blockDim.x, t = threadIdx.x;
    const int col0 = blockIdx.x * C;
    const int cpr = C / 8, wch = kb * cpr;
    const int slot = kb * C * 2;
    const int nb = K / kb;
    for (int s = 0; s < S - 1; s++) {
        if (s < nb) for (int i = t; i < wch; i += nt) {
            const int k = i / cpr, c8 = (i % cpr) * 8;
            Cp16(smem + (size_t)(s % S) * slot + ((size_t)k * C + c8) * 2, W + ((size_t)s * kb + k) * N + col0 + c8);
        }
        asm volatile("cp.async.commit_group;\n");
    }
    for (int b = 0; b < nb; b++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(S - 2));
        __syncthreads();
        const int bb = b + S - 1;
        if (bb < nb) for (int i = t; i < wch; i += nt) {
            const int k = i / cpr, c8 = (i % cpr) * 8;
            Cp16(smem + (size_t)(bb % S) * slot + ((size_t)k * C + c8) * 2, W + ((size_t)bb * kb + k) * N + col0 + c8);
        }
        asm volatile("cp.async.commit_group;\n");
    }
    asm volatile("cp.async.wait_all;\n");
    if (t == 0) y[blockIdx.x] = (float)smem[0];
}

__global__ void Ldg128Nt(const __nv_bfloat16* W, float* y, int K, int N, int C, int unroll_rows)
{
    // Each thread loads 16-B chunks of the [K x C] slab, 4 independent loads in flight per iteration.
    const int nt = blockDim.x, t = threadIdx.x;
    const int col0 = blockIdx.x * C;
    const int cpr = C / 8;
    const long total = (long)K * cpr;
    float acc = 0.f;
    for (long i = t; i < total; i += 4L * nt) {
        uint4 v[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const long j = i + (long)u * nt;
            if (j < total) {
                const long k = j / cpr; const int c8 = (int)(j % cpr) * 8;
                v[u] = *reinterpret_cast<const uint4*>(W + k * N + col0 + c8);
            } else v[u] = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = 0; u < 4; u++) acc += __uint_as_float(v[u].x ^ v[u].y ^ v[u].z ^ v[u].w);
    }
    if (acc == 12345.f) y[blockIdx.x] = acc;
}

template <int U>
__global__ void Ldg128U(const __nv_bfloat16* W, float* y, int K, int N, int C, int nthr)
{
    // Only the first nthr threads load (models "producer warps"); U independent 16-B loads in flight each.
    const int t = threadIdx.x;
    if (t >= nthr) return;
    const int col0 = blockIdx.x * C;
    const int cpr = C / 8;
    const long total = (long)K * cpr;
    float acc = 0.f;
    for (long i = t; i < total; i += (long)U * nthr) {
        uint4 v[U];
        #pragma unroll
        for (int u = 0; u < U; u++) {
            const long j = i + (long)u * nthr;
            if (j < total) {
                const long k = j / cpr; const int c8 = (int)(j % cpr) * 8;
                v[u] = __ldcs(reinterpret_cast<const uint4*>(W + k * N + col0 + c8));
            } else v[u] = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = 0; u < U; u++) acc += __uint_as_float(v[u].x ^ v[u].y ^ v[u].z ^ v[u].w);
    }
    if (acc == 12345.f) y[blockIdx.x] = acc;
}

int main(int argc, char** argv)
{
    int K = 17408, N = 5120, ctas = 1, reps = 20;
    std::vector<int> Cs = {48, 96, 128, 256};
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "--K")) K = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--N")) N = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--ctas")) ctas = atoi(argv[++a]);
    }
    __nv_bfloat16* W; float* x; float* y;
    CK(cudaMalloc(&W, (size_t)K * N * 2));
    CK(cudaMalloc(&x, (size_t)K * 4));
    CK(cudaMalloc(&y, (size_t)N * 4));
    CK(cudaMemset(W, 0x11, (size_t)K * N * 2));
    CK(cudaMemset(x, 0, (size_t)K * 4));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timeit = [&](auto launch) {
        launch(); CK(cudaDeviceSynchronize());
        std::vector<float> v;
        for (int r = 0; r < reps; r++) {
            CK(cudaEventRecord(e0)); launch(); CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            v.push_back(ms * 1000.f);
        }
        std::sort(v.begin(), v.end()); return v[v.size() / 2];
    };
    int dev; CK(cudaGetDevice(&dev)); cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    const bool tma = prop.major >= 9 && tma_built;
    printf("K=%d N=%d ctas=%d\n%-14s %5s %5s %10s %12s %12s\n", K, N, ctas, "mode", "C", "kb",
           "us", "GB/s/CTA", "GB/s total");
    if (getenv("PROBE_UNROLL")) {
        for (int C : {48, 64, 128}) {
            const int grid = std::min(ctas, N / C);
            const double bytes = (double)K * C * 2;
            for (int nthr : {192, 256}) {
#define LU(U) { float us = timeit([&] { Ldg128U<U><<<grid, 256>>>(W, y, K, N, C, nthr); }); \
                printf("ldg128_n%d_u%-3d %5d %5d %10.1f %12.2f %12.1f\n", nthr, U, C, 0, us, bytes / us / 1e3, bytes * grid / us / 1e3); }
                LU(4); LU(8); LU(16); LU(32);
            }
        }
        return 0;
    }
    if (getenv("PROBE_THREADS")) {
        for (int C : {48, 128, 256}) {
            const int grid = std::min(ctas, N / C);
            const double bytes = (double)K * C * 2;
            for (int nt : {256, 512, 1024}) {
                auto kern = RingNcNt<8>;
                const int kb = 32, sm = kb * C * 2 * 8;
                CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
                float us = timeit([&] { kern<<<grid, nt, sm>>>(x, W, y, K, N, C, kb); });
                printf("ringnc_t%-5d  %5d %5d %10.1f %12.2f %12.1f\n", nt, C, kb, us, bytes / us / 1e3, bytes * grid / us / 1e3);
                us = timeit([&] { Ldg128Nt<<<grid, nt>>>(W, y, K, N, C, 4); });
                printf("ldg128_t%-5d  %5d %5d %10.1f %12.2f %12.1f\n", nt, C, 0, us, bytes / us / 1e3, bytes * grid / us / 1e3);
            }
        }
        return 0;
    }
    for (int C : Cs) {
        const int grid = std::min(ctas, N / C);
        const double bytes = (double)K * C * 2;
        auto report = [&](const char* m, int kb, float us) {
            printf("%-14s %5d %5d %10.1f %12.2f %12.1f\n", m, C, kb, us, bytes / us / 1e3,
                   bytes * grid / us / 1e3);
        };
        report("thin", 0, timeit([&] { ThinKernel<<<grid, kThreads>>>(x, W, y, K, N, C); }));
#define RING(S, CONS, name)                                                              \
        for (int kb : {8, 16, 32, 64}) {                                                 \
            const int slot = kb * C * 2 + kb * 4;                                        \
            if ((size_t)slot * S > 200 * 1024 || K % kb) continue;                       \
            auto kern = RingKernel<S, CONS>;                                             \
            CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,   \
                                    slot * S));                                          \
            report(name, kb, timeit([&] { kern<<<grid, kThreads, slot * S>>>(            \
                x, W, y, K, N, C, kb); }));                                              \
        }
#define WS(S, CW, name)                                                                  \
        for (int kb : {8, 16, 32, 64, 128}) {                                            \
            const int slot = kb * C * 2 + kb * 4;                                        \
            if ((size_t)slot * S + 256 > 48 * 1024 || K % kb || C > CW * 32) continue;   \
            auto kern = WsKernel<S>;                                                     \
            CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,   \
                                    slot * S + 256));                                    \
            report(name, kb, timeit([&] { kern<<<grid, kThreads, slot * S + 256>>>(      \
                x, W, y, K, N, C, kb, CW); }));                                          \
        }
#define WS2(S, KB, CW, name)                                                             \
        {                                                                                \
            const int slot = KB * C * 2 + KB * 4;                                        \
            if ((size_t)slot * S + 256 <= 100 * 1024 && K % KB == 0 && C <= CW * 32) {  \
                auto kern = Ws2Kernel<S, KB>;                                            \
                CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,\
                                        slot * S + 256));                                \
                report(name, KB, timeit([&] { kern<<<grid, kThreads, slot * S + 256>>>(  \
                    x, W, y, K, N, C, CW); }));                                          \
            }                                                                            \
        }
#define CONLY(KB)                                                                        \
        {                                                                                \
            const int slot = KB * C * 2 + KB * 4;                                        \
            auto kern = ConsumeOnlyKernel<KB>;                                           \
            CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, slot));\
            report("consume_only", KB, timeit([&] { kern<<<grid, kThreads, slot>>>(y, K, C); }));\
        }
#define TMA(S, KB, CW, name)                                                             \
        {                                                                                \
            const int slot = KB * C * 2 + KB * 4;                                        \
            if (tma && (size_t)slot * S + 256 <= 100 * 1024 && K % KB == 0 && C <= CW * 32) {\
                auto kern = TmaKernel<S, KB>;                                            \
                CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,\
                                        slot * S + 256));                                \
                report(name, KB, timeit([&] { kern<<<grid, kThreads, slot * S + 256>>>(  \
                    x, W, y, K, N, C, CW); }));                                          \
            }                                                                            \
        }
#define TMA2D(S, KB, name)                                                               \
        if (tma && C <= 128) {                                                           \
            CUtensorMap tm;                                                              \
            cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)K};                         \
            cuuint64_t strides[1] = {(cuuint64_t)N * 2};                                 \
            cuuint32_t box[2] = {(cuuint32_t)C, (cuuint32_t)KB};                         \
            cuuint32_t es[2] = {1, 1};                                                   \
            CUresult r = cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, W, \
                dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,                   \
                CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,          \
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);                                      \
            const int wb = ((KB * C * 2) + 127) & ~127;                                  \
            const int sl = wb + ((KB * 4 + 127) & ~127);                                 \
            const int smb = sl * S + 256 + 128;                                          \
            if (r == CUDA_SUCCESS && smb <= 200 * 1024 && K % KB == 0 && KB <= 256) {    \
                auto kern = Tma2dKernel<S, KB>;                                          \
                CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smb));\
                report(name, KB, timeit([&] { kern<<<grid, kThreads, smb>>>(tm, x, y, K, C, 4); }));\
            } else if (r != CUDA_SUCCESS) printf("tensormap encode failed %d\n", (int)r);  \
        }
        TMA2D(4, 64, "tma2d_s4"); TMA2D(8, 64, "tma2d_s8"); TMA2D(4, 128, "tma2d_s4");
        TMA2D(8, 32, "tma2d_s8"); TMA2D(16, 32, "tma2d_s16"); TMA2D(3, 256, "tma2d_s3");
        TMA2D(6, 128, "tma2d_s6");
        if (C <= 128) {
            TMA(4, 32, 4, "tma_s4"); TMA(8, 32, 4, "tma_s8"); TMA(4, 64, 4, "tma_s4");
            TMA(8, 64, 4, "tma_s8"); TMA(3, 128, 4, "tma_s3"); TMA(16, 32, 4, "tma_s16");
            TMA(6, 64, 4, "tma_s6");
        }
#define WS3(S, KB, CW, NS, name)                                                         \
        {                                                                                \
            const int slot = KB * C * 2 + KB * 4;                                        \
            if ((size_t)slot * S + 256 <= 48 * 1024 && K % KB == 0 && C <= CW * 32) {   \
                auto kern = Ws3Kernel<S, KB, NS>;                                        \
                CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,\
                                        slot * S + 256));                                \
                report(name, KB, timeit([&] { kern<<<grid, kThreads, slot * S + 256>>>(  \
                    x, W, y, K, N, C, CW); }));                                          \
            }                                                                            \
        }
        if (C <= 128) {
            WS3(3, 128, 4, 32, "ws3_n32"); WS3(3, 128, 4, 128, "ws3_n128"); WS3(3, 128, 4, 512, "ws3_n512");
            WS3(6, 64, 4, 32, "ws3_n32"); WS3(6, 64, 4, 128, "ws3_n128"); WS3(6, 64, 4, 512, "ws3_n512");
            WS3(12, 32, 4, 128, "ws3_n128"); WS3(6, 64, 2, 128, "ws3c2_n128"); WS3(6, 64, 1, 128, "ws3c1_n128");
            WS3(3, 128, 2, 128, "ws3c2_n128");
        }
        if (C <= 128) {
            CONLY(32); CONLY(64); CONLY(128);
            WS2(4, 32, 4, "ws2s4"); WS2(4, 64, 4, "ws2s4"); WS2(3, 128, 4, "ws2s3");
            WS2(8, 32, 4, "ws2s8"); WS2(6, 64, 4, "ws2s6"); WS2(4, 128, 4, "ws2s4");
            WS2(8, 64, 4, "ws2s8");
        }
        WS(4, 2, "ws4c2"); WS(8, 2, "ws8c2"); WS(4, 4, "ws4c4"); WS(8, 4, "ws8c4");
        WS(8, 7, "ws8c7"); WS(16, 2, "ws16c2"); WS(16, 4, "ws16c4");
        RING(4, true, "ring4");
        RING(8, true, "ring8");
        RING(8, false, "ring8nc");
        RING(16, true, "ring16");
        RING(16, false, "ring16nc");
        RING(32, false, "ring32nc");
    }
    return 0;
}
