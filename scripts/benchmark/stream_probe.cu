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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("cuda %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr int kThreads = 256;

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
    printf("K=%d N=%d ctas=%d\n%-14s %5s %5s %10s %12s %12s\n", K, N, ctas, "mode", "C", "kb",
           "us", "GB/s/CTA", "GB/s total");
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
