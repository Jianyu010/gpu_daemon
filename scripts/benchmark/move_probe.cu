// move_probe -- standalone data-movement microbenchmarks (job ws-move).
//
// Why don't more threads give near-linear faster data movement? This file probes the
// three movement directions in isolation, one variable per step:
//
//   M1  HBM->registers : LdgStream<U>  -- threads x {1,2,4,8,16} 16-B loads in flight,
//       one CTA/SM and 132 CTAs. Reports per-SM GB/s and bytes in flight.
//   M2  latency        : ChaseBase (1-thread pointer chase) and ChaseLoad (dependent-load
//       latency vs concurrent threads). Little's-law check against M1.
//   M3  E4 co-residency: same threads/SM as 1 CTA vs 2/4 CTAs, %smid proves co-residency.
//   M4  register cap   : deep register loads (U up to 64). Build with --maxrregcount to
//       force spills (255/128/64). Same kernel, three binaries.
//   M5  HBM->SMEM      : CpAsyncRing issued by W warps; TMA bulk 1-D (sm_90 only).
//   M6  SMEM->registers: LDS.128 vs warps; staged-consumer pattern vs warps.
//
// Every kernel records %smid per CTA so co-residency is proven, not assumed.
//
// Build (no GPU needed):
//   nvcc -O3 -arch=sm_89 -std=c++17 scripts/benchmark/move_probe.cu -o build/move_probe
//   register-cap arms: add -Xptxas -v and --maxrregcount={128,64}.
//
// Run ONLY under `gpu run --gpus 1`.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>
#include <functional>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("cuda %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

__device__ __forceinline__ unsigned Smid()
{
    unsigned r;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
}
__device__ __forceinline__ unsigned long long Gtime()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// ---------------------------------------------------------------------------
// M1 / M3 / M4 : HBM -> registers. Each thread streams U independent 16-B loads
// (__ldcs, streaming hint) over its CTA's contiguous slice of a uint4 slab.
// ---------------------------------------------------------------------------
template <int U>
__global__ void LdgStream(const uint4* __restrict__ p, size_t nchunks_per_cta,
                          float* sink, unsigned* smid_out)
{
    const int t = threadIdx.x, nt = blockDim.x;
    const size_t base = (size_t)blockIdx.x * nchunks_per_cta;
    if (t == 0 && smid_out != nullptr) smid_out[blockIdx.x] = Smid();
    float acc = 0.f;
    uint4 v[U];
    for (size_t j = t; j < nchunks_per_cta; j += (size_t)nt * U) {
        #pragma unroll
        for (int u = 0; u < U; u++) {
            const size_t k = j + (size_t)u * nt;
            if (k < nchunks_per_cta) v[u] = __ldcs(&p[base + k]);
            else v[u] = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = 0; u < U; u++) acc += __uint_as_float(v[u].x ^ v[u].y ^ v[u].z ^ v[u].w);
    }
    if (acc == 12345.0f) sink[blockIdx.x] = acc;   // never true; defeats DCE
}



// ---------------------------------------------------------------------------
// M1 (strided): the real thin-GEMM weight stream. W is [K x N] BF16, row stride N;
// each CTA streams its C-column slab with 16-B loads strided by N (matches
// stream_probe Ldg128U / v8-v9). Contiguous vs strided is itself a measured variable.
// ---------------------------------------------------------------------------
template <int U>
__global__ void LdgStrided(const __nv_bfloat16* __restrict__ W, int K, int N, int C,
                           float* sink, unsigned* smid_out)
{
    const int t = threadIdx.x, nt = blockDim.x;
    const int col0 = blockIdx.x * C;
    const int cpr = C / 8;
    const size_t total = (size_t)K * cpr;
    if (t == 0 && smid_out != nullptr) smid_out[blockIdx.x] = Smid();
    float acc = 0.f;
    uint4 v[U];
    for (size_t i = t; i < total; i += (size_t)nt * U) {
        #pragma unroll
        for (int u = 0; u < U; u++) {
            const size_t j = i + (size_t)u * nt;
            if (j < total) {
                const size_t k = j / cpr; const int c8 = (int)(j % cpr) * 8;
                v[u] = __ldcs(reinterpret_cast<const uint4*>(W + k * N + col0 + c8));
            } else v[u] = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = 0; u < U; u++) acc += __uint_as_float(v[u].x ^ v[u].y ^ v[u].z ^ v[u].w);
    }
    if (acc == 12345.0f) sink[blockIdx.x] = acc;
}

// ---------------------------------------------------------------------------
// M4 : the thin gate_up Column2 body, standalone. Two BF16 weight streams, one
// column per thread, U k-steps unrolled -> 2U weight registers in flight. U=64
// needs ~254 registers (like the megakernel body), so --maxrregcount 128/64
// forces the same spills the thin body shows.
// ---------------------------------------------------------------------------
template <int U>
__global__ void ThinCol2(const __nv_bfloat16* __restrict__ W0,
                         const __nv_bfloat16* __restrict__ W1,
                         const float* __restrict__ x, int K, int N, int C,
                         float* sink, unsigned* smid_out)
{
    const int t = threadIdx.x;
    const int col0 = blockIdx.x * C;
    const int c = col0 + t;
    if (t == 0 && smid_out != nullptr) smid_out[blockIdx.x] = Smid();
    if (t >= C) return;
    float acc0 = 0.f, acc1 = 0.f;
    for (int k = 0; k + U <= K; k += U) {
        #pragma unroll
        for (int d = 0; d < U; d++) {
            const float w0 = __bfloat162float(W0[(size_t)(k + d) * N + c]);
            const float w1 = __bfloat162float(W1[(size_t)(k + d) * N + c]);
            acc0 += x[k + d] * w0;
            acc1 += x[k + d] * w1;
        }
    }
    if (acc0 + acc1 == 12345.0f) sink[c] = acc0;
}

// ---------------------------------------------------------------------------
// M2 : pointer-chase latency. `next` is a random permutation over a pool >> L2
// so every dependent load misses to DRAM.
// ---------------------------------------------------------------------------
__global__ void ChaseBase(const unsigned long long* __restrict__ next, unsigned mask,
                          int steps, float* lat_ns)
{
    if (threadIdx.x != 0) return;
    unsigned long long idx = 0;
    idx = next[idx & mask];                              // warm
    const unsigned long long s = Gtime();
    for (int i = 0; i < steps; i++) idx = next[idx & mask];
    const unsigned long long e = Gtime();
    lat_ns[0] = (float)((double)(e - s) / steps);
    if (idx == 0xdeadbeefULL) lat_ns[1] = 1.f;
}

__global__ void ChaseLoad(const unsigned long long* __restrict__ next, unsigned mask,
                          int steps, float* lat_ns, int nthr, unsigned* smid_out)
{
    const int t = threadIdx.x;
    if (t == 0 && smid_out != nullptr) smid_out[blockIdx.x] = Smid();
    if (t >= nthr) return;
    unsigned long long idx = (unsigned long long)t;
    idx = next[idx & mask];
    const unsigned long long s = Gtime();
    for (int i = 0; i < steps; i++) idx = next[idx & mask];
    const unsigned long long e = Gtime();
    if (t == 0) lat_ns[blockIdx.x] = (float)((double)(e - s) / steps);
    if (idx == 0xdeadbeefULL) lat_ns[blockIdx.x + 1] = 1.f;
}

// ---------------------------------------------------------------------------
// M5 : HBM -> SMEM via cp.async 16-B. First `nthr` threads issue; ring of S slots.
// No consumer (pure copy rate).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void Cp16(void* s, const void* g)
{
    const unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(g));
}

template <int S>
__global__ void CpAsyncRing(const __nv_bfloat16* __restrict__ W, float* sink,
                            int K, int N, int C, int kb, int nthr, unsigned* smid_out)
{
    extern __shared__ __align__(16) unsigned char smem[];
    const int t = threadIdx.x;
    const int col0 = blockIdx.x * C;
    const int cpr = C / 8, wch = kb * cpr;
    const int slot = kb * C * 2;
    const int nb = K / kb;
    if (t == 0 && smid_out != nullptr) smid_out[blockIdx.x] = Smid();
    auto issue = [&](int b) {
        unsigned char* base = smem + (size_t)(b % S) * slot;
        const size_t k0 = (size_t)b * kb;
        for (int i = t; i < wch; i += nthr) {
            const int k = i / cpr, c8 = (i % cpr) * 8;
            Cp16(base + ((size_t)k * C + c8) * 2, W + (k0 + k) * N + col0 + c8);
        }
    };
    for (int s = 0; s < S - 1; s++) { if (s < nb) issue(s); asm volatile("cp.async.commit_group;\n"); }
    for (int b = 0; b < nb; b++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(S - 2));
        __syncthreads();
        const int bb = b + S - 1;
        if (bb < nb) issue(bb);
        asm volatile("cp.async.commit_group;\n");
    }
    asm volatile("cp.async.wait_all;\n");
    if (t == 0) sink[blockIdx.x] = (float)smem[0];
}

// ---------------------------------------------------------------------------
// M5 (TMA, sm_90 only): one elected thread issues cp.async.bulk into a ring.
// Build with -DMOVE_PROBE_TMA=1 -arch=sm_90a to instantiate it.
// ---------------------------------------------------------------------------
#ifndef MOVE_PROBE_TMA
#define MOVE_PROBE_TMA 0
#endif
#define HAS_TMA MOVE_PROBE_TMA
__device__ __forceinline__ unsigned SmemU(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void MbarInitT(unsigned long long* b, unsigned count)
{
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(SmemU(b)), "r"(count));
}
__device__ __forceinline__ void MbarExpectTxT(unsigned long long* b, unsigned bytes)
{
#ifdef HAS_TMA
    asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }\n"
                 :: "r"(SmemU(b)), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void BulkG2S(void* dst, const void* src, unsigned bytes, unsigned long long* b)
{
#ifdef HAS_TMA
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(SmemU(dst)), "l"(src), "r"(bytes), "r"(SmemU(b)) : "memory");
#endif
}
__device__ __forceinline__ void MbarWaitT(unsigned long long* b, unsigned parity)
{
    unsigned done = 0;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2;"
                     " selp.u32 %0, 1, 0, p; }\n"
                     : "=r"(done) : "r"(SmemU(b)), "r"(parity) : "memory");
    } while (done == 0);
}

template <int S>
__global__ void TmaBulk(const unsigned char* __restrict__ src, float* sink,
                        int chunk_kb, int nbulk_per_cta, unsigned* smid_out)
{
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned long long* full = (unsigned long long*)smem;
    unsigned char* ring = smem + 256;
    const int t = threadIdx.x;
    const int bytes = chunk_kb * 1024;
    const size_t base = (size_t)blockIdx.x * nbulk_per_cta * bytes;
    if (t == 0 && smid_out != nullptr) smid_out[blockIdx.x] = Smid();
    if (t == 0) {
        for (int s = 0; s < S; s++) MbarInitT(&full[s], 1);
#ifdef HAS_TMA
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
    }
    __syncthreads();
    if (t == 0) {
        for (int b = 0; b < nbulk_per_cta; b++) {
            const int s = b % S;
            if (b >= S) MbarWaitT(&full[s], ((b / S) - 1) & 1);
            MbarExpectTxT(&full[s], (unsigned)bytes);
            BulkG2S(ring + (size_t)s * bytes, src + base + (size_t)b * bytes, (unsigned)bytes, &full[s]);
        }
    }
    __syncthreads();
    if (t == 0) sink[blockIdx.x] = (float)ring[0];
}

// ---------------------------------------------------------------------------
// M6 : SMEM -> registers.
// ---------------------------------------------------------------------------
__global__ void Lds128(float* sink, int iters, int nthr, unsigned* smid_out)
{
    extern __shared__ __align__(16) float4 buf[];
    const int t = threadIdx.x;
    const int BS = 3072;                              // 48 KB of float4
    if (t == 0 && smid_out != nullptr) smid_out[blockIdx.x] = Smid();
    if (t < BS) buf[t] = make_float4(1e-3f * (t & 7), 1e-3f * ((t >> 3) & 7), 0.f, 0.f);
    __syncthreads();
    if (t >= nthr) return;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int i = 0; i < iters; i++) {
        const int idx = (t + i * nthr) & (BS - 1);
        float4 v = buf[idx];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (acc.x + acc.y + acc.z + acc.w == 12345.f) sink[t] = acc.x;
}

template <int RR, int NW>
__device__ __forceinline__ void StagedConsumeColumnS(
    const __nv_bfloat16* sW, const float* sX, int kb, int cols, int c,
    float (&acc)[RR][NW])
{
    const __nv_bfloat16* wp = sW + c;
    const int w_plane = kb * cols;
    for (int k4 = 0; k4 < kb; k4 += 4) {
        float4 xv[RR];
        #pragma unroll
        for (int r = 0; r < RR; r++) xv[r] = *reinterpret_cast<const float4*>(sX + r * kb + k4);
        #pragma unroll
        for (int d = 0; d < 4; d++) {
            float wv[NW];
            #pragma unroll
            for (int w = 0; w < NW; w++) wv[w] = __bfloat162float(wp[w * w_plane + d * cols]);
            #pragma unroll
            for (int r = 0; r < RR; r++) {
                const float a = d == 0 ? xv[r].x : d == 1 ? xv[r].y : d == 2 ? xv[r].z : xv[r].w;
                #pragma unroll
                for (int w = 0; w < NW; w++) acc[r][w] += a * wv[w];
            }
        }
        wp += 4 * cols;
    }
}

__global__ void StagedConsume(float* sink, int K, int cols, int cons_warps, unsigned* smid_out)
{
    extern __shared__ __align__(16) unsigned char smem[];
    const int t = threadIdx.x;
    const int n_cons = cons_warps * 32;
    const int kb = 64;
    const int wbytes = kb * cols * 2;
    const int xbytes = kb * 4;
    for (int i = t; i < (wbytes + xbytes) / 4; i += blockDim.x) ((float*)smem)[i] = 1e-3f * (i & 31);
    __syncthreads();
    if (t == 0 && smid_out != nullptr) smid_out[blockIdx.x] = Smid();
    if (t >= n_cons) return;
    const int c = t;
    float acc[1][1];
    acc[0][0] = 0.f;
    const int nb = K / kb;
    if (c < cols) {
        for (int b = 0; b < nb; b++) {
            const __nv_bfloat16* sW = (const __nv_bfloat16*)smem;
            const float* sX = (const float*)(smem + wbytes);
            StagedConsumeColumnS<1, 1>(sW, sX, kb, cols, c, acc);
        }
    }
    if (acc[0][0] == 12345.f) sink[t] = acc[0][0];
}

// ---------------------------------------------------------------------------
// Host harness
// ---------------------------------------------------------------------------
static cudaEvent_t e0, e1;

static bool g_launch_failed = false;

template <typename F>
static float timeit_us(int reps, F&& launch)
{
    launch();
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { g_launch_failed = true; cudaGetLastError(); return -1.f; }
    CK(cudaDeviceSynchronize());
    std::vector<float> v;
    v.reserve(reps);
    for (int r = 0; r < reps; r++) {
        CK(cudaEventRecord(e0)); launch(); CK(cudaEventRecord(e1));
        e = cudaGetLastError();
        if (e != cudaSuccess) { g_launch_failed = true; cudaGetLastError(); return -1.f; }
        CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        v.push_back(ms * 1000.f);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv)
{
    std::string mode = (argc > 1) ? argv[1] : "all";
    int reps = 5;
    size_t slab_mb = 0;
    const char* label = "";
    int ctas = 0;
    for (int a = 2; a < argc; a++) {
        if (!strcmp(argv[a], "--reps")) reps = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--slab-mb")) slab_mb = (size_t)atoll(argv[++a]);
        else if (!strcmp(argv[a], "--label")) label = argv[++a];
        else if (!strcmp(argv[a], "--ctas")) ctas = atoi(argv[++a]);
    }
    int dev; CK(cudaGetDevice(&dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    const int nsms = prop.multiProcessorCount;
    const int g_ctas = ctas ? ctas : nsms;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    int clk; CK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, dev));
    printf("# move_probe label=%s  device=%s  cc=%d.%d  SMs=%d  clock=%d kHz  reps=%d\n",
           label, prop.name, prop.major, prop.minor, nsms, clk, reps);

    const size_t slab_mb_eff = slab_mb ? slab_mb : 4096;
    const size_t nchunks_total = slab_mb_eff * 1024 * 1024 / 16;
    uint4* slab; CK(cudaMalloc(&slab, nchunks_total * 16));
    CK(cudaMemset(slab, 0x11, nchunks_total * 16));
    float* sink; CK(cudaMalloc(&sink, 1 << 20));
    unsigned* smid; CK(cudaMalloc(&smid, 4096 * sizeof(unsigned)));
    float* lat; CK(cudaMalloc(&lat, 4096 * sizeof(float)));

    const int U_LIST[] = {1, 2, 4, 8, 16};
    const int THR_LIST[] = {128, 256, 512, 768, 1024};

    // format a GB/s cell (or FAIL on launch error)
    static char cellbuf[16];
    auto gcell = [](float us, double bytes) -> const char* {
        if (us < 0) { snprintf(cellbuf, sizeof(cellbuf), "  FAIL"); return cellbuf; }
        snprintf(cellbuf, sizeof(cellbuf), "%6.1f", bytes / us / 1e3);
        return cellbuf;
    };

    // per-u dispatch helper (captures the shared device pointers)
    auto run_ldg = [&](int u, int grid, int nthr, size_t per_cta) {
        switch (u) {
            case 1:  return timeit_us(reps, [&] { LdgStream<1> <<<grid, nthr>>>(slab, per_cta, sink, smid); });
            case 2:  return timeit_us(reps, [&] { LdgStream<2> <<<grid, nthr>>>(slab, per_cta, sink, smid); });
            case 4:  return timeit_us(reps, [&] { LdgStream<4> <<<grid, nthr>>>(slab, per_cta, sink, smid); });
            case 8:  return timeit_us(reps, [&] { LdgStream<8> <<<grid, nthr>>>(slab, per_cta, sink, smid); });
            case 16: return timeit_us(reps, [&] { LdgStream<16><<<grid, nthr>>>(slab, per_cta, sink, smid); });
            case 32: return timeit_us(reps, [&] { LdgStream<32><<<grid, nthr>>>(slab, per_cta, sink, smid); });
            case 64: return timeit_us(reps, [&] { LdgStream<64><<<grid, nthr>>>(slab, per_cta, sink, smid); });
            default: return 0.f;
        }
    };

    if (mode == "m1" || mode == "all") {
        const int grid = g_ctas;                      // 1 CTA/SM; a --ctas 1 rerun gives 1 CTA
        const size_t per_cta = nchunks_total / grid;
        printf("\n== M1 HBM->reg, %d CTA(s) ==\n", grid);
        printf("%-5s", "thr");
        for (int u : U_LIST) printf(" | U=%-2d", u);
        printf("\n");
            for (int nthr : THR_LIST) {
                printf("%-5d", nthr);
                for (int u : U_LIST) {
                    const float us = run_ldg(u, grid, nthr, per_cta);
                    printf(" | %s", gcell(us, (double)per_cta * 16));
                }
                printf("\n");
            }
            std::vector<unsigned> sm(grid);
        CK(cudaMemcpy(sm.data(), smid, grid * sizeof(unsigned), cudaMemcpyDeviceToHost));
        std::sort(sm.begin(), sm.end());
        const int distinct = (int)(std::unique(sm.begin(), sm.end()) - sm.begin());
        printf("# %d CTA(s): %d distinct smids (want %d)\n", grid, distinct, grid);
        printf("# M1 bytes_in_flight = threads * U * 16 B. Per-SM fair share = 4240/132 = 32 GB/s.\n");
    }

    if (mode == "m1s") {
        // strided [K x N] BF16 slab, row stride N -- the real thin-GEMM weight access.
        const int K = 17408, N = 5120;
        for (int C : {48, 128, 256}) {
            const int maxgrid = N / C;
            __nv_bfloat16* W; CK(cudaMalloc(&W, (size_t)K * N * 2));
            CK(cudaMemset(W, 0x11, (size_t)K * N * 2));
            const double bytes = (double)K * C * 2;
            for (int grid_t : {1, maxgrid}) {
                printf("\n== M1s strided C=%-3d %d CTA(s) ==\n", C, grid_t);
                printf("%-5s", "thr");
                for (int u : U_LIST) printf(" | U=%-2d", u);
                printf("\n");
                for (int nthr : THR_LIST) {
                    printf("%-5d", nthr);
                    for (int u : U_LIST) {
                        float us = 0.f;
                        switch (u) {
                            case 1:  us = timeit_us(reps, [&] { LdgStrided<1> <<<grid_t, nthr>>>(W, K, N, C, sink, smid); }); break;
                            case 2:  us = timeit_us(reps, [&] { LdgStrided<2> <<<grid_t, nthr>>>(W, K, N, C, sink, smid); }); break;
                            case 4:  us = timeit_us(reps, [&] { LdgStrided<4> <<<grid_t, nthr>>>(W, K, N, C, sink, smid); }); break;
                            case 8:  us = timeit_us(reps, [&] { LdgStrided<8> <<<grid_t, nthr>>>(W, K, N, C, sink, smid); }); break;
                            case 16: us = timeit_us(reps, [&] { LdgStrided<16><<<grid_t, nthr>>>(W, K, N, C, sink, smid); }); break;
                        }
                        printf(" | %s", gcell(us, bytes));
                    }
                    printf("\n");
                }
            }
            CK(cudaFree(W));
        }
    }

    if (mode == "m2" || mode == "all") {
        const size_t npool = (size_t)32 * 1024 * 1024;      // 256 MB pool (>> L2)
        unsigned long long* next; CK(cudaMalloc(&next, npool * 8));
        std::vector<unsigned long long> perm(npool);
        for (size_t i = 0; i < npool; i++) perm[i] = i;
        std::mt19937_64 rng(0x9e3779b97f4a7c15ULL);
        std::shuffle(perm.begin(), perm.end(), rng);
        CK(cudaMemcpy(next, perm.data(), npool * 8, cudaMemcpyHostToDevice));
        const unsigned mask = (unsigned)(npool - 1);
        const int steps = 4096;

        printf("\n== M2 latency (pointer chase, dependent DRAM misses) ==\n");
        {
            float us = timeit_us(reps, [&] { ChaseBase<<<1, 32>>>(next, mask, steps, lat); });
            float l; CK(cudaMemcpy(&l, lat, 4, cudaMemcpyDeviceToHost));
            printf("%-16s %8.1f ns/step\n", "base(1 thr)", l);
        }
        printf("%-10s %12s %14s %14s\n", "thr", "lat ns", "predBW@U=1", "predBW@U=16");
        for (int nthr : THR_LIST) {
            float us = timeit_us(reps, [&] { ChaseLoad<<<1, 1024>>>(next, mask, steps, lat, nthr, smid); });
            float l; CK(cudaMemcpy(&l, lat, 4, cudaMemcpyDeviceToHost));
            const double pred1 = (double)nthr * 16 / l;
            const double pred16 = (double)nthr * 16 * 16 / l;
            printf("%-10d %12.1f %14.2f %14.2f\n", nthr, l, pred1, pred16);
        }
        CK(cudaFree(next));
    }

    if (mode == "m3" || mode == "all") {
        printf("\n== M3 E4: 1 CTA vs 2/4 CTAs per SM (co-residency via %%smid) ==\n");
        struct cfg { int cta; int thr; int per_sm; const char* name; };
        std::vector<cfg> cfgs = {
            {g_ctas,       512, 1, "1x512"},
            {2 * g_ctas,   256, 2, "2x256"},
            {g_ctas,      1024, 1, "1x1024"},
            {2 * g_ctas,   512, 2, "2x512"},
            {4 * g_ctas,   256, 4, "4x256"},
        };
        for (const int u : {2, 4}) {
            printf("-- U=%d --\n", u);
            for (auto& c : cfgs) {
                const size_t per_cta = nchunks_total / c.cta;
                const float us = run_ldg(u, c.cta, c.thr, per_cta);
                const double per_sm_bytes = (double)per_cta * 16 * c.per_sm;
                std::vector<unsigned> sm(c.cta);
                CK(cudaMemcpy(sm.data(), smid, c.cta * 4, cudaMemcpyDeviceToHost));
                std::sort(sm.begin(), sm.end());
                const int distinct = (int)(std::unique(sm.begin(), sm.end()) - sm.begin());
                printf("%-9s thr=%4d ctas=%4d  per-SM GB/s=%6.1f  distinct smid=%d (want %d)\n",
                       c.name, c.thr, c.cta, per_sm_bytes / us / 1e3, distinct, g_ctas);
            }
        }
    }

    if (mode == "m4" || mode == "all") {
        // thin gate_up Column2 body, standalone: two BF16 weight streams, one
        // column per thread, U k-steps unrolled (2U weight registers in flight).
        const int K = 5120, C = 256;
        printf("\n== M4 thin Column2 (K=%d, C=%d, 2U weights in flight; cap via build flags) ==\n", K, C);
        printf("%-7s", "grid");
        for (int u : {16, 32, 64}) printf(" | U=%-3d", u);
        printf("\n");
        for (int grid : {1, g_ctas}) {
            const int N = grid * C;
            __nv_bfloat16* W0; __nv_bfloat16* W1; float* x;
            CK(cudaMalloc(&W0, (size_t)K * N * 2));
            CK(cudaMalloc(&W1, (size_t)K * N * 2));
            CK(cudaMalloc(&x, (size_t)K * 4));
            CK(cudaMemset(W0, 0x11, (size_t)K * N * 2));
            CK(cudaMemset(W1, 0x22, (size_t)K * N * 2));
            CK(cudaMemset(x, 0, (size_t)K * 4));
            const double bytes = (double)K * C * 2 * 2;   // two weights
            printf("%-7d", grid);
            for (int u : {16, 32, 64}) {
                float us = 0.f;
                switch (u) {
                    case 16: us = timeit_us(reps, [&] { ThinCol2<16><<<grid, C>>>(W0, W1, x, K, N, C, sink, smid); }); break;
                    case 32: us = timeit_us(reps, [&] { ThinCol2<32><<<grid, C>>>(W0, W1, x, K, N, C, sink, smid); }); break;
                    case 64: us = timeit_us(reps, [&] { ThinCol2<64><<<grid, C>>>(W0, W1, x, K, N, C, sink, smid); }); break;
                }
                printf(" | %s", gcell(us, bytes));
            }
            printf("\n");
            CK(cudaFree(W0)); CK(cudaFree(W1)); CK(cudaFree(x));
        }
    }

    if (mode == "m5" || mode == "all") {
        printf("\n== M5 HBM->SMEM cp.async 16-B, W issuing warps (ring 48 KB) ==\n");
        const int K = 17408, C = 256, kb = 32;
        const int grid = g_ctas;
        const int N = grid * C;
        __nv_bfloat16* W; CK(cudaMalloc(&W, (size_t)K * N * 2));
        CK(cudaMemset(W, 0x11, (size_t)K * N * 2));
        const double bytes = (double)K * C * 2;
        for (int warps : {2, 4, 8, 16, 32}) {
            const int nthr = warps * 32;
            const int S = 3;
            const int sm = kb * C * 2 * S;
            auto kern = CpAsyncRing<3>;
            CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            const float us = timeit_us(reps, [&] { kern<<<grid, nthr, sm>>>(W, sink, K, N, C, kb, nthr, smid); });
            printf("cp.async W=%-2d thr=%-4d  per-SM GB/s=%6.2f  total GB/s=%6.2f\n",
                   warps, nthr, bytes / us / 1e3, bytes * grid / us / 1e3);
        }
        CK(cudaFree(W));
#if HAS_TMA
        printf("# HAS_TMA built (sm_90). TMA bulk 1-D (contiguous slab), one elected thread, chunk in {4,16,64} KB:\n");
        {
            const int per_cta_mb = 8;                       // match cp.async's ~8.9 MB/CTA
            const int bytes_total = grid * per_cta_mb * 1024 * 1024;
            unsigned char* src; CK(cudaMalloc(&src, bytes_total));
            CK(cudaMemset(src, 0x11, bytes_total));
            for (int chunk_kb : {4, 16, 64}) {
                const int bytes = chunk_kb * 1024;
                const int nbulk = per_cta_mb * 1024 * 1024 / bytes;
                const int S = 3, sm = bytes * S + 256;
                auto kern = TmaBulk<3>;
                CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
                const float us = timeit_us(reps, [&] { kern<<<grid, 32, sm>>>(src, sink, chunk_kb, nbulk, smid); });
                printf("tma-bulk chunk=%-3dKB  per-SM GB/s=%6.2f  total GB/s=%6.2f\n",
                       chunk_kb, (double)per_cta_mb * 1024 * 1024 / us / 1e3,
                       (double)bytes_total / us / 1e3);
            }
            CK(cudaFree(src));
        }
#else
        printf("# TMA not built (this binary is sm_89); build -arch=sm_90 to measure it.\n");
#endif
    }

    if (mode == "m6" || mode == "all") {
        printf("\n== M6 SMEM->registers ==\n");
        const int iters = 1000000;
        for (int nthr : THR_LIST) {
            auto kern = Lds128;
            const int sm = 48 * 1024;
            CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            const float us = timeit_us(reps, [&] { kern<<<1, nthr, sm>>>(sink, iters, nthr, smid); });
            const double bytes = (double)nthr * iters * 16;
            printf("LDS.128 nthr=%-5d  per-SM GB/s=%8.1f\n", nthr, bytes / us / 1e3);
        }
        const int K = 17408, cols = 48;
        for (int cw : {2, 4, 8}) {
            auto kern = StagedConsume;
            const int sm = 48 * 1024;
            CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            const float us = timeit_us(reps, [&] { kern<<<1, 256, sm>>>(sink, K, cols, cw, smid); });
            printf("staged-consume cw=%-2d (cols=48, K=17408)  per-SM us=%8.1f\n", cw, us);
        }
    }

    CK(cudaFree(slab)); CK(cudaFree(sink)); CK(cudaFree(smid)); CK(cudaFree(lat));
    printf("# done%s\n", g_launch_failed ? "  (some launches FAILED: cells marked FAIL are infeasible, not measured)" : "");
    return 0;
}
