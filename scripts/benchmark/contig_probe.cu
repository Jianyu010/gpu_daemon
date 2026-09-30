// contig_probe.cu -- how much does the weight layout of ONE job cost?
//
// A TAPID GEMM job over output columns [c0, c0+C) streams a [K x C] slab of a
// row-major [K x N] BF16 weight matrix: K separate runs of 2C bytes, N*2 bytes
// apart ("strided"). If the weights were stored tile-major (each job's slab
// contiguous) the same bytes would be one run ("pretiled"). This probe streams
// exactly one such slab per CTA (G CTAs = G distinct column tiles, as in a
// production stage) and times it with:
//   ldg-strided / ldg-pretiled : 256 threads, 16-B __ldcs loads, U in flight
//   tma2d-strided              : one thread, cp.async.bulk.tensor.2d boxes [kb x C]
//   bulk-pretiled              : one thread, 1-D cp.async.bulk chunks
// No consumer: this is the copy side only.
//
// Build (sm_90a for TMA, needs the driver API for the tensor map):
//   nvcc -O2 -std=c++17 -arch=sm_90a -o contig_probe scripts/benchmark/contig_probe.cu -lcuda
// Run:  contig_probe [--reps 5]
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

__device__ __forceinline__ uint64_t Gtimer()
{
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ uint32_t Smid()
{
    uint32_t s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s;
}
__device__ __forceinline__ uint32_t SmemU32(const void* p)
{
    return (uint32_t)__cvta_generic_to_shared(p);
}

struct Rec { unsigned long long t0, t1; unsigned smid, pad; };

// ---- LDG: every thread streams 16-B chunks, U independent loads per round ----
template <int U, bool Pretiled>
__global__ void __launch_bounds__(256, 1)
LdgSlab(const __nv_bfloat16* __restrict__ W, int K, int N, int C, Rec* rec, uint32_t* sink)
{
    const int j = blockIdx.x;                      // column tile
    const uint64_t c0 = (uint64_t)j * C;
    const int cpr = C / 8;                         // 16-B chunks per k-row
    const uint64_t n = (uint64_t)K * cpr;
    __syncthreads();
    const uint64_t t0 = Gtimer();
    uint32_t acc = 0;
    for (uint64_t base = threadIdx.x; base < n; base += (uint64_t)blockDim.x * U) {
        uint4 v[U];
        #pragma unroll
        for (int u = 0; u < U; u++) {
            const uint64_t i = base + (uint64_t)u * blockDim.x;
            const uint64_t ii = i < n ? i : base;
            const __nv_bfloat16* p;
            if (Pretiled) p = W + c0 * K + ii * 8;                       // slab j contiguous
            else          p = W + (ii / cpr) * N + c0 + (ii % cpr) * 8;  // row-major [K x N]
            v[u] = __ldcs(reinterpret_cast<const uint4*>(p));
        }
        #pragma unroll
        for (int u = 0; u < U; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    __syncthreads();
    const uint64_t t1 = Gtimer();
    if (acc == 0x12345678u) sink[0] = acc;
    if (threadIdx.x == 0) { rec[j].t0 = t0; rec[j].t1 = t1; rec[j].smid = Smid(); }
}

// ---- mbarrier helpers ----
__device__ __forceinline__ void MbarInit(uint64_t* b, uint32_t c)
{ asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(SmemU32(b)), "r"(c) : "memory"); }
__device__ __forceinline__ void MbarExpectTx(uint64_t* b, uint32_t bytes)
{ asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(SmemU32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void MbarWait(uint64_t* b, uint32_t parity)
{
    uint32_t done = 0;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0,1,0,p; }"
                     : "=r"(done) : "r"(SmemU32(b)), "r"(parity) : "memory");
    } while (!done);
}

constexpr int kSlots = 4;
constexpr int kSlotBytes = 48 * 1024 / kSlots;   // 12 KB per slot, 48 KB ring

// ---- TMA 1-D bulk over a pretiled (contiguous) slab, one issuing thread ----
__global__ void __launch_bounds__(256, 1)
BulkSlab(const unsigned char* __restrict__ W, int K, int C, int chunk, Rec* rec)
{
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) uint64_t full[kSlots];
    const int j = blockIdx.x;
    const uint64_t bytes = (uint64_t)K * C * 2;
    const unsigned char* src = W + (uint64_t)j * bytes;
    const uint64_t nchunks = (bytes + chunk - 1) / chunk;
    if (threadIdx.x == 0) {
        for (int s = 0; s < kSlots; s++) MbarInit(&full[s], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const uint64_t t0 = Gtimer();
    if (threadIdx.x == 0) {
        for (uint64_t b = 0; b < nchunks; b++) {
            const int s = (int)(b % kSlots);
            if (b >= kSlots) MbarWait(&full[s], (uint32_t)(((b / kSlots) - 1) & 1));
            const uint64_t rem = bytes - b * chunk;
            const uint32_t n = (uint32_t)(rem < (uint64_t)chunk ? rem : (uint64_t)chunk);
            MbarExpectTx(&full[s], n);
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(SmemU32(smem + s * kSlotBytes)), "l"(src + b * chunk), "r"(n),
                            "r"(SmemU32(&full[s])) : "memory");
        }
        for (uint64_t b = (nchunks > kSlots ? nchunks - kSlots : 0); b < nchunks; b++)
            MbarWait(&full[b % kSlots], (uint32_t)((b / kSlots) & 1));
    }
    __syncthreads();
    const uint64_t t1 = Gtimer();
    if (threadIdx.x == 0) { rec[j].t0 = t0; rec[j].t1 = t1; rec[j].smid = Smid(); }
}

// ---- TMA 2-D boxes [kb x C] out of the row-major [K x N] matrix ----
__global__ void __launch_bounds__(256, 1)
Tma2dSlab(const __grid_constant__ CUtensorMap tmap, int K, int C, int kb, Rec* rec)
{
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) uint64_t full[kSlots];
    const int j = blockIdx.x;
    const int nb = K / kb;
    const uint32_t box_bytes = (uint32_t)kb * C * 2;
    if (threadIdx.x == 0) {
        for (int s = 0; s < kSlots; s++) MbarInit(&full[s], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const uint64_t t0 = Gtimer();
    if (threadIdx.x == 0) {
        for (int b = 0; b < nb; b++) {
            const int s = b % kSlots;
            if (b >= kSlots) MbarWait(&full[s], (uint32_t)(((b / kSlots) - 1) & 1));
            MbarExpectTx(&full[s], box_bytes);
            const int x = j * C, y = b * kb;   // innermost coord = column
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                         " [%0], [%1, {%2, %3}], [%4];"
                         :: "r"(SmemU32(smem + s * kSlotBytes)), "l"(&tmap), "r"(x), "r"(y),
                            "r"(SmemU32(&full[s])) : "memory");
        }
        for (int b = (nb > kSlots ? nb - kSlots : 0); b < nb; b++)
            MbarWait(&full[b % kSlots], (uint32_t)((b / kSlots) & 1));
    }
    __syncthreads();
    const uint64_t t1 = Gtimer();
    if (threadIdx.x == 0) { rec[j].t0 = t0; rec[j].t1 = t1; rec[j].smid = Smid(); }
}

struct Stat { double job_us_med, wall_us, gbs_per_cta, gbs_total; int smids; };

static Stat Summ(const std::vector<Rec>& r, double bytes_per_cta)
{
    std::vector<double> d; unsigned long long lo = ~0ull, hi = 0;
    std::vector<unsigned> sm;
    for (auto& x : r) {
        d.push_back((x.t1 - x.t0) * 1e-3);
        lo = std::min(lo, x.t0); hi = std::max(hi, x.t1); sm.push_back(x.smid);
    }
    std::sort(d.begin(), d.end());
    std::sort(sm.begin(), sm.end());
    Stat s{};
    s.job_us_med = d[d.size() / 2];
    s.wall_us = (hi - lo) * 1e-3;
    s.gbs_per_cta = bytes_per_cta / (s.job_us_med * 1e3);
    s.gbs_total = bytes_per_cta * r.size() / (s.wall_us * 1e3);
    s.smids = (int)(std::unique(sm.begin(), sm.end()) - sm.begin());
    return s;
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                             const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                             CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

int main(int argc, char** argv)
{
    int reps = 5;
    for (int a = 1; a < argc; a++) if (!strcmp(argv[a], "--reps")) reps = atoi(argv[++a]);
    cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p, 0));
    printf("# contig_probe device=%s cc=%d.%d SMs=%d reps=%d\n", p.name, p.major, p.minor,
           p.multiProcessorCount, reps);

    struct Geo { const char* name; int K, N, C; };
    const Geo geos[] = {
        {"down 1x48   (K=17408,N=5120,C=48)",  17408, 5120, 48},
        {"down 1x256  (K=17408,N=5120,C=256)", 17408, 5120, 256},
        {"gate 1x256  (K=5120,N=17408,C=256)", 5120, 17408, 256},
        {"gate 1x48   (K=5120,N=17408,C=48)",  5120, 17408, 48},
    };
    EncodeFn encode = nullptr;
    cudaDriverEntryPointQueryResult q;
    CK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&encode, cudaEnableDefault, &q));

    uint32_t* sink; CK(cudaMalloc(&sink, 64));
    for (const Geo& g : geos) {
        const size_t elems = (size_t)g.K * g.N;
        __nv_bfloat16* W; CK(cudaMalloc(&W, elems * 2));
        CK(cudaMemset(W, 1, elems * 2));
        const int tiles = g.N / g.C;
        const double bytes = (double)g.K * g.C * 2;
        Rec* rec; CK(cudaMalloc(&rec, sizeof(Rec) * tiles));
        CK(cudaFuncSetAttribute(BulkSlab, cudaFuncAttributeMaxDynamicSharedMemorySize, 48 * 1024));
        CK(cudaFuncSetAttribute(Tma2dSlab, cudaFuncAttributeMaxDynamicSharedMemorySize, 48 * 1024));

        // tensor map over the row-major [K x N] matrix
        int kb = kSlotBytes / (g.C * 2); if (kb > 256) kb = 256;
        while (g.K % kb) kb--;
        CUtensorMap tm;
        cuuint64_t dims[2] = {(cuuint64_t)g.N, (cuuint64_t)g.K};
        cuuint64_t strides[1] = {(cuuint64_t)g.N * 2};
        cuuint32_t box[2] = {(cuuint32_t)g.C, (cuuint32_t)kb};
        cuuint32_t es[2] = {1, 1};
        CUresult er = encode(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, W, dims, strides, box, es,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        const bool tma_ok = er == CUDA_SUCCESS && g.C <= 256;

        const int grids[2] = {1, std::min(tiles, 120)};
        printf("\n== %s  slab %.2f MB/job, %d column tiles, tma2d box %dx%d ==\n",
               g.name, bytes / 1e6, tiles, kb, g.C);
        printf("%-16s %6s %10s %10s %12s %12s %6s\n", "arm", "CTAs", "job_us", "wall_us",
               "GB/s/CTA", "GB/s total", "SMs");
        for (int gi = 0; gi < 2; gi++) {
            const int G = grids[gi];
            auto run = [&](const char* name, auto launch) {
                std::vector<Stat> ss;
                for (int r = 0; r < reps + 1; r++) {
                    launch(G);
                    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
                    std::vector<Rec> h(G);
                    CK(cudaMemcpy(h.data(), rec, sizeof(Rec) * G, cudaMemcpyDeviceToHost));
                    if (r) ss.push_back(Summ(h, bytes));
                }
                std::sort(ss.begin(), ss.end(), [](const Stat& a, const Stat& b) { return a.job_us_med < b.job_us_med; });
                const Stat& m = ss[ss.size() / 2];
                printf("%-16s %6d %10.1f %10.1f %12.2f %12.1f %6d\n", name, G, m.job_us_med, m.wall_us,
                       m.gbs_per_cta, m.gbs_total, m.smids);
            };
            run("ldg-strided U4", [&](int G) { LdgSlab<4, false><<<G, 256>>>(W, g.K, g.N, g.C, rec, sink); });
            run("ldg-pretiled U4", [&](int G) { LdgSlab<4, true><<<G, 256>>>(W, g.K, g.N, g.C, rec, sink); });
            run("ldg-strided U16", [&](int G) { LdgSlab<16, false><<<G, 256>>>(W, g.K, g.N, g.C, rec, sink); });
            run("ldg-pretiled U16", [&](int G) { LdgSlab<16, true><<<G, 256>>>(W, g.K, g.N, g.C, rec, sink); });
            if (tma_ok)
                run("tma2d-strided", [&](int G) { Tma2dSlab<<<G, 256, 48 * 1024>>>(tm, g.K, g.C, kb, rec); });
            run("bulk-pretiled 4K", [&](int G) { BulkSlab<<<G, 256, 48 * 1024>>>((const unsigned char*)W, g.K, g.C, 4096, rec); });
            run("bulk-pretiled 12K", [&](int G) { BulkSlab<<<G, 256, 48 * 1024>>>((const unsigned char*)W, g.K, g.C, kSlotBytes, rec); });
        }
        CK(cudaFree(rec)); CK(cudaFree(W));
    }
    return 0;
}
