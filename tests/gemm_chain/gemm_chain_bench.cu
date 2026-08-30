// ====================================================================
// gemm_chain_bench — a fully controlled orchestration experiment.
//
//   Y = ((((X * A) * B) * C) * D)  -- four square FP32 GEMMs, chained, with a
//                                     FULL barrier between them.
//
// Written activation-on-the-left because that is TAPID's DataBlock layout: a
// [rows, cols] activation times a K-major [K, N] weight. It is the transpose of
// D*(C*(B*(A*X))) and identical in cost, shape and dependency structure.
//
// Four rungs run the SAME arithmetic (include/kernels/gemm_chain_tile.cuh) over
// the SAME 128x128 tile decomposition. Only the orchestration differs:
//
// The rungs vary TWO independent axes. Grid width (how many CTAs) and what
// supplies the barrier between one GEMM and the next:
//
//   rung        launches   grid width   inter-GEMM barrier      tile index from
//   L1 launch   n          4096 (all)   kernel boundary         blockIdx
//   L2 stride   n          grid_ctas    kernel boundary         blockIdx + stride
//   L3 fused    1          grid_ctas    cg::grid_group::sync()  blockIdx + stride
//   L4 tapid    0 (resident) workers    graph dependency edge   atomic fetch_add
//
//   L2 - L1  isolates grid width alone. Both still relaunch per GEMM; L2 is NOT
//            persistent across the chain, it just uses TAPID's CTA count.
//   L3 - L2  isolates the barrier: same width, but blocks now live across the
//            whole chain (cooperative launch, fully co-resident) and synchronise
//            in-kernel. This is the rung shaped like TAPID.
//   L4 - L3  is then everything else TAPID does: per-job acquisition off a
//            dependency graph instead of an arithmetic tile index.
//
// Side rungs L2i / L2d / L2x add TAPID's indirect WorkerOP dispatch and its
// polling daemon CTAs to L2, so those costs can be charged separately.
//
// Every rung is measured at 1, 2, 4 and 8 chained GEMMs, so a linear fit
// separates fixed per-batch cost (intercept) from per-GEMM cost (slope). That
// matters most for L4, whose wall clock also carries a 256 MiB H2D and a
// 256 MiB D2H that the other rungs do not pay.
// ====================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <string>
#include <thread>
#include <vector>

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include "config.cuh"
#include "buffer_types.cuh"
#include "host_scheduler.cuh"
#include "kernels/gemm_chain_tile.cuh"
#include "tapid/pipeline.cuh"
#include "tapid/registry.cuh"
#include "tapid/weights.cuh"

#ifdef TAPID_TEST_CORE_PROFILE
#include "core_profile.cuh"
#endif

#include "gemm_chain_ids.cuh"

namespace cg = cooperative_groups;

#define CU_OK(call)                                                            \
    do {                                                                       \
        const cudaError_t _e = (call);                                         \
        if (_e != cudaSuccess) {                                               \
            std::printf("[cuda] %s:%d %s -> %s\n", __FILE__, __LINE__, #call,  \
                        cudaGetErrorString(_e));                               \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace {

constexpr uint32_t kTileRows = gemm_chain::kBM;
constexpr uint32_t kTileCols = gemm_chain::kBN;
constexpr uint32_t kDefaultGridCtas = (uint32_t)N_WORKERS_PER_DEVICE;

__device__ __forceinline__ gemm_chain::TileArgs MakeTile(
    const float* X, const float* W, float* Y, uint32_t M, uint32_t N,
    uint32_t K, uint32_t row_tile, uint32_t col_tile)
{
    // Every activation buffer in the chain is [rows, N] -- the same carrier
    // shape TAPID's DataBlock uses -- so the row stride is N even when the
    // reduction only walks the first K columns.
    gemm_chain::TileArgs a{};
    a.X = X; a.W = W; a.Y = Y;
    a.ldx = N; a.ldw = N; a.ldy = N;
    a.K = K;
    a.row_beg = row_tile * kTileRows;
    a.row_end = min(a.row_beg + kTileRows, M);
    a.col_beg = col_tile * kTileCols;
    a.col_end = min(a.col_beg + kTileCols, N);
    return a;
}

// ---- L1: natural grid, one CTA per output tile ---------------------------
// One launch per GEMM, cudaDeviceSynchronize between. 4096 CTAs, each computes
// exactly one tile and exits, so ~132 are resident at a time and the hardware
// backfills. Oversubscription, not concurrency.
__global__ __launch_bounds__(gemm_chain::kThreads)
void GemmNaturalKernel(const float* X, const float* W, float* Y,
                       uint32_t M, uint32_t N, uint32_t K)
{
    extern __shared__ float smem[];
    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    const gemm_chain::TileArgs a =
        MakeTile(X, W, Y, M, N, K, blockIdx.y, blockIdx.x);
    gemm_chain::Tile(a, smem, tid);
}

// ---- L2: narrow grid, grid-stride over tiles -----------------------------
// STILL ONE LAUNCH PER GEMM, like L1 -- the inter-GEMM barrier is the kernel
// boundary, not anything in here. The ONLY difference from L1 is grid width:
// L1 launches one CTA per output tile (4096) and each exits after one tile;
// this launches `grid_ctas` and walks the tiles with a grid-stride loop, so
// TAPID's worker count can be reproduced without changing anything else.
// It is NOT persistent across the chain -- L3 is the kernel that is.
__global__ __launch_bounds__(gemm_chain::kThreads)
void GemmStrideKernel(const float* X, const float* W, float* Y,
                       uint32_t M, uint32_t N, uint32_t K,
                       uint32_t row_tiles, uint32_t col_tiles)
{
    extern __shared__ float smem[];
    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    const uint32_t total = row_tiles * col_tiles;
    for (uint32_t t = blockIdx.x; t < total; t += gridDim.x) {
        const gemm_chain::TileArgs a =
            MakeTile(X, W, Y, M, N, K, t / col_tiles, t % col_tiles);
        gemm_chain::Tile(a, smem, tid);
    }
}



// ---- L2i: L2 through an indirect device function pointer ----------------
// TAPID resolves a registered WorkerOP through g_worker_fn_table[], i.e. an
// indirect __device__ call. An indirect callee cannot be inlined, so ptxas has
// to give it the ABI treatment -- a real stack frame, and whatever that does to
// a body whose hot state is a 64-element register accumulator. This rung is the
// identical tile reached the identical way, so it prices that indirection with
// nothing else attached.
using TileFn = void (*)(const gemm_chain::TileArgs&, float*, uint32_t);

__device__ void TileThroughPointer(const gemm_chain::TileArgs& a, float* smem,
                                   uint32_t tid)
{
    gemm_chain::Tile(a, smem, tid);
}

__device__ TileFn g_tile_fn = nullptr;

__global__ void InstallTileFn() { g_tile_fn = TileThroughPointer; }

__global__ __launch_bounds__(gemm_chain::kThreads)
void GemmStrideIndirectKernel(const float* X, const float* W, float* Y,
                               uint32_t M, uint32_t N, uint32_t K,
                               uint32_t row_tiles, uint32_t col_tiles)
{
    extern __shared__ float smem[];
    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    const uint32_t total = row_tiles * col_tiles;
    for (uint32_t t = blockIdx.x; t < total; t += gridDim.x) {
        const gemm_chain::TileArgs a =
            MakeTile(X, W, Y, M, N, K, t / col_tiles, t % col_tiles);
        g_tile_fn(a, smem, tid);
    }
}

// ---- L2d: L2 plus daemon impostors -------------------------------------
// TAPID's persistent launch is N_WORKERS_PER_DEVICE workers PLUS N_DAEMON_BLOCKS
// CTAs that do nothing but poll device memory for the lifetime of the work.
// This reproduces exactly that shape -- same GEMM CTAs, same grid-stride loop,
// plus `n_daemons` CTAs spinning on a device-scope atomic until every worker CTA
// has retired. It isolates "the daemons steal memory-system throughput from the
// workers" from everything else about the megakernel.
template <bool kIndirect>
__global__ __launch_bounds__(gemm_chain::kThreads)
void GemmStrideDaemonKernel(const float* X, const float* W, float* Y,
                             uint32_t M, uint32_t N, uint32_t K,
                             uint32_t row_tiles, uint32_t col_tiles,
                             uint32_t n_workers, unsigned int* done)
{
    if (blockIdx.x >= n_workers) {
        if (threadIdx.x == 0u && threadIdx.y == 0u) {
            while (atomicAdd(done, 0u) < n_workers) { /* no backoff, like JobIssuer */ }
        }
        return;
    }
    extern __shared__ float smem[];
    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    const uint32_t total = row_tiles * col_tiles;
    for (uint32_t t = blockIdx.x; t < total; t += n_workers) {
        const gemm_chain::TileArgs a =
            MakeTile(X, W, Y, M, N, K, t / col_tiles, t % col_tiles);
        if (kIndirect) g_tile_fn(a, smem, tid);
        else gemm_chain::Tile(a, smem, tid);
    }
    __syncthreads();
    if (tid == 0u) atomicAdd(done, 1u);
}

// ---- L3: ONE launch for the whole chain, grid barrier between GEMMs -------
// The genuinely persistent rung: blocks are created once and do not exit until
// all n GEMMs are done, so the grid must be fully co-resident (hence the
// cooperative launch) -- exactly TAPID's constraint. The inter-GEMM barrier is
// cg::grid_group::sync(), i.e. a device-memory poll, which is what makes this
// the honest price of "replace the kernel boundary with an in-kernel barrier".
// Buffers: stage 0 reads X, stage s>0 reads scratch[(s-1)&1]; stage s writes
// scratch[s&1]. Identical chain to every other rung.
__global__ __launch_bounds__(gemm_chain::kThreads)
void GemmChainFusedKernel(const float* X, const float* const* W, float* s0,
                          float* s1, uint32_t M, uint32_t N, uint32_t K,
                          uint32_t n_stages, uint32_t row_tiles,
                          uint32_t col_tiles)
{
    extern __shared__ float smem[];
    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    const uint32_t total = row_tiles * col_tiles;
    cg::grid_group grid = cg::this_grid();

    for (uint32_t s = 0u; s < n_stages; s++) {
        const float* in = (s == 0u) ? X : (((s - 1u) & 1u) ? s1 : s0);
        float* out = (s & 1u) ? s1 : s0;
        for (uint32_t t = blockIdx.x; t < total; t += gridDim.x) {
            const gemm_chain::TileArgs a =
                MakeTile(in, W[s & 3u], out, M, N, K, t / col_tiles,
                         t % col_tiles);
            gemm_chain::Tile(a, smem, tid);
        }
        grid.sync();
    }
}

// ---- host helpers --------------------------------------------------------

double NowMs()
{
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Deterministic, reproducible, and scaled so a chain of GEMMs neither
// overflows nor decays: entries are ~U(-1,1) / sqrt(K).
void FillDeterministic(std::vector<float>& v, uint64_t seed, float scale)
{
    uint64_t s = seed * 6364136223846793005ull + 1442695040888963407ull;
    for (size_t i = 0; i < v.size(); i++) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const uint32_t bits = (uint32_t)(s >> 33);
        v[i] = ((float)(bits & 0xFFFFu) / 32768.0f - 1.0f) * scale;
    }
}

struct Diff {
    double rel_rms;
    double max_abs;
    uint64_t exact;
    uint64_t total;
};

Diff Compare(const std::vector<float>& got, const std::vector<float>& want)
{
    Diff d{0.0, 0.0, 0u, (uint64_t)want.size()};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); i++) {
        const double e = (double)got[i] - (double)want[i];
        num += e * e;
        den += (double)want[i] * (double)want[i];
        d.max_abs = std::max(d.max_abs, std::fabs(e));
        if (got[i] == want[i]) d.exact++;
    }
    d.rel_rms = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return d;
}

// Median of a small sample; the reported statistic for every rung.
double Median(std::vector<double> v)
{
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Row {
    const char* rung;
    uint32_t stages;
    double ms;
    double tflops;
};

std::vector<Row> g_rows;

void Record(const char* rung, uint32_t stages, double ms, uint32_t M,
            uint32_t N, uint32_t K)
{
    const double flop = 2.0 * (double)M * N * K * stages;
    g_rows.push_back(Row{rung, stages, ms, flop / (ms * 1e-3) / 1e12});
}


// T(2n) - T(n): the wall clock of n GEMMs with every fixed per-batch cost
// differenced away -- no model, no fit, just two measurements of the same rung.
// This is the "ignore preparation and retirement" comparison: for the launch
// rungs it is first-launch-to-last-sync, and for TAPID it is what is left of
// batch-in-to-result-out once admission, the host copies and publication (all
// of which are stage-count independent) cancel.
bool SteadyState(const char* rung, uint32_t n, double* out)
{
    double tn = -1.0, t2n = -1.0;
    for (const Row& r : g_rows) {
        if (std::strcmp(r.rung, rung) != 0) continue;
        if (r.stages == n) tn = r.ms;
        if (r.stages == 2u * n) t2n = r.ms;
    }
    if (tn < 0.0 || t2n < 0.0) return false;
    *out = t2n - tn;
    return true;
}

// Least-squares fit ms = a + b * stages over the recorded rows of one rung.
void FitLine(const char* rung, double* intercept, double* slope)
{
    double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (const Row& r : g_rows) {
        if (std::strcmp(r.rung, rung) != 0) continue;
        const double x = (double)r.stages;
        n += 1; sx += x; sy += r.ms; sxx += x * x; sxy += x * r.ms;
    }
    const double det = n * sxx - sx * sx;
    if (n < 2 || det == 0.0) { *intercept = 0.0; *slope = 0.0; return; }
    *slope = (n * sxy - sx * sy) / det;
    *intercept = (sy - *slope * sx) / n;
}

}  // namespace

// ---------------------------------------------------------------------
// TAPID rung
// ---------------------------------------------------------------------

namespace {

SetProgramPayload BuildOneStepProgram(BlockClass kind)
{
    Step step{};
    step.node_kind = kind;
    step.layer_idx = 0u;
    step.next_pc   = 0u;
    step.flags     = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    tapid::PipelineBuilder bld;
    bld.set_entry_pc(0).add_flat_tail(&step, 1u);
    return bld.build();
}

struct TapidWeights {
    std::vector<std::vector<float>> values;
    std::vector<tapid::HostWeightBinding> tensors;
};

std::shared_ptr<TapidWeights> MakeTapidWeights(
    const std::vector<std::vector<float>>& host_w, uint32_t K)
{
    auto b = std::make_shared<TapidWeights>();
    b->values = host_w;
    b->tensors.resize(4u);
    for (uint32_t i = 0u; i < 4u; i++) {
        tapid::HostWeightBinding& t = b->tensors[i];
        t.data = b->values[i].data();
        t.binding.ref.layer_idx = 0u;
        t.binding.ref.role = gemm_chain::kRoles[i];
        t.binding.ref.expert_id = WEIGHT_EXPERT_NONE;
        TensorDesc& td = t.binding.desc;
        td.dtype = DType::F32;
        td.shape.rank = 2u;
        td.shape.dim[0] = K;
        td.shape.dim[1] = gemm_chain::kN;
        td.stride.dim[0] = gemm_chain::kN;
        td.stride.dim[1] = 1u;
        td.nbytes = (uint64_t)b->values[i].size() * sizeof(float);
    }
    return b;
}

}  // namespace


#ifdef TAPID_TEST_CORE_PROFILE
// What the device thought it was doing. The two questions this answers:
//   1. is the BODY slower inside the megakernel than in a standalone kernel
//      (i.e. does the shared tile lose to register pressure)?
//   2. if not, where does the wall clock go -- which worker state holds it?
void DumpCoreProfile(HostScheduler& s, uint32_t stages)
{
    static CoreProfile p;   // ~MBs; keep it off the stack
    s.ReadAgentCoreProfile(0, p);

    const uint32_t op = (uint32_t)gemm_chain::kGemmChainOp;
    CoreDurationAggregate body{}, deq{}, ret{}, gap{};
    uint64_t jobs = 0u;
    auto merge = [](CoreDurationAggregate& dst, const CoreDurationAggregate& src) {
        dst.count += src.count;
        dst.total_ns += src.total_ns;
        if (src.max_ns > dst.max_ns) dst.max_ns = src.max_ns;
        if (src.min_ns != 0u && (dst.min_ns == 0u || src.min_ns < dst.min_ns))
            dst.min_ns = src.min_ns;
    };
    uint64_t state_ns[(uint32_t)CoreWorkerState::Count] = {};
    for (uint32_t w = 0u; w < (uint32_t)N_WORKERS_PER_DEVICE; w++) {
        const CoreWorkerOpProfile& o = p.workers[w].op[op];
        jobs += o.jobs_seen;
        merge(body, o.body);
        merge(deq, o.dequeue_to_dispatch);
        merge(ret, o.retirement);
        merge(gap, o.retirement_to_next_dequeue);
        for (uint32_t st = 0u; st < (uint32_t)CoreWorkerState::Count; st++)
            state_ns[st] += p.workers[w].states.total_ns[st];
    }
    auto mean_us = [](const CoreDurationAggregate& a) {
        return a.count ? (double)a.total_ns / (double)a.count / 1e3 : 0.0;
    };
    const double capture_ms =
        (p.capture_end_ns > p.capture_start_ns)
            ? (double)(p.capture_end_ns - p.capture_start_ns) / 1e6 : 0.0;

    std::printf("  [profile %u stages] capture %.1f ms, %llu jobs over %u workers\n",
                stages, capture_ms, (unsigned long long)jobs,
                (uint32_t)N_WORKERS_PER_DEVICE);
    std::printf("    per job (us): body %.1f (max %.1f) | dequeue->dispatch %.1f "
                "| retire %.1f | retire->next dequeue %.1f\n",
                mean_us(body), (double)body.max_ns / 1e3, mean_us(deq),
                mean_us(ret), mean_us(gap));
    uint64_t first_ns = 0u, last_ns = 0u;
    for (uint32_t w = 0u; w < (uint32_t)N_WORKERS_PER_DEVICE; w++) {
        const CoreWorkerOpProfile& o = p.workers[w].op[op];
        if (o.first_start_ns != 0u && (first_ns == 0u || o.first_start_ns < first_ns))
            first_ns = o.first_start_ns;
        if (o.last_end_ns > last_ns) last_ns = o.last_end_ns;
    }
    if (last_ns > first_ns) {
        std::printf("    device span first body start -> last body end: %.1f ms\n",
                    (double)(last_ns - first_ns) / 1e6);
    }
    const double body_cta_ms = (double)body.total_ns / 1e6;
    std::printf("    peak concurrent CTAs in a body: %u of %u workers; "
                "mean %.1f (body CTA-time %.0f ms / capture %.1f ms)\n",
                p.peak_concurrent_ctas[op].load(cuda::memory_order_relaxed),
                (uint32_t)N_WORKERS_PER_DEVICE,
                capture_ms > 0.0 ? body_cta_ms / capture_ms : 0.0,
                body_cta_ms, capture_ms);
    const char* names[] = {"inactive", "worker-op", "promotion-ready",
                           "job-ready", "queues-empty/waitlist-empty",
                           "queues-empty/waitlist-nonempty"};
    double total = 0.0;
    for (uint32_t st = 0u; st < (uint32_t)CoreWorkerState::Count; st++)
        total += (double)state_ns[st];
    for (uint32_t st = 0u; st < (uint32_t)CoreWorkerState::Count; st++) {
        if (state_ns[st] == 0u) continue;
        std::printf("    state %-30s %9.1f ms (%5.1f%% of worker-time)\n",
                    names[st], (double)state_ns[st] / 1e6,
                    total > 0.0 ? 100.0 * (double)state_ns[st] / total : 0.0);
    }
}
#endif

int main(int argc, char** argv)
{
    int gpu = 0;
    uint32_t M = 8192u;
    uint32_t reps = 3u;
    uint32_t grid_ctas = kDefaultGridCtas;
    uint32_t K = gemm_chain::kKFull;
    // Dynamic shared memory REQUESTED by the baseline kernels. They only ever
    // touch gemm_chain::kSmemBytes; the rest exists so the L1/shared carve-out
    // can be matched to the megakernel's (nvlink reports omni_entry at 32944 B
    // static + 40960 B dynamic = 73904 B, against 1024 + 16384 = 17408 here).
    uint32_t smem_request = gemm_chain::kSmemBytes;
    uint32_t n_daemons = 0u;
    bool run_indirect = false;
    bool cta_sweep = false;
    std::vector<uint32_t> stage_counts{1u, 2u, 4u, 8u};
    bool run_tapid = true;
    bool run_baseline = true;

    for (int a = 1; a < argc; a++) {
        const std::string arg = argv[a];
        if (arg == "--gpu" && a + 1 < argc) { gpu = std::atoi(argv[++a]); continue; }
        if (arg == "--rows" && a + 1 < argc) { M = (uint32_t)std::atoi(argv[++a]); continue; }
        if (arg == "--reps" && a + 1 < argc) { reps = (uint32_t)std::atoi(argv[++a]); continue; }
        if (arg == "--stages" && a + 1 < argc) {
            stage_counts.clear();
            char* s = argv[++a];
            for (char* tok = std::strtok(s, ","); tok; tok = std::strtok(nullptr, ","))
                stage_counts.push_back((uint32_t)std::atoi(tok));
            continue;
        }
        if (arg == "--indirect") { run_indirect = true; continue; }
        if (arg == "--daemons" && a + 1 < argc) { n_daemons = (uint32_t)std::atoi(argv[++a]); continue; }
        if (arg == "--smem" && a + 1 < argc) { smem_request = (uint32_t)std::atoi(argv[++a]); continue; }
        if (arg == "--k" && a + 1 < argc) { K = (uint32_t)std::atoi(argv[++a]); continue; }
        if (arg == "--ctas" && a + 1 < argc) { grid_ctas = (uint32_t)std::atoi(argv[++a]); continue; }
        if (arg == "--cta-sweep") { cta_sweep = true; continue; }
        if (arg == "--no-tapid") { run_tapid = false; continue; }
        if (arg == "--no-baseline") { run_baseline = false; continue; }
        std::printf("usage: gemm_chain_bench [--gpu N] [--rows M] [--reps R] "
                    "[--stages 1,2,4,8] [--k K] [--ctas N] [--cta-sweep] "
                    "[--smem BYTES] [--daemons N] [--indirect] "
                    "[--no-tapid] [--no-baseline]\n");
        return 2;
    }

    const uint32_t N = gemm_chain::kN;
    if (M > (uint32_t)N_ROWS_BUFFER || N > (uint32_t)TOKEN_COL_CAP) {
        std::printf("rows %u / cols %u exceed the carrier (N_ROWS_BUFFER=%u, "
                    "TOKEN_COL_CAP=%u)\n", M, N, (uint32_t)N_ROWS_BUFFER,
                    (uint32_t)TOKEN_COL_CAP);
        return 2;
    }

    if (run_tapid) {
        for (uint32_t st : stage_counts) {
            if ((uint32_t)gemm_chain::NodeFor(st, K) >= (uint32_t)MAX_BLOCK_CLASS) {
                std::printf("no SOP registered for %u stages at K=%u "
                            "(K != %u is registered at 4 stages only, "
                            "K in {2048,1024,512})\n",
                            st, K, gemm_chain::kKFull);
                return 2;
            }
        }
    }

    CU_OK(cudaSetDevice(gpu));
    cudaDeviceProp prop{};
    CU_OK(cudaGetDeviceProperties(&prop, gpu));
    std::printf("=== gemm_chain_bench ===\n");
    std::printf("device      : %s, %d SMs, sm_%d%d\n", prop.name,
                prop.multiProcessorCount, prop.major, prop.minor);
    std::printf("problem     : M=%u N=%u K=%u fp32 (carrier width %u), chained %s GEMMs\n",
                M, N, K, N,
                [&] { std::string s; for (uint32_t c : stage_counts) s += std::to_string(c) + " "; return s; }().c_str());
    std::printf("tile        : %ux%u per CTA, %u threads, BK=%u, smem=%u B\n",
                kTileRows, kTileCols, gemm_chain::kThreads, gemm_chain::kBK,
                gemm_chain::kSmemBytes);
    std::printf("L2/L3 grid : %u CTAs (N_WORKERS_PER_DEVICE=%u, device has %d SMs)\n",
                grid_ctas, kDefaultGridCtas, prop.multiProcessorCount);

    const uint32_t row_tiles = (M + kTileRows - 1u) / kTileRows;
    const uint32_t col_tiles = (N + kTileCols - 1u) / kTileCols;
    const size_t act_elems = (size_t)M * N;
    const size_t w_elems   = (size_t)K * N;

    // ---- host data -------------------------------------------------------
    const float scale = 1.0f / std::sqrt((float)K);
    std::vector<float> hX(act_elems);
    FillDeterministic(hX, 1u, scale * 8.0f);
    std::vector<std::vector<float>> hW(4, std::vector<float>(w_elems));
    for (uint32_t i = 0u; i < 4u; i++) FillDeterministic(hW[i], 100u + i, scale);

    // ---- device data -----------------------------------------------------
    float *dX = nullptr, *dS0 = nullptr, *dS1 = nullptr;
    float* dW[4] = {nullptr, nullptr, nullptr, nullptr};
    CU_OK(cudaMalloc(&dX, act_elems * sizeof(float)));
    CU_OK(cudaMalloc(&dS0, act_elems * sizeof(float)));
    CU_OK(cudaMalloc(&dS1, act_elems * sizeof(float)));
    for (uint32_t i = 0u; i < 4u; i++) {
        CU_OK(cudaMalloc(&dW[i], w_elems * sizeof(float)));
        CU_OK(cudaMemcpy(dW[i], hW[i].data(), w_elems * sizeof(float),
                         cudaMemcpyHostToDevice));
    }
    CU_OK(cudaMemcpy(dX, hX.data(), act_elems * sizeof(float),
                     cudaMemcpyHostToDevice));
    float** dWtab = nullptr;
    CU_OK(cudaMalloc(&dWtab, 4 * sizeof(float*)));
    CU_OK(cudaMemcpy(dWtab, dW, 4 * sizeof(float*), cudaMemcpyHostToDevice));
    unsigned int* dDone = nullptr;
    CU_OK(cudaMalloc(&dDone, sizeof(unsigned int)));

    // Same 16x16 block shape the TAPID persistent worker runs, so the tile
    // body sees an identical ThreadLayout on both sides of the comparison.
    const dim3 block((unsigned)WORKER_BLOCK_X, (unsigned)WORKER_BLOCK_Y);
    const uint32_t smem = std::max(smem_request, gemm_chain::kSmemBytes);
    if (smem > 48u * 1024u) {
        for (const void* fn : {(const void*)GemmNaturalKernel,
                               (const void*)GemmStrideKernel,
                               (const void*)GemmChainFusedKernel}) {
            CU_OK(cudaFuncSetAttribute(
                fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        }
    }
    std::printf("baseline smem: %u B requested (%u B used)\n", smem,
                gemm_chain::kSmemBytes);

    std::vector<float> ref(act_elems);
    std::vector<float> got(act_elems);

    auto chain_buffers = [&](uint32_t s) {
        const float* in = (s == 0u) ? dX : (((s - 1u) & 1u) ? dS1 : dS0);
        float* out = (s & 1u) ? dS1 : dS0;
        return std::make_pair(in, out);
    };

    // ---- L1 / L2 / L3 ----------------------------------------------------
    if (run_baseline) {
        for (uint32_t stages : stage_counts) {
            // L1 — natural grid, one sync per GEMM.
            auto l1 = [&]() {
                for (uint32_t s = 0u; s < stages; s++) {
                    auto io = chain_buffers(s);
                    GemmNaturalKernel<<<dim3(col_tiles, row_tiles), block, smem>>>(
                        io.first, dW[s & 3u], io.second, M, N, K);
                    CU_OK(cudaDeviceSynchronize());
                }
            };
            l1();
            CU_OK(cudaGetLastError());
            std::vector<double> t;
            for (uint32_t r = 0u; r < reps; r++) {
                const double t0 = NowMs();
                l1();
                t.push_back(NowMs() - t0);
            }
            Record("L1 launch", stages, Median(t), M, N, K);
            if (stages == 4u) {
                CU_OK(cudaMemcpy(ref.data(), chain_buffers(stages - 1u).second,
                                 act_elems * sizeof(float), cudaMemcpyDeviceToHost));
            }

            // L2 — persistent-shaped grid, one sync per GEMM.
            auto l2 = [&]() {
                for (uint32_t s = 0u; s < stages; s++) {
                    auto io = chain_buffers(s);
                    GemmStrideKernel<<<grid_ctas, block, smem>>>(
                        io.first, dW[s & 3u], io.second, M, N, K, row_tiles,
                        col_tiles);
                    CU_OK(cudaDeviceSynchronize());
                }
            };
            l2();
            CU_OK(cudaGetLastError());
            t.clear();
            for (uint32_t r = 0u; r < reps; r++) {
                const double t0 = NowMs();
                l2();
                t.push_back(NowMs() - t0);
            }
            Record("L2 stride", stages, Median(t), M, N, K);
            if (stages == 4u) {
                CU_OK(cudaMemcpy(got.data(), chain_buffers(stages - 1u).second,
                                 act_elems * sizeof(float), cudaMemcpyDeviceToHost));
                const Diff d = Compare(got, ref);
                std::printf("check L2 vs L1 : rel_rms=%.3e max|e|=%.3e exact=%llu/%llu\n",
                            d.rel_rms, d.max_abs,
                            (unsigned long long)d.exact, (unsigned long long)d.total);
            }

            // L2i — same 80 GEMM CTAs, tile reached through a function pointer.
            if (run_indirect) {
                InstallTileFn<<<1, 1>>>();
                CU_OK(cudaDeviceSynchronize());
                auto l2i = [&]() {
                    for (uint32_t st = 0u; st < stages; st++) {
                        auto io = chain_buffers(st);
                        GemmStrideIndirectKernel<<<grid_ctas, block, smem>>>(
                            io.first, dW[st & 3u], io.second, M, N, K, row_tiles,
                            col_tiles);
                        CU_OK(cudaDeviceSynchronize());
                    }
                };
                l2i();
                CU_OK(cudaGetLastError());
                t.clear();
                for (uint32_t r = 0u; r < reps; r++) {
                    const double t0 = NowMs();
                    l2i();
                    t.push_back(NowMs() - t0);
                }
                Record("L2i indirect", stages, Median(t), M, N, K);
                if (stages == 4u) {
                    CU_OK(cudaMemcpy(got.data(), chain_buffers(stages - 1u).second,
                                     act_elems * sizeof(float), cudaMemcpyDeviceToHost));
                    const Diff d = Compare(got, ref);
                    std::printf("check L2i vs L1: rel_rms=%.3e max|e|=%.3e exact=%llu/%llu\n",
                                d.rel_rms, d.max_abs,
                                (unsigned long long)d.exact, (unsigned long long)d.total);
                }
            }

            // L2d — same 80 GEMM CTAs, plus TAPID's polling daemon CTAs.
            if (n_daemons > 0u) {
                auto l2d = [&]() {
                    for (uint32_t st = 0u; st < stages; st++) {
                        auto io = chain_buffers(st);
                        CU_OK(cudaMemset(dDone, 0, sizeof(unsigned int)));
                        GemmStrideDaemonKernel<false><<<grid_ctas + n_daemons, block, smem>>>(
                            io.first, dW[st & 3u], io.second, M, N, K, row_tiles,
                            col_tiles, grid_ctas, dDone);
                        CU_OK(cudaDeviceSynchronize());
                    }
                };
                l2d();
                CU_OK(cudaGetLastError());
                t.clear();
                for (uint32_t r = 0u; r < reps; r++) {
                    const double t0 = NowMs();
                    l2d();
                    t.push_back(NowMs() - t0);
                }
                Record("L2d daemon", stages, Median(t), M, N, K);
            }

            // L2x — indirect body AND the polling daemons: every structural
            // difference from TAPID's launch except the scheduler itself.
            if (run_indirect && n_daemons > 0u) {
                InstallTileFn<<<1, 1>>>();
                CU_OK(cudaDeviceSynchronize());
                auto l2x = [&]() {
                    for (uint32_t st = 0u; st < stages; st++) {
                        auto io = chain_buffers(st);
                        CU_OK(cudaMemset(dDone, 0, sizeof(unsigned int)));
                        GemmStrideDaemonKernel<true><<<grid_ctas + n_daemons, block, smem>>>(
                            io.first, dW[st & 3u], io.second, M, N, K, row_tiles,
                            col_tiles, grid_ctas, dDone);
                        CU_OK(cudaDeviceSynchronize());
                    }
                };
                l2x();
                CU_OK(cudaGetLastError());
                t.clear();
                for (uint32_t r = 0u; r < reps; r++) {
                    const double t0 = NowMs();
                    l2x();
                    t.push_back(NowMs() - t0);
                }
                Record("L2x both", stages, Median(t), M, N, K);
            }

            // L3 — one launch, grid barrier between GEMMs.
            void* args[] = {(void*)&dX, (void*)&dWtab, (void*)&dS0, (void*)&dS1,
                            (void*)&M, (void*)&N, (void*)&K, (void*)&stages,
                            (void*)&row_tiles, (void*)&col_tiles};
            int max_blocks = 0;
            CU_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &max_blocks, (const void*)GemmChainFusedKernel,
                (int)gemm_chain::kThreads, smem));
            const uint32_t coop_cap =
                (uint32_t)max_blocks * (uint32_t)prop.multiProcessorCount;
            if (coop_cap < grid_ctas) {
                std::printf("L3 skipped: only %u co-resident CTAs, need %u\n",
                            coop_cap, grid_ctas);
            } else {
                auto l3 = [&]() {
                    CU_OK(cudaLaunchCooperativeKernel(
                        (const void*)GemmChainFusedKernel, dim3(grid_ctas),
                        block, args, smem, 0));
                    CU_OK(cudaDeviceSynchronize());
                };
                l3();
                CU_OK(cudaGetLastError());
                t.clear();
                for (uint32_t r = 0u; r < reps; r++) {
                    const double t0 = NowMs();
                    l3();
                    t.push_back(NowMs() - t0);
                }
                Record("L3 fused", stages, Median(t), M, N, K);
                if (stages == 4u) {
                    CU_OK(cudaMemcpy(got.data(),
                                     ((stages - 1u) & 1u) ? dS1 : dS0,
                                     act_elems * sizeof(float),
                                     cudaMemcpyDeviceToHost));
                    const Diff d = Compare(got, ref);
                    std::printf("check L3 vs L1 : rel_rms=%.3e max|e|=%.3e exact=%llu/%llu\n",
                                d.rel_rms, d.max_abs,
                                (unsigned long long)d.exact,
                                (unsigned long long)d.total);
                }
            }
        }

        // How much of the L2 penalty is simply "fewer CTAs than SMs"? Sweep the
        // grid width with everything else identical. 4 chained GEMMs throughout.
        if (cta_sweep) {
            const uint32_t all_tiles = row_tiles * col_tiles;
            const uint32_t sms = (uint32_t)prop.multiProcessorCount;
            std::vector<uint32_t> widths{
                32u, 64u, kDefaultGridCtas, 96u, sms, 2u * sms, 4u * sms,
                all_tiles};
            std::sort(widths.begin(), widths.end());
            widths.erase(std::unique(widths.begin(), widths.end()), widths.end());
            std::printf("\nCTA-width sweep (L2 shape, 4 chained GEMMs)\n");
            std::printf("%8s %12s %10s\n", "CTAs", "median ms", "TFLOP/s");
            for (uint32_t w : widths) {
                if (w == 0u || w > all_tiles) continue;
                auto run = [&]() {
                    for (uint32_t st = 0u; st < 4u; st++) {
                        auto io = chain_buffers(st);
                        GemmStrideKernel<<<w, block, smem>>>(
                            io.first, dW[st & 3u], io.second, M, N, K,
                            row_tiles, col_tiles);
                        CU_OK(cudaDeviceSynchronize());
                    }
                };
                run();
                CU_OK(cudaGetLastError());
                std::vector<double> t;
                for (uint32_t r = 0u; r < reps; r++) {
                    const double t0 = NowMs();
                    run();
                    t.push_back(NowMs() - t0);
                }
                const double ms = Median(t);
                std::printf("%8u %12.3f %10.2f\n", w, ms,
                            2.0 * (double)M * N * K * 4.0 / (ms * 1e-3) / 1e12);
            }
            std::printf("\n");
        }

        // Pure copy cost, so the TAPID wall clock can be read net of it.
        {
            std::vector<double> t;
            for (uint32_t r = 0u; r < reps + 1u; r++) {
                const double t0 = NowMs();
                CU_OK(cudaMemcpy(dS0, hX.data(), act_elems * sizeof(float),
                                 cudaMemcpyHostToDevice));
                CU_OK(cudaMemcpy(got.data(), dS0, act_elems * sizeof(float),
                                 cudaMemcpyDeviceToHost));
                if (r > 0u) t.push_back(NowMs() - t0);
            }
            std::printf("pageable H2D+D2H of one %ux%u activation: %.2f ms\n",
                        M, N, Median(t));
        }
    }

    // ---- L4: TAPID -------------------------------------------------------
    if (run_tapid) {
        static HostScheduler scheduler;
        const int gpu_ids[1] = {gpu};
        if (!scheduler.Initialize(gpu_ids, 1u, /*synthetic_experts=*/false)) {
            std::printf("[FAIL] HostScheduler::Initialize\n");
            return 1;
        }
        scheduler.LaunchAll();
        std::this_thread::sleep_for(std::chrono::milliseconds(300));

        auto bundle = MakeTapidWeights(hW, K);
        const tapid::HostWeightPoolDesc desc{bundle->tensors.data(),
                                             (uint32_t)bundle->tensors.size(), 1ull};
        std::string err;
        if (!scheduler.BindDenseWeightsFromHost(0, desc,
                                                std::chrono::milliseconds(120000),
                                                &err)) {
            std::printf("[FAIL] BindDenseWeightsFromHost: %s\n", err.c_str());
            return 1;
        }

        uint64_t req = 1u;
        for (uint32_t stages : stage_counts) {
            const HostCommandResult r = scheduler.set_program(
                BuildOneStepProgram(gemm_chain::NodeFor(stages, K)),
                std::chrono::milliseconds(30000));
            if (r != HostCommandResult::Ok) {
                std::printf("[FAIL] set_program rejected the %u-stage chain "
                            "(result %u)\n", stages, (uint32_t)r);
                return 1;
            }
            std::vector<double> t, t_submit;
            for (uint32_t rep = 0u; rep < reps + 1u; rep++) {
#ifdef TAPID_TEST_CORE_PROFILE
                if (rep == reps) scheduler.ResetAgentCoreProfile(0, CoreProfileMode::Aggregate);
#endif
                const double t0 = NowMs();
                scheduler.SubmitToken(req, hX.data(), act_elems, M, N, 1u);
                // SubmitToken is where the host API copies the caller's buffer
                // into its own queue entry, so it is worth its own number.
                const double t_sub = NowMs() - t0;
                TensorResult out =
                    scheduler.FetchResult(req, std::chrono::milliseconds(600000));
                const double dt = NowMs() - t0;
                req++;
                if (out.size() != act_elems) {
                    std::printf("[FAIL] %u-stage chain returned %zu elements\n",
                                stages, out.size());
                    return 1;
                }
                if (rep > 0u) { t.push_back(dt); t_submit.push_back(t_sub); }
#ifdef TAPID_TEST_CORE_PROFILE
                if (rep == reps) DumpCoreProfile(scheduler, stages);
#endif
                if (rep == 0u && stages == 4u) {
                    std::vector<float> tap(out.data(), out.data() + out.size());
                    const Diff d = Compare(tap, ref);
                    std::printf("check L4 vs L1 : rel_rms=%.3e max|e|=%.3e exact=%llu/%llu\n",
                                d.rel_rms, d.max_abs,
                                (unsigned long long)d.exact,
                                (unsigned long long)d.total);
                }
            }
            Record("L4 tapid", stages, Median(t), M, N, K);
            std::printf("  L4 %u stages: submit %.2f ms of %.2f ms total\n",
                        stages, Median(t_submit), Median(t));
        }
        scheduler.Shutdown();
    }

    // ---- report ----------------------------------------------------------
    std::printf("\n%-11s %7s %12s %10s\n", "rung", "stages", "median ms", "TFLOP/s");
    for (const Row& r : g_rows) {
        std::printf("%-11s %7u %12.3f %10.2f\n", r.rung, r.stages, r.ms, r.tflops);
    }
    std::printf("\nlinear fit  ms = intercept + slope * n_gemms\n");
    std::printf("%-11s %14s %14s\n", "rung", "intercept ms", "per-GEMM ms");
    for (const char* rung : {"L1 launch", "L2 stride", "L2i indirect",
                             "L2d daemon", "L2x both", "L3 fused", "L4 tapid"}) {
        double a = 0.0, b = 0.0;
        FitLine(rung, &a, &b);
        if (a == 0.0 && b == 0.0) continue;
        std::printf("%-11s %14.3f %14.3f\n", rung, a, b);
    }

    // Steady-state: 4 GEMMs with all fixed per-batch cost differenced out.
    double l1_ss = 0.0;
    const bool have_l1 = SteadyState("L1 launch", 4u, &l1_ss);
    std::printf("\nsteady state T(8)-T(4): 4 chained GEMMs, fixed cost removed\n");
    std::printf("%-12s %12s %10s %10s\n", "rung", "ms", "TFLOP/s", "vs L1");
    for (const char* rung : {"L1 launch", "L2 stride", "L2i indirect",
                             "L2d daemon", "L2x both", "L3 fused", "L4 tapid"}) {
        double ss = 0.0;
        if (!SteadyState(rung, 4u, &ss) || ss <= 0.0) continue;
        const double flop = 2.0 * (double)M * N * K * 4.0;
        std::printf("%-12s %12.3f %10.2f %9.2fx\n", rung, ss,
                    flop / (ss * 1e-3) / 1e12,
                    (have_l1 && l1_ss > 0.0) ? ss / l1_ss : 0.0);
    }
    return 0;
}
