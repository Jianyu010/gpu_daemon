// ====================================================================
// gemv_chain_bench -- a fully controlled orchestration experiment, GEMV
// variant of the GEMM run on this branch.
//
//   y = ((((x . A) . B) . C) . D)   four square FP32 8192-wide GEMVs,
//                                    ONE row, FULL barrier between every pair
//
// This is the decode regime: 2*K*N = 134 MFLOP against a 256 MiB weight
// read, i.e. arithmetic intensity ~0.5 FLOP/byte, purely bandwidth-bound.
// The work per layer drops from ~25.8 ms (the GEMM run) to sub-millisecond.
// TAPID's per-stage overhead was ~48 ms/stage at 8192 rows in the GEMM run;
// the headline question for decode is whether that overhead stays ~constant
// in absolute terms when the work per stage collapses by ~100x.
//
// Written activation-on-the-left (TAPID's DataBlock layout): a [1, cols]
// activation times a K-major [K, N] weight.
//
// The rungs call the SAME arithmetic (include/kernels/gemv_chain_tile.cuh)
// over the SAME column-tile decomposition, except L0 which is a separate
// split-K reference -- the roofline TAPID's rect completion ABI cannot
// express. Only the orchestration differs:
//
//   rung        launches   grid width   inter-GEMV barrier      tile index from
//   L0 split-K  2*n        K_blocks*Cb  kernel boundary         (kb,cb) + atomics
//   L1 launch   n          all tiles    kernel boundary         blockIdx
//   L2 stride   n          grid_ctas    kernel boundary         blockIdx + stride
//   L3 fused    1          grid_ctas    cg::grid_group::sync()  blockIdx + stride
//   L4 tapid    0 (resident) workers   graph dependency edge   atomic fetch_add
//
//   L0 is NOT bit-identical to L1-L4 (split-K reduces in a different order);
//   it is the roofline, reported as a structural ceiling, not a controlled
//   rung. The gap L1 - L0 is itself a finding: the structural cost of the
//   rect completion ABI (one producer per output tile, no split-K).
//   L2 - L1 isolates grid width alone. L3 - L2 isolates the barrier (L3 is
//   the rung shaped like TAPID). L4 - L3 is everything else TAPID does.
//
// Side rungs L2i / L2d / L2x add TAPID's indirect WorkerOP dispatch and its
// polling daemon CTAs to L2, so those costs can be charged separately.
//
// Every rung (except L0) is measured at 1, 2, 4 and 8 chained GEMVs, so a
// linear fit separates fixed per-batch cost (intercept) from per-GEMV cost
// (slope). At rows=1 the ~294 ms host-API term of the GEMM run collapses to
// ~nothing (32 KB activation, not 256 MiB), which isolates the per-stage
// cost cleanly.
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
#include "kernels/gemv_chain_tile.cuh"
#include "tapid/pipeline.cuh"
#include "tapid/registry.cuh"
#include "tapid/weights.cuh"

#ifdef TAPID_TEST_CORE_PROFILE
#include "core_profile.cuh"
#endif

#include "gemv_chain_ids.cuh"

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

// GEMV: one row. The column tile width tracks COL_DIM_PER_BLOCK so the
// standalone decomposition matches TAPID's Standard2D plan exactly (job count
// = N / COL_DIM_PER_BLOCK). The row tile is nominal; rows=1 clamps row_end=1.
constexpr uint32_t kTileRows = 1u;
constexpr uint32_t kTileCols = (uint32_t)COL_DIM_PER_BLOCK;
constexpr uint32_t kDefaultGridCtas = (uint32_t)N_WORKERS_PER_DEVICE;
// The GEMV body uses no shared memory. The standalone kernels reserve the
// carrier's WORKER_OP_MAX_SMEM_BYTES carve-out anyway so the L1/L2/L3
// baseline has the same L1/shared partition as the L4 megakernel -- the GEMM
// run found this was worth 0.05% (§4.3 of the GEMM writeup), i.e. hygiene.
constexpr uint32_t kCarrierSmemBytes = 40960u;   // == WORKER_OP_MAX_SMEM_BYTES

__device__ __forceinline__ gemv_chain::TileArgs MakeTile(
    const float* X, const float* W, float* Y, uint32_t /*M*/, uint32_t N,
    uint32_t K, uint32_t /*row_tile*/, uint32_t col_tile)
{
    gemv_chain::TileArgs a{};
    a.X = X; a.W = W; a.Y = Y;
    a.ldx = N; a.ldw = N; a.ldy = N;
    a.K = K;
    a.row_beg = 0u;            // GEMV: the single row
    a.row_end = 1u;
    a.col_beg = col_tile * kTileCols;
    a.col_end = (a.col_beg + kTileCols < N) ? (a.col_beg + kTileCols) : N;
    return a;
}

// ---- L0: split-K reference (the roofline) --------------------------------
// Two kernels: a partial-sum kernel that partitions K across blocks (the
// decomposition TAPID's rect completion ABI cannot express), and a reduction
// kernel that sums the K-block partials per output column. Each stage of the
// chain runs partial -> reduce -> next stage reads the reduced output.
//
// L0 is NOT bit-identical to L1-L4: K is partitioned across blocks and the
// partials are summed in K-block order, a different accumulation order. It
// is the "what the hardware can do" ceiling, reported separately.

// L0 column tile is its own: 256 columns, one per thread (all 256 threads
// active). This is the optimized GEMV decomposition -- split-K *plus* a
// thread-friendly column tile -- and is the point of the comparison: TAPID
// cannot express either half.
constexpr uint32_t kL0ColTile = 256u;

__global__ __launch_bounds__(gemv_chain::kThreads)
void GemvSplitKPartialKernel(const float* X, const float* W, float* partial,
                             uint32_t N, uint32_t K, uint32_t k_blocks)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t kb  = blockIdx.x;          // K-block index
    const uint32_t cb  = blockIdx.y;          // column-block index
    const uint32_t col_beg = cb * kL0ColTile;
    const uint32_t col_end = (col_beg + kL0ColTile < N) ? (col_beg + kL0ColTile) : N;
    const uint32_t k_per_block = (K + k_blocks - 1u) / k_blocks;
    const uint32_t k_beg = kb * k_per_block;
    const uint32_t k_end = (k_beg + k_per_block < K) ? (k_beg + k_per_block) : K;
    // partial is laid out [k_blocks][N] row-major.
    float* const out = partial + (uint64_t)kb * N;
    for (uint32_t c = col_beg + tid; c < col_end; c += gemv_chain::kThreads) {
        float acc = 0.0f;
        const float* wcol = W + (uint64_t)c;
        #pragma unroll 8
        for (uint32_t k = k_beg; k < k_end; ++k) {
            acc += X[k] * wcol[(uint64_t)k * N];
        }
        out[c] = acc;
    }
}

__global__ __launch_bounds__(gemv_chain::kThreads)
void GemvSplitKReduceKernel(const float* partial, float* Y, uint32_t N,
                             uint32_t k_blocks)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t cb  = blockIdx.x;
    const uint32_t col_beg = cb * kL0ColTile;
    const uint32_t col_end = (col_beg + kL0ColTile < N) ? (col_beg + kL0ColTile) : N;
    for (uint32_t c = col_beg + tid; c < col_end; c += gemv_chain::kThreads) {
        float acc = 0.0f;
        for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
            acc += partial[(uint64_t)kb * N + c];
        }
        Y[c] = acc;
    }
}

// ---- L1: natural grid, one CTA per output tile ---------------------------
__global__ __launch_bounds__(gemv_chain::kThreads)
void GemvNaturalKernel(const float* X, const float* W, float* Y,
                       uint32_t M, uint32_t N, uint32_t K)
{
    extern __shared__ float smem[];
    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    const gemv_chain::TileArgs a =
        MakeTile(X, W, Y, M, N, K, 0u, blockIdx.x);
    gemv_chain::Tile(a, smem, tid);
}

// ---- L2: narrow grid, grid-stride over tiles -----------------------------
__global__ __launch_bounds__(gemv_chain::kThreads)
void GemvStrideKernel(const float* X, const float* W, float* Y,
                      uint32_t M, uint32_t N, uint32_t K,
                      uint32_t /*row_tiles*/, uint32_t col_tiles)
{
    extern __shared__ float smem[];
    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (uint32_t t = blockIdx.x; t < col_tiles; t += gridDim.x) {
        const gemv_chain::TileArgs a = MakeTile(X, W, Y, M, N, K, 0u, t);
        gemv_chain::Tile(a, smem, tid);
    }
}

// ---- L2i: L2 through an indirect device function pointer ----------------
using TileFn = void (*)(const gemv_chain::TileArgs&, float*, uint32_t);

__device__ void TileThroughPointer(const gemv_chain::TileArgs& a, float* smem,
                                   uint32_t tid)
{
    gemv_chain::Tile(a, smem, tid);
}

__device__ TileFn g_tile_fn = nullptr;

__global__ void InstallTileFn() { g_tile_fn = TileThroughPointer; }

__global__ __launch_bounds__(gemv_chain::kThreads)
void GemvStrideIndirectKernel(const float* X, const float* W, float* Y,
                              uint32_t M, uint32_t N, uint32_t K,
                              uint32_t /*row_tiles*/, uint32_t col_tiles)
{
    extern __shared__ float smem[];
    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (uint32_t t = blockIdx.x; t < col_tiles; t += gridDim.x) {
        const gemv_chain::TileArgs a = MakeTile(X, W, Y, M, N, K, 0u, t);
        g_tile_fn(a, smem, tid);
    }
}

// ---- L2d: L2 plus daemon impostors -------------------------------------
template <bool kIndirect>
__global__ __launch_bounds__(gemv_chain::kThreads)
void GemvStrideDaemonKernel(const float* X, const float* W, float* Y,
                             uint32_t M, uint32_t N, uint32_t K,
                             uint32_t /*row_tiles*/, uint32_t col_tiles,
                             uint32_t n_workers, unsigned int* done)
{
    if (blockIdx.x >= n_workers) {
        if (threadIdx.x == 0u && threadIdx.y == 0u) {
            while (atomicAdd(done, 0u) < n_workers) { /* no backoff */ }
        }
        return;
    }
    extern __shared__ float smem[];
    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (uint32_t t = blockIdx.x; t < col_tiles; t += n_workers) {
        const gemv_chain::TileArgs a = MakeTile(X, W, Y, M, N, K, 0u, t);
        if (kIndirect) g_tile_fn(a, smem, tid);
        else gemv_chain::Tile(a, smem, tid);
    }
    __syncthreads();
    if (tid == 0u) atomicAdd(done, 1u);
}

// ---- L3: ONE launch for the whole chain, grid barrier between GEMVs -------
__global__ __launch_bounds__(gemv_chain::kThreads)
void GemvChainFusedKernel(const float* X, const float* const* W, float* s0,
                          float* s1, uint32_t M, uint32_t N, uint32_t K,
                          uint32_t n_stages, uint32_t /*row_tiles*/,
                          uint32_t col_tiles)
{
    extern __shared__ float smem[];
    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    cg::grid_group grid = cg::this_grid();

    for (uint32_t s = 0u; s < n_stages; s++) {
        const float* in = (s == 0u) ? X : (((s - 1u) & 1u) ? s1 : s0);
        float* out = (s & 1u) ? s1 : s0;
        for (uint32_t t = blockIdx.x; t < col_tiles; t += gridDim.x) {
            const gemv_chain::TileArgs a = MakeTile(in, W[s & 3u], out, M, N, K, 0u, t);
            gemv_chain::Tile(a, smem, tid);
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
    double gbs;     // weight-read bandwidth achieved (GB/s), the decode metric
};

std::vector<Row> g_rows;

void Record(const char* rung, uint32_t stages, double ms, uint32_t M,
            uint32_t N, uint32_t K)
{
    const double flop = 2.0 * (double)M * N * K * stages;
    // Decode bandwidth: bytes of weight read = K*N*4 per stage (each weight
    // element read once per stage in the steady state; the activation is
    // negligible at rows=1). This is the roofline metric for a GEMV.
    const double wbytes = (double)K * N * sizeof(float) * stages;
    g_rows.push_back(Row{rung, stages, ms, flop / (ms * 1e-3) / 1e12,
                        wbytes / (ms * 1e-3) / 1e9});
}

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
        t.binding.ref.role = gemv_chain::kRoles[i];
        t.binding.ref.expert_id = WEIGHT_EXPERT_NONE;
        TensorDesc& td = t.binding.desc;
        td.dtype = DType::F32;
        td.shape.rank = 2u;
        td.shape.dim[0] = K;
        td.shape.dim[1] = gemv_chain::kN;
        td.stride.dim[0] = gemv_chain::kN;
        td.stride.dim[1] = 1u;
        td.nbytes = (uint64_t)b->values[i].size() * sizeof(float);
    }
    return b;
}

}  // namespace


#ifdef TAPID_TEST_CORE_PROFILE
void DumpCoreProfile(HostScheduler& s, uint32_t stages)
{
    static CoreProfile p;   // ~MBs; keep it off the stack
    s.ReadAgentCoreProfile(0, p);

    const uint32_t op = (uint32_t)gemv_chain::kGemvChainOp;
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
    uint32_t M = 1u;                          // GEMV: one row
    uint32_t reps = 3u;
    uint32_t grid_ctas = kDefaultGridCtas;
    uint32_t K = gemv_chain::kKFull;
    uint32_t smem_request = kCarrierSmemBytes;
    uint32_t n_daemons = 0u;
    uint32_t l0_k_blocks = 32u;               // L0 split-K block count
    bool run_indirect = false;
    bool run_l0 = true;
    bool run_tapid = true;
    bool run_baseline = true;
    std::vector<uint32_t> stage_counts{1u, 2u, 4u, 8u};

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
        if (arg == "--l0-k-blocks" && a + 1 < argc) { l0_k_blocks = (uint32_t)std::atoi(argv[++a]); continue; }
        if (arg == "--no-l0") { run_l0 = false; continue; }
        if (arg == "--no-tapid") { run_tapid = false; continue; }
        if (arg == "--no-baseline") { run_baseline = false; continue; }
        std::printf("usage: gemv_chain_bench [--gpu N] [--rows M] [--reps R] "
                    "[--stages 1,2,4,8] [--k K] [--ctas N] [--smem BYTES] "
                    "[--daemons N] [--indirect] [--l0-k-blocks N] "
                    "[--no-l0] [--no-tapid] [--no-baseline]\n");
        return 2;
    }

    const uint32_t N = gemv_chain::kN;
    if (M > (uint32_t)N_ROWS_BUFFER || N > (uint32_t)TOKEN_COL_CAP) {
        std::printf("rows %u / cols %u exceed the carrier (N_ROWS_BUFFER=%u, "
                    "TOKEN_COL_CAP=%u)\n", M, N, (uint32_t)N_ROWS_BUFFER,
                    (uint32_t)TOKEN_COL_CAP);
        return 2;
    }

    if (run_tapid) {
        for (uint32_t st : stage_counts) {
            if ((uint32_t)gemv_chain::NodeFor(st, K) >= (uint32_t)MAX_BLOCK_CLASS) {
                std::printf("no SOP registered for %u stages at K=%u "
                            "(K != %u is registered at 4 stages only, "
                            "K in {2048,1024,512})\n",
                            st, K, gemv_chain::kKFull);
                return 2;
            }
        }
    }

    CU_OK(cudaSetDevice(gpu));
    cudaDeviceProp prop{};
    CU_OK(cudaGetDeviceProperties(&prop, gpu));
    const uint32_t col_tiles = (N + kTileCols - 1u) / kTileCols;
    std::printf("=== gemv_chain_bench ===\n");
    std::printf("device      : %s, %d SMs, sm_%d%d\n", prop.name,
                prop.multiProcessorCount, prop.major, prop.minor);
    std::printf("problem     : M=%u N=%u K=%u fp32 (carrier width %u), chained %s GEMVs\n",
                M, N, K, N,
                [&] { std::string s; for (uint32_t c : stage_counts) s += std::to_string(c) + " "; return s; }().c_str());
    std::printf("tile        : %ux%u per CTA, %u threads, no smem used (carved %u B)\n",
                kTileRows, kTileCols, gemv_chain::kThreads, smem_request);
    std::printf("col tiles   : %u (job count per stage = %u at COL_DIM_PER_BLOCK=%u)\n",
                col_tiles, col_tiles, kTileCols);
    std::printf("L2/L3 grid  : %u CTAs (N_WORKERS_PER_DEVICE=%u, device has %d SMs)\n",
                grid_ctas, kDefaultGridCtas, prop.multiProcessorCount);

    const size_t act_elems = (size_t)M * N;          // 8192 floats = 32 KiB
    const size_t w_elems   = (size_t)K * N;          // 67 M floats = 256 MiB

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
    // L0 split-K partial buffer: [l0_k_blocks][N].
    float* dPartial = nullptr;
    CU_OK(cudaMalloc(&dPartial, (size_t)l0_k_blocks * N * sizeof(float)));

    const dim3 block((unsigned)WORKER_BLOCK_X, (unsigned)WORKER_BLOCK_Y);
    const uint32_t smem = std::max(smem_request, kCarrierSmemBytes);
    if (smem > 48u * 1024u) {
        for (const void* fn : {(const void*)GemvNaturalKernel,
                               (const void*)GemvStrideKernel,
                               (const void*)GemvChainFusedKernel}) {
            CU_OK(cudaFuncSetAttribute(
                fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        }
    }
    std::printf("baseline smem: %u B requested (carrier carve-out %u B)\n",
                smem, kCarrierSmemBytes);

    std::vector<float> ref(act_elems);
    std::vector<float> got(act_elems);

    auto chain_buffers = [&](uint32_t s) {
        const float* in = (s == 0u) ? dX : (((s - 1u) & 1u) ? dS1 : dS0);
        float* out = (s & 1u) ? dS1 : dS0;
        return std::make_pair(in, out);
    };

    // ---- L0: split-K reference (per stage: partial -> reduce) -----------
    if (run_l0 && run_baseline) {
        for (uint32_t stages : stage_counts) {
            const uint32_t l0_col_blocks = (N + kL0ColTile - 1u) / kL0ColTile;
            auto l0 = [&]() {
                for (uint32_t s = 0u; s < stages; s++) {
                    auto io = chain_buffers(s);
                    GemvSplitKPartialKernel<<<dim3(l0_k_blocks, l0_col_blocks),
                            gemv_chain::kThreads>>>(
                        io.first, dW[s & 3u], dPartial, N, K, l0_k_blocks);
                    GemvSplitKReduceKernel<<<l0_col_blocks, gemv_chain::kThreads>>>(
                        dPartial, io.second, N, l0_k_blocks);
                    CU_OK(cudaDeviceSynchronize());
                }
            };
            l0();
            CU_OK(cudaGetLastError());
            std::vector<double> t;
            for (uint32_t r = 0u; r < reps; r++) {
                const double t0 = NowMs();
                l0();
                t.push_back(NowMs() - t0);
            }
            Record("L0 split-K", stages, Median(t), M, N, K);
        }
        // L0 is NOT bit-identical to L1 (different K reduction order). Report
        // the gap separately as the structural cost of the rect ABI.
    }

    // ---- L1 / L2 / L3 ----------------------------------------------------
    if (run_baseline) {
        for (uint32_t stages : stage_counts) {
            // L1 -- natural grid, one sync per GEMV.
            auto l1 = [&]() {
                for (uint32_t s = 0u; s < stages; s++) {
                    auto io = chain_buffers(s);
                    GemvNaturalKernel<<<dim3(col_tiles), block, smem>>>(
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

            // L2 -- persistent-shaped grid, one sync per GEMV.
            auto l2 = [&]() {
                for (uint32_t s = 0u; s < stages; s++) {
                    auto io = chain_buffers(s);
                    GemvStrideKernel<<<grid_ctas, block, smem>>>(
                        io.first, dW[s & 3u], io.second, M, N, K, 1u, col_tiles);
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

            // L2i -- same CTAs, tile reached through a function pointer.
            if (run_indirect) {
                InstallTileFn<<<1, 1>>>();
                CU_OK(cudaDeviceSynchronize());
                auto l2i = [&]() {
                    for (uint32_t st = 0u; st < stages; st++) {
                        auto io = chain_buffers(st);
                        GemvStrideIndirectKernel<<<grid_ctas, block, smem>>>(
                            io.first, dW[st & 3u], io.second, M, N, K, 1u, col_tiles);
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

            // L2d -- same CTAs, plus TAPID's polling daemon CTAs.
            if (n_daemons > 0u) {
                auto l2d = [&]() {
                    for (uint32_t st = 0u; st < stages; st++) {
                        auto io = chain_buffers(st);
                        CU_OK(cudaMemset(dDone, 0, sizeof(unsigned int)));
                        GemvStrideDaemonKernel<false><<<grid_ctas + n_daemons, block, smem>>>(
                            io.first, dW[st & 3u], io.second, M, N, K, 1u, col_tiles,
                            grid_ctas, dDone);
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

            // L2x -- indirect body AND the polling daemons.
            if (run_indirect && n_daemons > 0u) {
                InstallTileFn<<<1, 1>>>();
                CU_OK(cudaDeviceSynchronize());
                auto l2x = [&]() {
                    for (uint32_t st = 0u; st < stages; st++) {
                        auto io = chain_buffers(st);
                        CU_OK(cudaMemset(dDone, 0, sizeof(unsigned int)));
                        GemvStrideDaemonKernel<true><<<grid_ctas + n_daemons, block, smem>>>(
                            io.first, dW[st & 3u], io.second, M, N, K, 1u, col_tiles,
                            grid_ctas, dDone);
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

            // L3 -- one launch, grid barrier between GEMVs.
            const uint32_t row_tiles = 1u;   // GEMV: a single row tile
            void* args[] = {(void*)&dX, (void*)&dWtab, (void*)&dS0, (void*)&dS1,
                            (void*)&M, (void*)&N, (void*)&K, (void*)&stages,
                            (void*)&row_tiles, (void*)&col_tiles};
            int max_blocks = 0;
            CU_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &max_blocks, (const void*)GemvChainFusedKernel,
                (int)gemv_chain::kThreads, smem));
            const uint32_t coop_cap =
                (uint32_t)max_blocks * (uint32_t)prop.multiProcessorCount;
            if (coop_cap < grid_ctas) {
                std::printf("L3 skipped: only %u co-resident CTAs, need %u\n",
                            coop_cap, grid_ctas);
            } else {
                auto l3 = [&]() {
                    CU_OK(cudaLaunchCooperativeKernel(
                        (const void*)GemvChainFusedKernel, dim3(grid_ctas),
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
                BuildOneStepProgram(gemv_chain::NodeFor(stages, K)),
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
    std::printf("\n%-11s %7s %12s %10s %10s\n", "rung", "stages", "median ms", "TFLOP/s", "GB/s");
    for (const Row& r : g_rows) {
        std::printf("%-11s %7u %12.3f %10.3f %10.1f\n", r.rung, r.stages, r.ms, r.tflops, r.gbs);
    }
    std::printf("\nlinear fit  ms = intercept + slope * n_gemvs\n");
    std::printf("%-11s %14s %14s\n", "rung", "intercept ms", "per-GEMV ms");
    for (const char* rung : {"L0 split-K", "L1 launch", "L2 stride", "L2i indirect",
                             "L2d daemon", "L2x both", "L3 fused", "L4 tapid"}) {
        double a = 0.0, b = 0.0;
        FitLine(rung, &a, &b);
        if (a == 0.0 && b == 0.0) continue;
        std::printf("%-11s %14.3f %14.3f\n", rung, a, b);
    }

    double l1_ss = 0.0, l0_ss = 0.0;
    const bool have_l1 = SteadyState("L1 launch", 4u, &l1_ss);
    const bool have_l0 = SteadyState("L0 split-K", 4u, &l0_ss);
    std::printf("\nsteady state T(8)-T(4): 4 chained GEMVs, fixed cost removed\n");
    std::printf("%-12s %12s %10s %10s %9s\n", "rung", "ms", "GB/s", "vs L1", "vs L0");
    for (const char* rung : {"L0 split-K", "L1 launch", "L2 stride", "L2i indirect",
                             "L2d daemon", "L2x both", "L3 fused", "L4 tapid"}) {
        double ss = 0.0;
        if (!SteadyState(rung, 4u, &ss) || ss <= 0.0) continue;
        const double wbytes = (double)K * N * sizeof(float) * 4.0;
        std::printf("%-12s %12.3f %10.1f %9.2fx %9.2fx\n", rung, ss,
                    wbytes / (ss * 1e-3) / 1e9,
                    (have_l1 && l1_ss > 0.0) ? ss / l1_ss : 0.0,
                    (have_l0 && l0_ss > 0.0) ? ss / l0_ss : 0.0);
    }
    return 0;
}
