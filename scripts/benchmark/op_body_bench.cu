// ====================================================================
// op_body_bench -- time the REGISTERED production WorkerOP bodies of the Qwen
// GEMM-shaped stages at any job rectangle, outside the scheduler.
//
// op_body_bench measures body *shapes* copied into one TU; this binary links
// the real bodies (models/workerop/qwen3_6_27b_dense, models/workerop/common) and calls them the way a
// worker does: through WorkerBodyFor(op), an indirect call on a TileCtx, from
// a W x 16x16 launch with the persistent worker's shared-memory reservation.
// So it answers "what does op X cost per job at rows R x cols C" with the
// production code path, including the indirect-call ABI.
//
// Shapes are Qwen3.6-27B, F32 activations and BF16 weights (the production
// pairing). Every activation block uses a TOKEN_COL_CAP row stride, like a
// DataBlock. Output is written; nothing is checked here -- correctness is the
// end-to-end A/B's job (rel_rms bit-identity).
//
// Build: make op-body-bench ARCH=sm_89   (links the flagless build/ objects).
// Compare a thin tree with a base tree by building it in both worktrees.
// ====================================================================

#include "models/workerop/common/op_ids.cuh"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/shared/auxiliary.cuh"
#include "core/device_side/worker/func_registry.cuh"
#include "models/workerop/common/expert_ffn.cuh"
#include "tapid/registry.cuh"
#include "tapid/worker_op.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "op_body_catalog.cuh"

#define CU_OK(call)                                                            \
    do {                                                                       \
        const cudaError_t _e = (call);                                         \
        if (_e != cudaSuccess) {                                               \
            std::printf("[cuda] %s:%d %s -> %s\n", __FILE__, __LINE__, #call,  \
                        cudaGetErrorString(_e));                               \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace obb {

using AU64 = cuda::atomic<uint64_t, cuda::thread_scope_device>;
constexpr uint32_t kBenchmarkVersion = 2u;
constexpr uint32_t kSmemBytes = (uint32_t)WORKER_OP_MAX_SMEM_BYTES;
constexpr uint32_t kStride = (uint32_t)TOKEN_COL_CAP;
constexpr uint32_t kWorkerBlockX = (uint32_t)WORKER_BLOCK_X;
constexpr uint32_t kWorkerBlockY = (uint32_t)WORKER_BLOCK_Y;   // = N_THREADS_PER_WORKER / 16
constexpr uint32_t kRngSeed = 20260914u;
constexpr uint32_t kTraceJobs = 64u;   // ws-thrcta T1: per-CTA first-job records

struct Plan {
    FuncType op;
    uint32_t R, K, N;
    uint32_t rpg, cpj, col_groups, jobs, W;
    uint32_t weight_stride;
    uint32_t param_metadata;
    uint8_t n_in, n_wt;
    const void* in[MAX_JOB_INPUTS];
    const void* wt[MAX_JOB_WEIGHTS];
    void* out;
    uint64_t startup_ns, warm_ns, window_ns;
    AU64* epoch;
    uint64_t* done;
    uint64_t* span_ns;
    uint32_t* failed;
    uint32_t* peak_ctas;
    // ws-thrcta T1 (measurement-only, gated by --trace): per-CTA %smid and
    // per-job start/end globaltimer records for the first kTraceJobs jobs of
    // each CTA, plus the first-job start time. default off (all null).
    uint32_t trace;
    uint32_t* smid;
    uint64_t* first_start;
    uint64_t* job_start;
    uint64_t* job_end;
    uint32_t* job_cnt;
};

__device__ __forceinline__ uint64_t Now()
{
    uint64_t t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t Smid()
{
    uint32_t smid = 0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    return smid;
}

__device__ uint64_t AgreeEpoch(AU64* epoch, uint64_t startup_ns)
{
    uint64_t e = epoch->load(cuda::memory_order_acquire);
    if (e == 0u) {
        uint64_t expected = 0u;
        epoch->compare_exchange_strong(expected, Now() + startup_ns,
                                       cuda::memory_order_acq_rel,
                                       cuda::memory_order_acquire);
        e = epoch->load(cuda::memory_order_acquire);
    }
    return e;
}

#ifndef N_OMNI_MIN_BLOCKS_PER_SM
#define N_OMNI_MIN_BLOCKS_PER_SM 1
#endif
// Same residency / register cap as omni_entry (config.cuh).
__global__ __launch_bounds__(N_THREADS_PER_WORKER, N_OMNI_MIN_BLOCKS_PER_SM)
void BodyKernel(const Plan* p)
{
    __shared__ uint32_t s_stop;
    ThreadLayout t;
    t.linear_id = threadIdx.y * blockDim.x + threadIdx.x;
    t.stride = blockDim.x * blockDim.y;
    const uint32_t b = blockIdx.x;
    if (b >= p->jobs) return;
    // Persistent launch: every resident CTA enters once and never leaves, so the
    // running count is monotonically increasing and its final value equals the
    // concurrent-CTA peak for this shape (min(requested CTAs, jobs, residency)).
    if (t.linear_id == 0u) atomicAdd((unsigned int*)p->peak_ctas, 1u);
    const tapid::WorkerBodyFn body = WorkerBodyFor(p->op);
    const uint32_t trace = p->trace;

    uint64_t win_beg = 0u, win_end = 0u;
    if (t.linear_id == 0u) {
        s_stop = 0u;
        win_beg = AgreeEpoch(p->epoch, p->startup_ns) + p->warm_ns;
        win_end = win_beg + p->window_ns;
        if (trace) p->smid[b] = Smid();
    }
    __syncthreads();

    uint32_t j = b;
    uint64_t done = 0u, first = 0u, last = 0u;
    uint32_t jt = 0u;    // trace: records written for this CTA
    while (true) {
        const uint32_t rg = j / p->col_groups, cg = j % p->col_groups;
        tapid::TileCtx ctx{};
        ctx.row_beg = rg * p->rpg;
        ctx.row_end = min(ctx.row_beg + p->rpg, p->R);
        ctx.col_beg = cg * p->cpj;
        ctx.col_end = min(ctx.col_beg + p->cpj, p->N);
        ctx.K = p->K;
        ctx.N = p->N;
        ctx.in_stride = kStride;
        ctx.out_stride = kStride;
        ctx.weight_stride = p->weight_stride;
        for (uint32_t i = 0u; i < MAX_JOB_INPUTS; i++) ctx.in_[i] = p->in[i];
        for (uint32_t i = 0u; i < MAX_JOB_WEIGHTS; i++) {
            ctx.wt_[i] = p->wt[i];
            ctx.wt_dtype[i] = DType::BF16;
        }
        ctx.out_ = p->out;
        ctx.in_dtype = DType::F32;
        ctx.out_dtype = DType::F32;
        ctx.n_in = p->n_in;
        ctx.n_wt = p->n_wt;
        ctx.params.extended.metadata = p->param_metadata;
        ctx.tl = t;
        uint64_t t_pre = 0u;
        if (t.linear_id == 0u && trace && jt < kTraceJobs) t_pre = Now();
        const bool ok = body != nullptr && body(ctx);
        if (!__syncthreads_and(ok) && t.linear_id == 0u) p->failed[b] = 1u;
        j += p->W;
        if (j >= p->jobs) j = b;
        if (t.linear_id == 0u) {
            const uint64_t now = Now();
            if (now >= win_end) {
                s_stop = 1u;
            } else if (now >= win_beg) {
                if (done == 0u) {
                    first = now;
                    if (trace) p->first_start[b] = t_pre;
                }
                if (trace && jt < kTraceJobs) {
                    p->job_start[b * kTraceJobs + jt] = t_pre;
                    p->job_end[b * kTraceJobs + jt] = now;
                    p->job_cnt[b] = ++jt;
                }
                last = now;
                done++;
            }
        }
        __syncthreads();
        if (s_stop != 0u) break;
    }
    if (t.linear_id == 0u) {
        p->done[b] = done;
        p->span_ns[b] = last - first;
    }
}

// ws-thrcta T2: single-shot output pass for bit-identity checking. Grid = jobs;
// CTA b runs job b exactly once and exits, so every output element is written
// exactly once (bit-identity of the same-shape run across thread counts).
__global__ __launch_bounds__(N_THREADS_PER_WORKER, N_OMNI_MIN_BLOCKS_PER_SM)
void ChecksumKernel(const Plan* p)
{
    ThreadLayout t;
    t.linear_id = threadIdx.y * blockDim.x + threadIdx.x;
    t.stride = blockDim.x * blockDim.y;
    const uint32_t b = blockIdx.x;
    if (b >= p->jobs) return;
    const tapid::WorkerBodyFn body = WorkerBodyFor(p->op);
    const uint32_t rg = b / p->col_groups, cg = b % p->col_groups;
    tapid::TileCtx ctx{};
    ctx.row_beg = rg * p->rpg;
    ctx.row_end = min(ctx.row_beg + p->rpg, p->R);
    ctx.col_beg = cg * p->cpj;
    ctx.col_end = min(ctx.col_beg + p->cpj, p->N);
    ctx.K = p->K;
    ctx.N = p->N;
    ctx.in_stride = kStride;
    ctx.out_stride = kStride;
    ctx.weight_stride = p->weight_stride;
    for (uint32_t i = 0u; i < MAX_JOB_INPUTS; i++) ctx.in_[i] = p->in[i];
    for (uint32_t i = 0u; i < MAX_JOB_WEIGHTS; i++) {
        ctx.wt_[i] = p->wt[i];
        ctx.wt_dtype[i] = DType::BF16;
    }
    ctx.out_ = p->out;
    ctx.in_dtype = DType::F32;
    ctx.out_dtype = DType::F32;
    ctx.n_in = p->n_in;
    ctx.n_wt = p->n_wt;
    ctx.params.extended.metadata = p->param_metadata;
    ctx.tl = t;
    const bool ok = body != nullptr && body(ctx);
    if (!__syncthreads_and(ok) && t.linear_id == 0u) p->failed[b] = 1u;
}

std::vector<std::string> Split(const std::string& s)
{
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t c = s.find(',', pos);
        const size_t e = c == std::string::npos ? s.size() : c;
        if (e > pos) out.push_back(s.substr(pos, e - pos));
        pos = e + 1;
    }
    return out;
}

double Median(std::vector<double> v)
{
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// ws-thrcta T2: FNV-1a 64 over the raw bytes of the valid output region.
uint64_t Fnv1a64(const uint8_t* p, size_t n)
{
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace obb

using namespace obb;

int main(int argc, char** argv)
{
    int gpu = 0;
    uint32_t W = (uint32_t)N_WORKERS_PER_DEVICE, rounds = 3u;   // production worker count
    uint32_t warm_ms = 300u, window_ms = 1200u;
    std::vector<std::string> ops_s{"gate_up", "down_accum"};
    std::vector<std::string> shapes_s{"4x256", "32x128"};   // rows x cols per job
    std::string label = "lib";
    bool list_ops = false;
    bool trace = false;
    bool checksum = false;
    std::string dump_out;
    for (int a = 1; a < argc; a++) {
        const std::string k = argv[a];
        auto val = [&]() { return a + 1 < argc ? std::string(argv[++a]) : std::string(); };
        if (k == "--gpu") gpu = std::stoi(val());
        else if (k == "--ops") ops_s = Split(val());
        else if (k == "--shapes") shapes_s = Split(val());
        else if (k == "--ctas") W = (uint32_t)std::stoul(val());
        else if (k == "--rounds") rounds = (uint32_t)std::stoul(val());
        else if (k == "--window-ms") window_ms = (uint32_t)std::stoul(val());
        else if (k == "--label") label = val();
        else if (k == "--list-ops") list_ops = true;
        else if (k == "--trace") trace = true;
        else if (k == "--checksum") checksum = true;
        else if (k == "--dump-out") dump_out = val();
        else {
            std::printf("usage: op_body_bench [--ops gate_up,down_accum,...] "
                        "[--shapes 4x256,32x128]\n"
                        "  [--ctas N_WORKERS_PER_DEVICE] [--rounds 3] [--window-ms 1200] [--label L] "
                        "[--list-ops]\n"
                        "  [--trace] (ws-thrcta T1: per-CTA %%smid + per-job timing walk)\n"
                        "  [--checksum] [--dump-out DIR] (ws-thrcta T2: single-shot output checksum)\n");
            return 2;
        }
    }

    // --list-ops reports the catalog's legal shape rules and exits before any
    // CUDA device initialization, so it runs on CPU-only hosts.
    if (list_ops) {
        std::printf("%-18s %-14s %2s %2s %8s %8s %6s %6s %s\n",
                    "operation", "kind", "in", "wt", "K", "N", "maxrow", "align",
                    "constraint");
        for (uint32_t i = 0u; i < kOpCount; i++) {
            const OpEntry& e = kOpCatalog[i];
            const char* cstr = e.full_width ? "full-row"
                               : (e.row_beg_zero ? "row_beg=0" : "");
            std::printf("%-18s %-14s %2u %2u %8u %8u %6u %6u %s\n",
                        e.name, KindName(e.kind), (unsigned)e.n_in, (unsigned)e.n_wt,
                        e.K, e.N, e.max_rows, e.col_align, cstr);
        }
        return 0;
    }

    // Resolve and validate every requested op and shape before touching CUDA.
    std::vector<const OpEntry*> entries;
    for (const auto& op_name : ops_s) {
        const OpEntry* e = LookupOp(op_name.c_str());
        if (e == nullptr) { std::printf("unknown op %s\n", op_name.c_str()); return 2; }
        entries.push_back(e);
    }
    std::vector<std::pair<uint32_t, uint32_t>> shapes;
    for (const auto& sh : shapes_s) {
        uint32_t rows = 0u, cols = 0u;
        if (!ParseShape(sh.c_str(), &rows, &cols)) {
            std::printf("malformed shape %s (expected ROWSxCOLS)\n", sh.c_str());
            return 2;
        }
        shapes.push_back({rows, cols});
    }
    for (const OpEntry* e : entries) {
        for (const auto& rc : shapes) {
            const char* why = ValidateShape(*e, rc.first, rc.second);
            if (why != nullptr) {
                std::printf("invalid shape %ux%u for %s: %s\n",
                            rc.first, rc.second, e->name, why);
                return 2;
            }
        }
    }
    CU_OK(cudaSetDevice(gpu));
    if (!tapid::InitRegistries()) {
        std::printf("FATAL: tapid::InitRegistries() failed\n");
        return 1;
    }
    // The body set carries static __shared__ (gemm.cu, reachable through the
    // registry under -rdc=true), so the dynamic reservation must be opted in
    // explicitly, exactly as omni_entry and qwen27b_kernel_test do.
    CU_OK(cudaFuncSetAttribute(BodyKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)kSmemBytes));
    if (checksum) {
        CU_OK(cudaFuncSetAttribute(ChecksumKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   (int)kSmemBytes));
    }

    // Theoretical residency ceiling for the body kernel at its fixed smem
    // reservation: per-SM CTA count x SM count. Every body runs through the same
    // BodyKernel with the same dynamic-smem reservation, so this is one number
    // for the whole run; it is the "can this tile fill the machine" ceiling.
    int blocks_per_sm = 0;
    CU_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, BodyKernel, (int)(kWorkerBlockX * kWorkerBlockY),
        (size_t)kSmemBytes));
    int sm_count = 0;
    CU_OK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, gpu));
    const uint32_t occupancy_ctas = (uint32_t)blocks_per_sm * (uint32_t)sm_count;
    if (occupancy_ctas == 0u) {
        std::printf("FATAL: occupancy query returned zero resident CTAs\n");
        return 1;
    }
    if (W > occupancy_ctas) {
        std::printf("meta,requested_ctas_clamped,%u->%u\n", W, occupancy_ctas);
        W = occupancy_ctas;
    }

    // One stage's worth of rows: the largest shape's rows (jobs of one row group).
    uint32_t max_rows = 1u;
    for (const auto& rc : shapes) max_rows = std::max(max_rows, rc.first);

    std::mt19937 rng(kRngSeed);
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f);
    std::uniform_real_distribution<float> uw(-0.05f, 0.05f);

    Plan* plan = nullptr;
    AU64* epoch = nullptr;
    uint64_t* done = nullptr;
    uint64_t* span = nullptr;
    uint32_t* failed = nullptr;
    uint32_t* peak_ctas = nullptr;
    uint32_t* smid = nullptr;
    uint64_t* first_start = nullptr;
    uint64_t* job_start = nullptr;
    uint64_t* job_end = nullptr;
    uint32_t* job_cnt = nullptr;
    CU_OK(cudaMallocManaged(&plan, sizeof(Plan)));
    CU_OK(cudaMallocManaged(&epoch, sizeof(AU64)));
    CU_OK(cudaMallocManaged(&done, W * sizeof(uint64_t)));
    CU_OK(cudaMallocManaged(&span, W * sizeof(uint64_t)));
    CU_OK(cudaMallocManaged(&failed, W * sizeof(uint32_t)));
    CU_OK(cudaMallocManaged(&peak_ctas, sizeof(uint32_t)));
    if (trace) {
        CU_OK(cudaMallocManaged(&smid, W * sizeof(uint32_t)));
        CU_OK(cudaMallocManaged(&first_start, W * sizeof(uint64_t)));
        CU_OK(cudaMallocManaged(&job_start, W * kTraceJobs * sizeof(uint64_t)));
        CU_OK(cudaMallocManaged(&job_end, W * kTraceJobs * sizeof(uint64_t)));
        CU_OK(cudaMallocManaged(&job_cnt, W * sizeof(uint32_t)));
    }

    // Two activation blocks (input, residual) and one output, DataBlock-shaped.
    const size_t act_elems = (size_t)max_rows * kStride;
    std::vector<float> h_act(act_elems);
    float* d_in[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; i++) {
        for (auto& v : h_act) v = ux(rng);
        CU_OK(cudaMalloc(&d_in[i], act_elems * sizeof(float)));
        CU_OK(cudaMemcpy(d_in[i], h_act.data(), act_elems * sizeof(float), cudaMemcpyHostToDevice));
    }
    float* d_out = nullptr;
    CU_OK(cudaMalloc(&d_out, act_elems * sizeof(float)));

    // gdn_scan reads packed tail dims [NK|DK|NV|DV] from input columns K-4..K-1,
    // so the fixture must materialize them (the scan body rejects a missing tail).
    for (const OpEntry* e : entries) {
        if (e->kind != FixtureKind::GdnScan) continue;
        const uint32_t tail0 = e->K - 4u;
        const float dims[4] = {
            (float)kGdnDims.nk, (float)kGdnDims.dk,
            (float)kGdnDims.nv, (float)kGdnDims.dv};
        std::vector<float> tail((size_t)max_rows * 4u);
        for (uint32_t r = 0u; r < max_rows; r++)
            for (uint32_t t = 0u; t < 4u; t++)
                tail[(size_t)r * 4u + t] = dims[t];
        CU_OK(cudaMemcpy2D(d_in[0] + tail0, kStride * sizeof(float),
                           tail.data(), 4u * sizeof(float),
                           4u * sizeof(float), max_rows,
                           cudaMemcpyHostToDevice));
        break;
    }

    std::printf("meta,benchmark_version,%u\n", kBenchmarkVersion);
    std::printf("meta,registered_shared_memory_bytes,%u\n", kSmemBytes);
    std::printf("meta,worker_cta_geometry,%ux%u\n", kWorkerBlockX, kWorkerBlockY);
    std::printf("meta,requested_ctas,%u\n", W);
    std::printf("meta,occupancy_blocks_per_sm,%d\n", blocks_per_sm);
    std::printf("meta,multi_processor_count,%d\n", sm_count);
    std::printf("meta,occupancy_ctas,%u\n", occupancy_ctas);
    std::printf("meta,warmup_ms,%u\n", warm_ms);
    std::printf("meta,window_ms,%u\n", window_ms);
    std::printf("meta,rounds,%u\n", rounds);
    std::printf("meta,rng_seed,%u\n", kRngSeed);
    std::printf("csv,label,operation,round,rows_per_job,columns_per_job,jobs_per_stage,"
                "active_ctas,peak_concurrent_ctas,occupancy_ctas,median_us_per_job,"
                "stage_ms,wall_ms,aggregate_cta_seconds,failures\n");
    struct Res { std::string op; uint32_t rows, cols, jobs; double us, stage, wall; };
    std::vector<Res> results;
    for (const OpEntry* spec : entries) {
        std::vector<__nv_bfloat16*> d_wt(spec->n_wt, nullptr);
        for (uint32_t w = 0; w < spec->n_wt; w++) {
            const size_t n = (size_t)spec->wt_rows[w] * spec->wt_cols[w];
            std::vector<__nv_bfloat16> hw(n);
            for (auto& v : hw) v = __float2bfloat16(uw(rng));
            CU_OK(cudaMalloc(&d_wt[w], n * sizeof(__nv_bfloat16)));
            CU_OK(cudaMemcpy(d_wt[w], hw.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        }
        for (uint32_t round = 0; round < rounds; round++) {
            for (const auto& rc : shapes) {
                const uint32_t rows = rc.first;
                const uint32_t cols = rc.second;
                std::memset(plan, 0, sizeof(Plan));
                plan->op = spec->op;
                plan->R = rows;
                plan->K = spec->K;
                plan->N = spec->N;
                plan->rpg = rows;
                plan->cpj = cols;
                plan->col_groups = (spec->N + cols - 1u) / cols;
                plan->jobs = plan->col_groups;
                plan->W = W;
                plan->weight_stride = spec->weight_stride;
                plan->param_metadata = spec->param_metadata;
                plan->n_in = spec->n_in;
                plan->n_wt = spec->n_wt;
                for (uint32_t i = 0; i < spec->n_in; i++) plan->in[i] = d_in[i];
                for (uint32_t w = 0; w < spec->n_wt; w++) plan->wt[w] = d_wt[w];
                plan->out = d_out;
                plan->startup_ns = 200000000ull;
                plan->warm_ns = (uint64_t)warm_ms * 1000000ull;
                plan->window_ns = (uint64_t)window_ms * 1000000ull;
                plan->epoch = epoch;
                plan->done = done;
                plan->span_ns = span;
                plan->failed = failed;
                plan->peak_ctas = peak_ctas;
                plan->trace = trace ? 1u : 0u;
                plan->smid = smid;
                plan->first_start = first_start;
                plan->job_start = job_start;
                plan->job_end = job_end;
                plan->job_cnt = job_cnt;
                epoch->store(0u, cuda::memory_order_relaxed);
                std::memset(done, 0, W * sizeof(uint64_t));
                std::memset(span, 0, W * sizeof(uint64_t));
                std::memset(failed, 0, W * sizeof(uint32_t));
                *peak_ctas = 0u;
                if (trace) {
                    std::memset(smid, 0, W * sizeof(uint32_t));
                    std::memset(first_start, 0, W * sizeof(uint64_t));
                    std::memset(job_start, 0, W * kTraceJobs * sizeof(uint64_t));
                    std::memset(job_end, 0, W * kTraceJobs * sizeof(uint64_t));
                    std::memset(job_cnt, 0, W * sizeof(uint32_t));
                }
                const dim3 block(kWorkerBlockX, kWorkerBlockY);
                BodyKernel<<<W, block, kSmemBytes>>>(plan);
                CU_OK(cudaGetLastError());
                CU_OK(cudaDeviceSynchronize());
                const uint32_t peak = *peak_ctas;
                std::vector<double> us;
                double wall = 0.0, mean = 0.0;
                uint32_t n_failed = 0u;
                const uint32_t active = std::min(W, plan->jobs);
                for (uint32_t b = 0; b < active; b++) {
                    n_failed += failed[b];
                    if (done[b] < 3u) continue;
                    const double u = (double)span[b] / 1e3 / (double)(done[b] - 1u);
                    us.push_back(u);
                    mean += u;
                    const uint32_t mine = (plan->jobs - b + W - 1u) / W;
                    wall = std::max(wall, mine * u / 1e3);
                }
                mean = us.empty() ? 0.0 : mean / us.size();
                const double stage = plan->jobs * mean / 1e3;
                const double aggregate_cta_seconds = stage / 1e3;
                std::printf("csv,%s,%s,%u,%u,%u,%u,%u,%u,%u,%.1f,%.2f,%.3f,%.9f,%u\n",
                            label.c_str(), spec->name, round, rows, cols, plan->jobs, active,
                            peak, occupancy_ctas,
                            Median(us), stage, wall, aggregate_cta_seconds, n_failed);
                std::fflush(stdout);
                if (trace && round == 0u) {
                    // Per-CTA walk: smid, done, us/job (ns), first-job start, then
                    // up to 8 (start,end) job timestamp pairs, all %globaltimer ns.
                    for (uint32_t b = 0; b < active; b++) {
                        const double us_ns = done[b] >= 2u ? (double)span[b] / (double)(done[b] - 1u) : 0.0;
                        std::printf("trace,%s,%s,%u,%u,%u,%u,%llu,%.0f,%llu",
                                    label.c_str(), spec->name, rows, cols, b, smid[b],
                                    (unsigned long long)done[b],
                                    us_ns, (unsigned long long)first_start[b]);
                        const uint32_t nt = job_cnt[b] < 8u ? job_cnt[b] : 8u;
                        for (uint32_t t2 = 0; t2 < nt; t2++) {
                            std::printf(",%llu,%llu",
                                        (unsigned long long)job_start[b * kTraceJobs + t2],
                                        (unsigned long long)job_end[b * kTraceJobs + t2]);
                        }
                        std::printf("\n");
                    }
                    // Per-SM co-residency: which CTAs share one %smid, and their us/job.
                    std::vector<std::vector<std::pair<uint32_t, double>>> by_sm;
                    for (uint32_t b = 0; b < active; b++) {
                        const uint32_t s = smid[b];
                        if (s >= by_sm.size()) by_sm.resize(s + 1u);
                        const double us_ns = done[b] >= 2u ? (double)span[b] / (double)(done[b] - 1u) : 0.0;
                        by_sm[s].push_back({b, us_ns / 1e3});
                    }
                    for (uint32_t s = 0; s < by_sm.size(); s++) {
                        if (by_sm[s].empty()) continue;
                        std::printf("smid,%s,%s,%u,%u,%u", label.c_str(), spec->name, rows, cols, s);
                        for (const auto& pr : by_sm[s]) {
                            std::printf(",%u=%.2f", pr.first, pr.second);
                        }
                        std::printf("\n");
                    }
                }
                if (checksum && round == 0u) {
                    // ws-thrcta T2: one clean single-shot pass so every output is
                    // written exactly once, then FNV-1a over the valid rows x N region.
                    CU_OK(cudaMemset(d_out, 0, act_elems * sizeof(float)));
                    ChecksumKernel<<<plan->jobs, block, kSmemBytes>>>(plan);
                    CU_OK(cudaGetLastError());
                    CU_OK(cudaDeviceSynchronize());
                    const size_t ncols = spec->N;
                    std::vector<float> h_out((size_t)rows * ncols);
                    for (uint32_t r = 0; r < rows; r++) {
                        CU_OK(cudaMemcpy(h_out.data() + (size_t)r * ncols,
                                         d_out + (size_t)r * kStride,
                                         ncols * sizeof(float), cudaMemcpyDeviceToHost));
                    }
                    const uint64_t fnv = Fnv1a64((const uint8_t*)h_out.data(),
                                                 h_out.size() * sizeof(float));
                    std::printf("checksum,%s,%s,%u,%u,%016llx\n",
                                label.c_str(), spec->name, rows, cols, (unsigned long long)fnv);
                    std::fflush(stdout);
                    if (!dump_out.empty()) {
                        const std::string fn = dump_out + "/" + spec->name + "-" +
                                               std::to_string(rows) + "x" + std::to_string(cols) +
                                               "-" + label + ".bin";
                        std::FILE* f = std::fopen(fn.c_str(), "wb");
                        if (f != nullptr) {
                            std::fwrite(h_out.data(), sizeof(float), h_out.size(), f);
                            std::fclose(f);
                        }
                    }
                }
                results.push_back(Res{spec->name, rows, cols, plan->jobs, Median(us), stage, wall});
            }
        }
        for (auto* p : d_wt) cudaFree(p);
    }
    std::printf("--- summary %s (median over rounds) ---\n", label.c_str());
    std::printf("%-18s %5s %5s %5s %9s %9s %8s\n", "op", "rows", "cols", "jobs", "us/job",
                "stage_ms", "wall_ms");
    for (const auto& op_name : ops_s) {
        for (const auto& rc : shapes) {
            const uint32_t rows = rc.first;
            const uint32_t cols = rc.second;
            std::vector<double> u, st, wa;
            uint32_t jobs = 0u;
            for (const auto& r : results) {
                if (r.op != op_name || r.rows != rows || r.cols != cols) continue;
                u.push_back(r.us); st.push_back(r.stage); wa.push_back(r.wall); jobs = r.jobs;
            }
            std::printf("%-18s %5u %5u %5u %9.1f %9.2f %8.3f\n", op_name.c_str(), rows, cols,
                        jobs, Median(u), Median(st), Median(wa));
        }
    }
    if (trace) {
        cudaFree(smid); cudaFree(first_start);
        cudaFree(job_start); cudaFree(job_end); cudaFree(job_cnt);
    }
    return 0;
}
