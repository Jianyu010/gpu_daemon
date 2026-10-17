// Issue #236 functional regression, not a performance benchmark. The test-only
// WorkerOP delays work to keep both primary ranks busy, but computes exact x + W.
// Real 256 MiB weights cross the production ExpertShare transport. No host creates
// a replica or chooses a migration. A separate expired-request injection tests cleanup.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include "core/host_side/host_scheduler.cuh"
#include "tapid/worker_op.cuh"

extern __device__ void CoordRequesterPoster(uint32_t);
__device__ unsigned long long observed_rows[MAX_EXPERT_ID];
__device__ unsigned int first_peer_started;
constexpr FuncType kWork = static_cast<FuncType>(200);

__device__ bool BalanceWork(tapid::TileCtx& ctx) {
    const float* x = ctx.in(0);
    const float* w = ctx.weight(0);
    float* y = ctx.out();
    if (!x || !w || !y) return false;
    if (ctx.tl.linear_id == 0) {
        // Hold one initial peer tile so the fixture deterministically contains
        // a busy receiver when the source starts posting hotspots. This delay is
        // solely a state-machine test barrier, never a benchmark result.
        const bool first_peer = ctx.device_id == 1u && x[0] != 1.0f &&
            atomicCAS(&first_peer_started, 0u, 1u) == 0u;
        uint64_t begin, now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(begin));
        do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); }
        while (now - begin < (first_peer ? 200000000u : 2000000u));
        if (ctx.col_beg == 0)
            atomicAdd(&observed_rows[(uint32_t)x[0] - 1u],
                      (unsigned long long)(ctx.row_end - ctx.row_beg));
    }
    __syncthreads();
    const uint32_t cols = ctx.col_end - ctx.col_beg;
    const uint32_t count = (ctx.row_end - ctx.row_beg) * cols;
    for (uint32_t n = ctx.tl.linear_id; n < count; n += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + n / cols, c = ctx.col_beg + n % cols;
        y[(uint64_t)r * ctx.out_stride + c] =
            x[(uint64_t)r * ctx.in_stride + c] + w[(uint64_t)r * ctx.weight_stride + c];
    }
    return true;
}
constexpr tapid::KernelDescriptor kDesc{
    1u, 1u, StageDependency::TileLocal, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::ExpertMatrix, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u};
REGISTER_WORKER_OP(expertshare_balance_work, kWork, BalanceWork, kDesc);

__global__ void InjectExpired() { CoordRequesterPoster(0u); }

static void cuda_ok(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(3); }
}

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s gpu0 gpu1\n", argv[0]); return 2; }
    int gpu[2] = {std::atoi(argv[1]), std::atoi(argv[2])};
    HostScheduler scheduler;
    if (!scheduler.Initialize(gpu, 2u, false, 4u, 1u)) return 3;
    for (int g = 0; g < 2; ++g) {
        cuda_ok(cudaSetDevice(gpu[g]));
        void* weights = nullptr;
        cuda_ok(cudaMalloc(&weights, MATRIX_BYTES));
        cuda_ok(cudaMemset(weights, 0, MATRIX_BYTES));
        const uint32_t id = g == 0 ? 0u : (uint32_t)N_LOCAL_EXPERT_PER_DEVICE;
        const uint32_t offset = 0u;
        if (!scheduler.BindExpertPool(g, weights, &id, &offset, 1u, DType::F32, true)) return 3;
        // Preload the injected-request kernel before a persistent launch (LAZY-safe).
        cudaFuncAttributes attr{};
        cuda_ok(cudaFuncGetAttributes(&attr, InjectExpired));
    }
    scheduler.LaunchAll();
    bool pass = true;
    auto check = [&](const char* name, bool ok) {
        std::printf("[expertshare-balance] %s %s\n", name, ok ? "PASS" : "FAIL");
        pass = pass && ok;
    };
    auto config = [&](ConfigField f, uint32_t value) {
        return scheduler.update_config(f, value, std::chrono::seconds(5)) == HostCommandResult::Ok;
    };
    check("reject invalid active-balance mode", scheduler.update_config(
        ConfigField::ExpertShareActiveBalance, 2u, std::chrono::seconds(5)) == HostCommandResult::InvalidPayload);
    check("enable active sharing before input", config(ConfigField::ExpertShareActiveBalance, 1u));
    check("configure detector", config(ConfigField::HotspotSbThreshold, 2u));
    check("disable request audit", config(ConfigField::CoordRequestAuditBudget, UINT32_MAX));
    check("disable grant audit", config(ConfigField::CoordGrantAuditBudget, UINT32_MAX));
    StageDirective stage{};
    stage.func = kWork; stage.shape = StageShape::Uniform;
    stage.dep = StageDependency::TileLocal;
    stage.params.gemm = {0u, 0u, 0u, 1u};
    check("install real expert work", scheduler.set_pipeline({stage}, std::chrono::seconds(5)) == HostCommandResult::Ok);
    constexpr uint32_t rows = 32, cols = 64, rounds = 32;
    struct Request { uint64_t id; uint32_t expert; };
    std::vector<Request> requests;
    const uint32_t peer_expert = (uint32_t)N_LOCAL_EXPERT_PER_DEVICE;
    std::vector<float> seed(rows * cols, (float)peer_expert + 1.0f);
    check("seed peer local work", scheduler.SubmitToken(1000u, seed.data(), seed.size(),
        rows, cols, peer_expert) == TensorShapeStatus::Ok);
    requests.push_back({1000u, peer_expert});
    cuda_ok(cudaSetDevice(gpu[1]));
    unsigned int started = 0;
    auto seed_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!started && std::chrono::steady_clock::now() < seed_deadline) {
        cuda_ok(cudaMemcpyFromSymbol(&started, first_peer_started, sizeof(started)));
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    check("peer worker running before hot input", started != 0u);
    for (uint32_t round = 0; round < rounds; ++round) {
        for (uint32_t j = 0; j < 5; ++j) {
            const uint32_t expert = j == 4 ? (uint32_t)N_LOCAL_EXPERT_PER_DEVICE : 0u;
            std::vector<float> input(rows * cols, (float)expert + 1.0f);
            const uint64_t id = 1000u + requests.size();
            if (scheduler.SubmitToken(id, input.data(), input.size(), rows, cols, expert) != TensorShapeStatus::Ok) {
                check("submit", false); break;
            }
            requests.push_back({id, expert});
        }
    }
    uint64_t completed_rows = 0;
    for (const auto& request : requests) {
        TensorResult result = scheduler.FetchResult(request.id, std::chrono::seconds(20));
        bool ok = result.ok && result.rows == rows && result.cols == cols;
        for (float value : result.payload) ok = ok && value == (float)request.expert + 1.0f;
        if (!ok) { check("request has exactly correct payload", false); break; }
        completed_rows += result.rows;
    }
    check("all accepted requests returned correct rows", completed_rows == requests.size() * rows);
    uint64_t actual_rows = 0, receiver_rows = 0, home0_rows = 0, home1_rows = 0;
    uint32_t busy_claims = 0;
    for (int g = 0; g < 2; ++g) {
        cuda_ok(cudaSetDevice(gpu[g]));
        unsigned long long counts[MAX_EXPERT_ID]{};
        cuda_ok(cudaMemcpyFromSymbol(counts, observed_rows, sizeof(counts)));
        for (auto n : counts) actual_rows += n;
        if (g == 1) { receiver_rows = counts[0]; home1_rows = counts[N_LOCAL_EXPERT_PER_DEVICE]; }
        else home0_rows = counts[0];
        busy_claims += scheduler.ReadAgentRtCfg(g).expert_share_busy_claims;
    }
    std::printf("[expertshare-balance] total_rows=%llu receiver_rows=%llu home0=%llu home1=%llu busy_claims=%u\n",
        (unsigned long long)actual_rows, (unsigned long long)receiver_rows,
        (unsigned long long)home0_rows, (unsigned long long)home1_rows, busy_claims);
    check("worker assignment conservation", actual_rows == completed_rows);
    check("both primary ranks executed home work", home0_rows > 0 && home1_rows > 0);
    check("a busy provider accepted a request", busy_claims > 0);
    check("new replica performed useful work", receiver_rows > 0);
    // The mode is session-scoped; the generic admission drain is not a GPU-job drain.
    check("reject mode changes after input", scheduler.update_config(
        ConfigField::ExpertShareActiveBalance, 0u, std::chrono::seconds(5)) == HostCommandResult::InvalidPayload);
    auto drained = [&]() {
        for (int g = 0; g < 2; ++g) {
            CoordRequestQueue requests{}; CoordGrantList grants{};
            scheduler.ReadAgentCRQ(g, requests); scheduler.ReadAgentCGL(g, grants);
            if (requests.count.load() != 0u || grants.count.load() != 0u) return false;
        }
        return true;
    };
    auto wait_drained = [&]() {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        do { if (drained()) return true; std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
        while (std::chrono::steady_clock::now() < deadline);
        return false;
    };
    check("all grants and requests reclaimed without audit", wait_drained());
    const RuntimeConfig before = scheduler.ReadAgentRtCfg(1);
    cuda_ok(cudaSetDevice(gpu[0]));
    cudaStream_t inject_stream;
    cuda_ok(cudaStreamCreateWithFlags(&inject_stream, cudaStreamNonBlocking));
    // Exercise request-slot wrap/reuse as well as a single cancellation.
    bool canceled_all = true;
    for (uint32_t round = 0; round < CR_QUEUE_CAPACITY + 3u; ++round) {
        // ReadAgent* below switches the calling host thread's CUDA device.
        cuda_ok(cudaSetDevice(gpu[0]));
        InjectExpired<<<1, 1, 0, inject_stream>>>();
        cuda_ok(cudaGetLastError()); cuda_ok(cudaStreamSynchronize(inject_stream));
        // Wait for the cancellation witness, not a queue-empty sample before injection is observed.
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        RuntimeConfig after{};
        do {
            after = scheduler.ReadAgentRtCfg(1);
            if (after.expert_share_expired_claims >= before.expert_share_expired_claims + round + 1u) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        } while (std::chrono::steady_clock::now() < deadline);
        canceled_all = canceled_all &&
            after.expert_share_expired_claims >= before.expert_share_expired_claims + round + 1u &&
            after.expert_share_transports == before.expert_share_transports && wait_drained();
        if (!canceled_all) break;
    }
    check("expired requests canceled, no DMA, reclaimed across queue wrap without audit", canceled_all);
    cuda_ok(cudaSetDevice(gpu[0]));
    cuda_ok(cudaStreamDestroy(inject_stream));
    scheduler.Shutdown();
    std::printf("[expertshare-balance] FINAL %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
