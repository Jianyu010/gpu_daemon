// core_ep_determinism_test.cu — issue #188: deterministic EP combine regression.
//
// The pre-fix core_ep_combine used atomicAdd with arrival-order accumulation, so a
// shuffled arrival order (or a different expert-segment scatter order) changed the
// reduction order and produced bitwise-different outputs across runs. The fix
// scatters each weighted contribution into a stable per-token per-slot sink row and
// reduces the slots in fixed ascending order, with no FP32 atomicAdd. This test
// proves repeatability by byte-comparing the emitted output across shuffled arrival
// orders, split batches, and repeats, using cancellation-sensitive magnitudes
// (1e20, -1e20, 3) that expose any order dependence in the summation.
//
// Build with: make core-ep-determinism-test ARCH=sm_89 && ./build/core_ep_determinism_test

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>

#include <cuda_runtime.h>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/shared/device_config.cuh"
#include "core/shared/core_ep.cuh"
#include "core/shared/sop_registry.cuh"
#include "tapid/registry.cuh"
#include "tapid/worker_op.cuh"

__constant__ DeviceConfig d_config;

namespace {
constexpr uint32_t kTokens = 3u;
constexpr uint32_t kSlots  = 3u;   // R (declared expected contribution count)
constexpr uint32_t kRows   = kTokens * kSlots;
constexpr uint32_t kHidden = 1u;   // scalar per token so cancellation is exact
constexpr uint32_t kWidth  = kHidden + 1u;  // [payload | route weight]

int g_pass = 0;
int g_fail = 0;
void Check(const char* name, bool ok) {
    std::printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) ++g_pass; else ++g_fail;
}

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    return 1; } } while (0)

__global__ void ConsumeKernel(const float* arrival, const DestRoute* arrive_route,
                              float* sink, uint32_t row_beg, uint32_t row_end,
                              uint32_t* result)
{
    ThreadLayout t{threadIdx.x, blockDim.x};
    tapid::TileCtx ctx{};
    ctx.row_beg = row_beg; ctx.row_end = row_end;
    ctx.col_beg = 0u; ctx.col_end = kHidden;
    ctx.K = kWidth; ctx.N = kHidden;
    ctx.in_stride = kWidth; ctx.out_stride = kHidden;
    ctx.in_[0] = arrival; ctx.route_in[0] = arrive_route;
    ctx.out_ = sink;
    ctx.in_dtype = DType::F32; ctx.out_dtype = DType::F32;
    ctx.device_id = 0u; ctx.tl = t;
    auto body = WorkerBodyFor(tapid::ep::kCoreEpCombineOp);
    bool ok = (body != nullptr) && body(ctx);
    __syncthreads();
    if (threadIdx.x == 0u) *result = ok ? 1u : 0u;
}

__global__ void EmitKernel(const float* sink, const DestRoute* sink_route,
                           const TokenId* sink_token, const ContribCount* sink_contrib,
                           float* out, TokenId* out_token, DestRoute* out_route,
                           uint32_t* result)
{
    ThreadLayout t{threadIdx.x, blockDim.x};
    tapid::TileCtx ctx{};
    ctx.row_beg = 0u; ctx.row_end = kTokens;
    ctx.col_beg = 0u; ctx.col_end = kHidden;
    ctx.K = kHidden; ctx.N = kHidden;
    ctx.in_stride = kHidden; ctx.out_stride = kHidden;
    ctx.in_[0] = sink; ctx.route_in[0] = sink_route;
    ctx.token_in_[0] = sink_token; ctx.contrib_in_[0] = sink_contrib;
    ctx.out_ = out; ctx.route_out = out_route; ctx.token_out_ = out_token;
    ctx.in_dtype = DType::F32; ctx.out_dtype = DType::F32;
    ctx.device_id = 0u; ctx.tl = t;
    auto body = WorkerBodyFor(tapid::ep::kCoreEpEmitOp);
    bool ok = (body != nullptr) && body(ctx);
    __syncthreads();
    if (threadIdx.x == 0u) *result = ok ? 1u : 0u;
}

// Contribution values: token 0 is the cancellation trap (1e20, -1e20, 3).
const float kPayload[kTokens][kSlots] = {
    {1e20f, -1e20f, 3.0f},
    {0.1f,  0.2f,  0.30000006f},
    {1e19f, -1e19f, 5e-8f},
};
const float kWeight[kTokens][kSlots] = {
    {1.0f, 1.0f, 1.0f},
    {1.0f, 1.0f, 1.0f},
    {1.0f, 1.0f, 1.0f},
};

// Canonical arrival: row = token*R + slot; batch_id = slot-major sink row.
void BuildCanonical(std::vector<float>& arrival, std::vector<DestRoute>& route) {
    arrival.assign(kRows * kWidth, 0.0f);
    route.assign(kRows, DestRoute{});
    for (uint32_t t = 0; t < kTokens; ++t) {
        for (uint32_t s = 0; s < kSlots; ++s) {
            const uint32_t row = t * kSlots + s;
            arrival[row * kWidth + 0] = kPayload[t][s];
            arrival[row * kWidth + kHidden] = kWeight[t][s];
            route[row] = DestRoute{row, BlockRef{}, s, s};  // batch_id=slot-row, kv_loc=slot
        }
    }
}

void BuildSinkSidecars(std::vector<DestRoute>& sink_route,
                       std::vector<TokenId>& sink_token,
                       std::vector<ContribCount>& sink_contrib) {
    sink_route.assign(kTokens, DestRoute{});
    sink_token.assign(kTokens, TokenId{});
    sink_contrib.assign(kTokens, ContribCount{(uint16_t)kSlots, 0u});
    for (uint32_t t = 0; t < kTokens; ++t) {
        sink_route[t] = DestRoute{t, BlockRef{}, 0u, 1u};  // whole cohort
        sink_token[t] = TokenId{100u + t, t, kTokens};
    }
}

}  // namespace

int main() {
    int n_devices = 0;
    cudaGetDeviceCount(&n_devices);
    if (n_devices == 0) { std::printf("core_ep_determinism_test: NO GPU\n"); return 77; }
    cudaSetDevice(0);
    if (!tapid::InitRegistries()) {
        std::printf("core_ep_determinism_test: InitRegistries failed\n");
        return 1;
    }
    DeviceConfig config{};
    config.self_device_id = 0u; config.active_device_count = 1u;
    CK(cudaMemcpyToSymbol(d_config, &config, sizeof(config)));

    std::vector<float> arrival;
    std::vector<DestRoute> route;
    BuildCanonical(arrival, route);
    std::vector<DestRoute> sink_route;
    std::vector<TokenId> sink_token, out_token_ref;
    std::vector<ContribCount> sink_contrib;
    BuildSinkSidecars(sink_route, sink_token, sink_contrib);

    // Device buffers.
    float *d_sink = nullptr, *d_arrival = nullptr, *d_out = nullptr;
    DestRoute *d_route = nullptr, *d_out_route = nullptr, *d_sink_route = nullptr;
    TokenId *d_sink_token = nullptr, *d_out_token = nullptr;
    ContribCount *d_sink_contrib = nullptr;
    uint32_t *d_result = nullptr;
    CK(cudaMalloc(&d_sink, kRows * kHidden * sizeof(float)));
    CK(cudaMalloc(&d_arrival, arrival.size() * sizeof(float)));
    CK(cudaMalloc(&d_route, route.size() * sizeof(DestRoute)));
    CK(cudaMalloc(&d_sink_route, sink_route.size() * sizeof(DestRoute)));
    CK(cudaMalloc(&d_sink_token, sink_token.size() * sizeof(TokenId)));
    CK(cudaMalloc(&d_sink_contrib, sink_contrib.size() * sizeof(ContribCount)));
    CK(cudaMalloc(&d_out, kTokens * kHidden * sizeof(float)));
    CK(cudaMalloc(&d_out_token, kTokens * sizeof(TokenId)));
    CK(cudaMalloc(&d_out_route, kTokens * sizeof(DestRoute)));
    CK(cudaMalloc(&d_result, sizeof(uint32_t)));

    CK(cudaMemcpy(d_sink_route, sink_route.data(), sink_route.size() * sizeof(DestRoute), cudaMemcpyHostToDevice));

    // Run one scene (canonical, single batch) and capture the reference output.
    std::printf("core_ep_determinism_test: running (tokens=%u slots=%u)\n", kTokens, kSlots);
    {
        CK(cudaMemset(d_sink, 0, kRows * kHidden * sizeof(float)));
        CK(cudaMemcpy(d_arrival, arrival.data(), arrival.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_route, route.data(), route.size() * sizeof(DestRoute), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sink_token, sink_token.data(), sink_token.size() * sizeof(TokenId), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sink_contrib, sink_contrib.data(), sink_contrib.size() * sizeof(ContribCount), cudaMemcpyHostToDevice));
        uint32_t res = 1u;
        CK(cudaMemset(d_result, 0, sizeof(uint32_t)));
        ConsumeKernel<<<1, 256>>>(d_arrival, d_route, d_sink, 0u, kRows, d_result);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&res, d_result, sizeof(res), cudaMemcpyDeviceToHost));
        Check("consume body runs (single batch)", res == 1u);
        CK(cudaMemset(d_result, 0, sizeof(uint32_t)));
        EmitKernel<<<1, 256>>>(d_sink, d_sink_route, d_sink_token, d_sink_contrib,
                               d_out, d_out_token, d_out_route, d_result);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&res, d_result, sizeof(res), cudaMemcpyDeviceToHost));
        Check("emit body runs", res == 1u);
        out_token_ref.assign(kTokens, TokenId{});
        CK(cudaMemcpy(out_token_ref.data(), d_out_token, out_token_ref.size() * sizeof(TokenId), cudaMemcpyDeviceToHost));
    }
    std::vector<float> ref_out(kTokens * kHidden);
    CK(cudaMemcpy(ref_out.data(), d_out, ref_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Cancellation check: token 0 columns must reduce to exactly 3.0 (ascending order),
    // NOT 0.0 (which is what (1e20 + 3) + -1e20 would give in a wrong order).
    Check("cancellation-sensitive token reduces in slot order (==3.0)",
          ref_out[0] == 3.0f);

    // Reference emit must be exactly 3.0, 0.60000006, 5e-8 across the three tokens.
    const float expected[kTokens] = {3.0f, 0.60000006f, 5e-8f};
    bool expected_ok = true;
    for (uint32_t t = 0; t < kTokens; ++t)
        expected_ok &= (ref_out[t * kHidden] == expected[t]);
    Check("slot-ordered reduction matches reference sum", expected_ok);

    // Shuffled arrival orders + repeated byte equality.
    std::mt19937 rng(12345u);
    bool shuffled_ok = true;
    for (uint32_t trial = 0; trial < 8; ++trial) {
        std::vector<uint32_t> perm(kRows);
        for (uint32_t i = 0; i < kRows; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<float> shuf_arrival(kRows * kWidth);
        std::vector<DestRoute> shuf_route(kRows);
        for (uint32_t i = 0; i < kRows; ++i) {
            for (uint32_t c = 0; c < kWidth; ++c)
                shuf_arrival[i * kWidth + c] = arrival[perm[i] * kWidth + c];
            shuf_route[i] = route[perm[i]];
        }
        CK(cudaMemset(d_sink, 0, kRows * kHidden * sizeof(float)));
        CK(cudaMemcpy(d_arrival, shuf_arrival.data(), shuf_arrival.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_route, shuf_route.data(), shuf_route.size() * sizeof(DestRoute), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_result, 0, sizeof(uint32_t)));
        ConsumeKernel<<<1, 256>>>(d_arrival, d_route, d_sink, 0u, kRows, d_result);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        CK(cudaMemset(d_result, 0, sizeof(uint32_t)));
        EmitKernel<<<1, 256>>>(d_sink, d_sink_route, d_sink_token, d_sink_contrib,
                               d_out, d_out_token, d_out_route, d_result);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<float> out(kTokens * kHidden);
        CK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        shuffled_ok &= (std::memcmp(out.data(), ref_out.data(), out.size() * sizeof(float)) == 0);
    }
    Check("shuffled arrival orders are byte-identical (8 permutations)", shuffled_ok);

    // Multiple batches: split 9 arrivals into 5+4 (and 4+5, and 1+3+5), byte-compare.
    const std::vector<std::vector<std::pair<uint32_t,uint32_t>>> splits = {
        { {0u, 5u}, {5u, kRows} },
        { {0u, 4u}, {4u, kRows} },
        { {0u, 1u}, {1u, 4u}, {4u, kRows} },
    };
    bool batch_ok = true;
    for (const auto& batches : splits) {
        CK(cudaMemset(d_sink, 0, kRows * kHidden * sizeof(float)));
        CK(cudaMemcpy(d_arrival, arrival.data(), arrival.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_route, route.data(), route.size() * sizeof(DestRoute), cudaMemcpyHostToDevice));
        for (const auto& b : batches) {
            uint32_t res = 0u;
            CK(cudaMemset(d_result, 0, sizeof(uint32_t)));
            ConsumeKernel<<<1, 256>>>(d_arrival, d_route, d_sink, b.first, b.second, d_result);
            CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(&res, d_result, sizeof(res), cudaMemcpyDeviceToHost));
            if (res != 1u) { batch_ok = false; break; }
        }
        CK(cudaMemset(d_result, 0, sizeof(uint32_t)));
        EmitKernel<<<1, 256>>>(d_sink, d_sink_route, d_sink_token, d_sink_contrib,
                               d_out, d_out_token, d_out_route, d_result);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<float> out(kTokens * kHidden);
        CK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        batch_ok &= (std::memcmp(out.data(), ref_out.data(), out.size() * sizeof(float)) == 0);
    }
    Check("multiple consume batches are byte-identical", batch_ok);

    // Range: an undeclared (R == 0) expected count must be rejected by emit.
    {
        std::vector<ContribCount> bad_contrib = sink_contrib;
        bad_contrib[0].expected = 0u;
        CK(cudaMemcpy(d_sink_contrib, bad_contrib.data(), bad_contrib.size() * sizeof(ContribCount), cudaMemcpyHostToDevice));
        uint32_t res = 1u;
        CK(cudaMemset(d_result, 0, sizeof(uint32_t)));
        EmitKernel<<<1, 256>>>(d_sink, d_sink_route, d_sink_token, d_sink_contrib,
                               d_out, d_out_token, d_out_route, d_result);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&res, d_result, sizeof(res), cudaMemcpyDeviceToHost));
        Check("emit rejects an undeclared slot count (R==0)", res == 0u);
        CK(cudaMemcpy(d_sink_contrib, sink_contrib.data(), sink_contrib.size() * sizeof(ContribCount), cudaMemcpyHostToDevice));
    }

    // Capacity: a consume arrival pointing past the sink row bound must be rejected.
    {
        std::vector<DestRoute> bad_route = route;
        bad_route[0].batch_id = (uint64_t)N_ROWS_BUFFER;  // out of the slot-major sink
        CK(cudaMemcpy(d_route, bad_route.data(), bad_route.size() * sizeof(DestRoute), cudaMemcpyHostToDevice));
        uint32_t res = 1u;
        CK(cudaMemset(d_result, 0, sizeof(uint32_t)));
        ConsumeKernel<<<1, 256>>>(d_arrival, d_route, d_sink, 0u, kRows, d_result);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&res, d_result, sizeof(res), cudaMemcpyDeviceToHost));
        Check("consume rejects an out-of-capacity sink row (batch_id >= N_ROWS_BUFFER)", res == 0u);
    }

    // Capacity: emit with R such that the last slot row exceeds the sink bound.
    {
        std::vector<ContribCount> bad_contrib = sink_contrib;
        const uint32_t too_many = (N_ROWS_BUFFER / kTokens) + 1u;
        for (auto& cc : bad_contrib) cc.expected = (uint16_t)too_many;
        CK(cudaMemcpy(d_sink_contrib, bad_contrib.data(), bad_contrib.size() * sizeof(ContribCount), cudaMemcpyHostToDevice));
        uint32_t res = 1u;
        CK(cudaMemset(d_result, 0, sizeof(uint32_t)));
        EmitKernel<<<1, 256>>>(d_sink, d_sink_route, d_sink_token, d_sink_contrib,
                               d_out, d_out_token, d_out_route, d_result);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&res, d_result, sizeof(res), cudaMemcpyDeviceToHost));
        Check("emit rejects a slot count exceeding the sink row capacity", res == 0u);
    }

    cudaFree(d_sink); cudaFree(d_arrival); cudaFree(d_route); cudaFree(d_sink_route);
    cudaFree(d_sink_token); cudaFree(d_sink_contrib); cudaFree(d_out);
    cudaFree(d_out_token); cudaFree(d_out_route); cudaFree(d_result);
    std::printf("core_ep_determinism_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}