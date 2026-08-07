// GPU gate prepared for the Qwen3.6 RMSNorm client. It bypasses the full
// daemon allocation footprint but uses the real registered WorkerBody table.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <cuda_runtime.h>

#include "sop_registry.cuh"       // test harness may inspect private registry storage
#include "tapid/registry.cuh"
#include "tapid/worker_op.cuh"

#include "qwen36_ids.cuh"
#include "qwen36_profile.cuh"

__global__ void RunRmsNorm(
    const float* input, const float* scale, float* output,
    uint32_t rows, uint32_t width, uint32_t* body_ok)
{
    tapid::WorkerBodyFn body = WorkerBodyFor(qwen36::RmsNorm);
    if (body == nullptr) {
        if (threadIdx.x == 0) *body_ok = 0u;
        return;
    }
    tapid::TileCtx ctx{};
    ctx.row_beg = 0u;
    ctx.row_end = rows;
    ctx.col_beg = 0u;
    ctx.col_end = width;
    ctx.K = width;
    ctx.N = width;
    ctx.in_stride = width;
    ctx.out_stride = width;
    ctx.weight_stride = width;
    ctx.in_[0] = input;
    ctx.wt_[0] = scale;
    ctx.out_ = output;
    ctx.n_in = 1u;
    ctx.n_wt = 1u;
    ctx.params.norm = NormParams{width, qwen36::kRmsNormEpsilon, 0u, 0u};
    ctx.tl.linear_id = threadIdx.x;
    ctx.tl.x = threadIdx.x;
    ctx.tl.y = 0u;
    ctx.tl.stride = blockDim.x;
    const bool ok = body(ctx);
    if (threadIdx.x == 0) *body_ok = ok ? 1u : 0u;
}

int main()
{
    int n_devices = 0;
    if (cudaGetDeviceCount(&n_devices) != cudaSuccess || n_devices == 0) {
        std::printf("qwen36_rmsnorm_gpu_test: SKIP (no CUDA device)\n");
        return 0;
    }
    cudaSetDevice(0);
    if (!tapid::InitRegistries()) {
        std::fprintf(stderr, "InitRegistries failed\n");
        return 1;
    }

    constexpr uint32_t kRows = 37u;
    constexpr uint32_t kWidth = qwen36::kHiddenSize;
    const size_t n = (size_t)kRows * kWidth;
    std::vector<float> input(n), scale(kWidth), expected(n), actual(n);
    for (uint32_t c = 0u; c < kWidth; c++) scale[c] = 0.75f + 0.5f * (float)c / kWidth;
    for (uint32_t r = 0u; r < kRows; r++) {
        double square_sum = 0.0;
        for (uint32_t c = 0u; c < kWidth; c++) {
            const float value = std::sin(0.013f * (float)(r + 1u)) +
                                std::cos(0.0017f * (float)(c + 3u));
            input[(size_t)r * kWidth + c] = value;
            square_sum += (double)value * value;
        }
        const double inv_rms = 1.0 / std::sqrt(square_sum / kWidth + qwen36::kRmsNormEpsilon);
        for (uint32_t c = 0u; c < kWidth; c++) {
            expected[(size_t)r * kWidth + c] =
                (float)(input[(size_t)r * kWidth + c] * inv_rms * scale[c]);
        }
    }

    float *d_input = nullptr, *d_scale = nullptr, *d_output = nullptr;
    uint32_t* d_ok = nullptr;
    cudaMalloc(&d_input, n * sizeof(float));
    cudaMalloc(&d_scale, kWidth * sizeof(float));
    cudaMalloc(&d_output, n * sizeof(float));
    cudaMalloc(&d_ok, sizeof(uint32_t));
    cudaMemcpy(d_input, input.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scale, scale.data(), kWidth * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, n * sizeof(float));
    cudaMemset(d_ok, 0, sizeof(uint32_t));

    RunRmsNorm<<<1, N_THREADS_PER_WORKER>>>(
        d_input, d_scale, d_output, kRows, kWidth, d_ok);
    const cudaError_t launch_status = cudaDeviceSynchronize();
    uint32_t body_ok = 0u;
    cudaMemcpy(&body_ok, d_ok, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(actual.data(), d_output, n * sizeof(float), cudaMemcpyDeviceToHost);

    double max_abs = 0.0;
    double max_rel = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double abs_err = std::abs((double)actual[i] - expected[i]);
        const double rel_err = abs_err / std::max(1.0e-8, std::abs((double)expected[i]));
        max_abs = std::max(max_abs, abs_err);
        max_rel = std::max(max_rel, rel_err);
    }

    cudaFree(d_ok);
    cudaFree(d_output);
    cudaFree(d_scale);
    cudaFree(d_input);

    const bool pass = launch_status == cudaSuccess && body_ok == 1u &&
                      max_abs <= 2.0e-4 && max_rel <= 2.0e-4;
    std::printf("qwen36_rmsnorm_gpu_test: %s max_abs=%.8g max_rel=%.8g\n",
                pass ? "PASS" : "FAIL", max_abs, max_rel);
    return pass ? 0 : 1;
}
