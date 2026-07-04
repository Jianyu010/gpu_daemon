// expert_ffn_test.cu — standalone correctness test for the expert-FFN kernel cores.
//
// Validates GateUpSwiGLUTile (stage 0) and DownTile (stage 1) against an in-file CPU
// reference. Mirrors scripts/eplb_sim/ffn_reference.py math: H = SiLU(X·Wg)⊙(X·Wu),
// Y = H·Wd. No DeviceConfig / daemon needed.
//
// Build + run on the GPU node:
//   make expert-ffn-test ARCH=sm_89
//   ./build/expert_ffn_test
// (or: nvcc -I include -std=c++17 -rdc=true tests/expert_ffn_test.cu \
//        src/kernels/expert_ffn.cu -o build/expert_ffn_test)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "kernels/expert_ffn.cuh"

// Build a ThreadLayout from the launch config without linking auxiliary.cu
// (replicates LinearThreadLayout()).
__device__ static inline ThreadLayout MakeLayout()
{
    ThreadLayout t;
    t.x = threadIdx.x;
    t.y = threadIdx.y;
    t.linear_id = threadIdx.y * blockDim.x + threadIdx.x;
    t.stride = blockDim.x * blockDim.y;
    return t;
}

// One block per output tile (blockIdx.x = tile id), 16×16 threads (256), like a worker.
__global__ void RunGateUp(const float* X, const float* Wg, const float* Wu, float* H,
                          uint32_t M, uint32_t K, uint32_t N)
{
    const ThreadLayout t = MakeLayout();
    const uint32_t tiles_per_row = (N + COL_DIM_PER_BLOCK - 1) / COL_DIM_PER_BLOCK;
    const uint32_t rt = blockIdx.x / tiles_per_row;
    const uint32_t ct = blockIdx.x % tiles_per_row;
    const uint32_t row_beg = rt * ROW_DIM_PER_BLOCK;
    const uint32_t col_beg = ct * COL_DIM_PER_BLOCK;
    if (row_beg >= M || col_beg >= N) return;
    const uint32_t row_end = min(row_beg + (uint32_t)ROW_DIM_PER_BLOCK, M);
    const uint32_t col_end = min(col_beg + (uint32_t)COL_DIM_PER_BLOCK, N);
    GateUpSwiGLUTile(X, Wg, Wu, H, row_beg, row_end, col_beg, col_end, K, N, t);
}

__global__ void RunDown(const float* H, const float* Wd, float* Y,
                        uint32_t M, uint32_t K, uint32_t N)
{
    const ThreadLayout t = MakeLayout();
    const uint32_t tiles_per_row = (N + COL_DIM_PER_BLOCK - 1) / COL_DIM_PER_BLOCK;
    const uint32_t rt = blockIdx.x / tiles_per_row;
    const uint32_t ct = blockIdx.x % tiles_per_row;
    const uint32_t row_beg = rt * ROW_DIM_PER_BLOCK;
    const uint32_t col_beg = ct * COL_DIM_PER_BLOCK;
    if (row_beg >= M || col_beg >= N) return;
    const uint32_t row_end = min(row_beg + (uint32_t)ROW_DIM_PER_BLOCK, M);
    const uint32_t col_end = min(col_beg + (uint32_t)COL_DIM_PER_BLOCK, N);
    DownTile(H, Wd, Y, row_beg, row_end, col_beg, col_end, K, N, t);
}

// ---------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------
static float SiluCPU(float g) { return g / (1.f + std::exp(-g)); }

static void GateUpCPU(const std::vector<float>& X, const std::vector<float>& Wg,
                      const std::vector<float>& Wu, std::vector<float>& H,
                      uint32_t M, uint32_t K, uint32_t N)
{
    for (uint32_t m = 0; m < M; m++)
        for (uint32_t n = 0; n < N; n++) {
            float g = 0.f, u = 0.f;
            for (uint32_t k = 0; k < K; k++) {
                g += X[m * K + k] * Wg[k * N + n];
                u += X[m * K + k] * Wu[k * N + n];
            }
            H[m * N + n] = SiluCPU(g) * u;
        }
}

static void DownCPU(const std::vector<float>& H, const std::vector<float>& Wd,
                    std::vector<float>& Y, uint32_t M, uint32_t K, uint32_t N)
{
    for (uint32_t m = 0; m < M; m++)
        for (uint32_t n = 0; n < N; n++) {
            float acc = 0.f;
            for (uint32_t k = 0; k < K; k++) acc += H[m * K + k] * Wd[k * N + n];
            Y[m * N + n] = acc;
        }
}

// Deterministic small fill in [-0.06, 0.06], distinct per matrix via salt.
static void Fill(std::vector<float>& v, uint32_t rows, uint32_t cols, int salt)
{
    v.resize((size_t)rows * cols);
    for (size_t i = 0; i < v.size(); i++) {
        int h = (int)((i * 1103515245u + 12345u + (uint32_t)salt * 2654435761u) % 101);
        v[i] = (h - 50) * 0.0012f;
    }
}

static float MaxAbsErr(const std::vector<float>& a, const std::vector<float>& b)
{
    float e = 0.f;
    for (size_t i = 0; i < a.size(); i++) e = std::max(e, std::fabs(a[i] - b[i]));
    return e;
}

template <typename T>
static T* ToDevice(const std::vector<T>& h)
{
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

static uint32_t NTiles(uint32_t M, uint32_t N)
{
    uint32_t tr = (M + ROW_DIM_PER_BLOCK - 1) / ROW_DIM_PER_BLOCK;
    uint32_t tc = (N + COL_DIM_PER_BLOCK - 1) / COL_DIM_PER_BLOCK;
    return tr * tc;
}

int main()
{
    // Dimensions chosen to exercise multi-tile + partial-tile edges in both stages.
    const uint32_t M = 130;       // tokens (2 row tiles: 128 + 2)
    const uint32_t d_model = 80;  // stage-0 K, stage-1 N
    const uint32_t d_ffn = 140;   // stage-0 N (2 col tiles: 128 + 12), stage-1 K

    std::vector<float> X, Wg, Wu, Wd;
    Fill(X, M, d_model, 1);
    Fill(Wg, d_model, d_ffn, 2);
    Fill(Wu, d_model, d_ffn, 3);
    Fill(Wd, d_ffn, d_model, 4);

    // CPU reference.
    std::vector<float> H_ref((size_t)M * d_ffn), Y_ref((size_t)M * d_model);
    GateUpCPU(X, Wg, Wu, H_ref, M, d_model, d_ffn);
    DownCPU(H_ref, Wd, Y_ref, M, d_ffn, d_model);

    // GPU.
    float *dX = ToDevice(X), *dWg = ToDevice(Wg), *dWu = ToDevice(Wu), *dWd = ToDevice(Wd);
    float *dH = nullptr, *dY = nullptr;
    cudaMalloc(&dH, (size_t)M * d_ffn * sizeof(float));
    cudaMalloc(&dY, (size_t)M * d_model * sizeof(float));

    const dim3 block(16, 16);
    RunGateUp<<<NTiles(M, d_ffn), block, EXPERT_FFN_GATEUP_SMEM_BYTES>>>(
        dX, dWg, dWu, dH, M, d_model, d_ffn);
    RunDown<<<NTiles(M, d_model), block, EXPERT_FFN_DOWN_SMEM_BYTES>>>(
        dH, dWd, dY, M, d_ffn, d_model);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        return 2;
    }

    std::vector<float> H_gpu((size_t)M * d_ffn), Y_gpu((size_t)M * d_model);
    cudaMemcpy(H_gpu.data(), dH, H_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(Y_gpu.data(), dY, Y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

    const float he = MaxAbsErr(H_ref, H_gpu);
    const float ye = MaxAbsErr(Y_ref, Y_gpu);
    const float tol = 1e-3f;
    printf("GateUpSwiGLU  max|err| = %.3e   (tol %.1e)\n", he, tol);
    printf("Down          max|err| = %.3e   (tol %.1e)\n", ye, tol);

    const bool ok = (he < tol) && (ye < tol);
    printf("expert_ffn_test: %s  (M=%u d_model=%u d_ffn=%u)\n",
           ok ? "PASS" : "FAIL", M, d_model, d_ffn);

    cudaFree(dX); cudaFree(dWg); cudaFree(dWu); cudaFree(dWd);
    cudaFree(dH); cudaFree(dY);
    return ok ? 0 : 1;
}
