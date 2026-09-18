// expert_ffn_test.cu — standalone correctness test for the expert-FFN kernel cores.
//
// Validates GateUpSwiGLUTile (stage 0) and DownTile (stage 1) against an in-file CPU
// reference. Mirrors scripts/research/eplb_sim/ffn_reference.py math: H = SiLU(X·Wg)⊙(X·Wu),
// Y = H·Wd. No DeviceConfig / daemon needed.
//
// Build + run on the GPU node:
//   make expert-ffn-test ARCH=sm_89
//   ./build/expert_ffn_test
// (or: nvcc -Iinclude -I. -std=c++17 -rdc=true tests/ut/models/expert_ffn_test.cu \
//        models/workerop/common/expert_ffn.cu src/core/shared/registries.cu -o build/expert_ffn_test)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "models/workerop/common/expert_ffn.cuh"

// Build a ThreadLayout from the launch config without linking auxiliary.cu
// (replicates LinearThreadLayout()).
__device__ static inline ThreadLayout MakeLayout()
{
    ThreadLayout t;
    t.linear_id = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x +
                  threadIdx.x;
    t.stride = blockDim.x * blockDim.y * blockDim.z;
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

// Same launcher shape, templated on the storage types (issue #71 step 5).
template <typename TA, typename TB, typename TC>
__global__ void RunGateUpT(const TA* X, const TB* Wg, const TB* Wu, TC* H,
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
    GateUpSwiGLUTileT<TA, TB, TC>(X, Wg, Wu, H, row_beg, row_end, col_beg, col_end, K, N, t);
}

template <typename TA, typename TB, typename TC>
__global__ void RunDownT(const TA* H, const TB* Wd, TC* Y,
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
    DownTileT<TA, TB, TC>(H, Wd, Y, row_beg, row_end, col_beg, col_end, K, N, t);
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

// Host-side float -> bfloat16 with round-to-nearest-even, matching __float2bfloat16.
// The oracle rounds its INPUTS through this before computing in float, so the BF16
// cases below are compared against what BF16 storage can actually represent. A test
// that instead loosened the tolerance would pass on a kernel that dropped the low
// mantissa twice, or converted in the wrong place.
static uint16_t F32ToBf16Bits(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    if ((x & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((x >> 16) | 0x0040u);  // NaN
    const uint32_t rounding_bias = 0x00007fffu + ((x >> 16) & 1u);
    return (uint16_t)((x + rounding_bias) >> 16);
}
static float Bf16BitsToF32(uint16_t b)
{
    uint32_t x = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}
static std::vector<float> RoundToBf16(const std::vector<float>& v)
{
    std::vector<float> r(v.size());
    for (size_t i = 0; i < v.size(); i++) r[i] = Bf16BitsToF32(F32ToBf16Bits(v[i]));
    return r;
}
static std::vector<__nv_bfloat16> ToBf16(const std::vector<float>& v)
{
    std::vector<__nv_bfloat16> r(v.size());
    for (size_t i = 0; i < v.size(); i++) {
        uint16_t bits = F32ToBf16Bits(v[i]);
        std::memcpy(&r[i], &bits, sizeof(bits));
    }
    return r;
}
static std::vector<float> FromBf16(const std::vector<__nv_bfloat16>& v)
{
    std::vector<float> r(v.size());
    for (size_t i = 0; i < v.size(); i++) {
        uint16_t bits;
        std::memcpy(&bits, &v[i], sizeof(bits));
        r[i] = Bf16BitsToF32(bits);
    }
    return r;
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
    // The triple-buffered gateup pipeline stages 72 KB — over the 48 KB
    // default dynamic-smem ceiling on sm_80/89, so opt in before launching.
    cudaError_t attr_err = cudaFuncSetAttribute(
        RunGateUp, cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)EXPERT_FFN_GATEUP_SMEM_BYTES);
    if (attr_err != cudaSuccess) {
        printf("gateup smem opt-in failed: %s\n", cudaGetErrorString(attr_err));
        return 2;
    }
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

    bool ok = (he < tol) && (ye < tol);

    // ---- Issue #71 step 5: BF16 storage paths ----
    // Each case is compared against an oracle fed the SAME bf16-rounded inputs, so the
    // tolerance stays at the FP32 level instead of being widened to hide conversion bugs.
    // A kernel that rounded twice, or converted after accumulating, fails these.
    {
        const std::vector<float> Wg_r = RoundToBf16(Wg), Wu_r = RoundToBf16(Wu),
                                 Wd_r = RoundToBf16(Wd);
        const std::vector<__nv_bfloat16> Wg_b = ToBf16(Wg), Wu_b = ToBf16(Wu),
                                         Wd_b = ToBf16(Wd);
        __nv_bfloat16 *dWgb = ToDevice(Wg_b), *dWub = ToDevice(Wu_b), *dWdb = ToDevice(Wd_b);

        // Case A: BF16 weights, FP32 activations — the Qwen pairing (weights dominate memory).
        std::vector<float> H_ref_a((size_t)M * d_ffn), Y_ref_a((size_t)M * d_model);
        GateUpCPU(X, Wg_r, Wu_r, H_ref_a, M, d_model, d_ffn);
        DownCPU(H_ref_a, Wd_r, Y_ref_a, M, d_ffn, d_model);

        cudaMemset(dH, 0, (size_t)M * d_ffn * sizeof(float));
        cudaMemset(dY, 0, (size_t)M * d_model * sizeof(float));
        // Reserve only what the instantiation stages, not the FP32 max: if the tile
        // were secretly widened to FP32 in shared memory, this launch would be short
        // and the case would fault or corrupt rather than quietly pass.
        RunGateUpT<float, __nv_bfloat16, float>
            <<<NTiles(M, d_ffn), block,
               ExpertFfnGateUpSmemBytes<float, __nv_bfloat16>()>>>(
                dX, dWgb, dWub, dH, M, d_model, d_ffn);
        RunDownT<float, __nv_bfloat16, float>
            <<<NTiles(M, d_model), block,
               ExpertFfnDownSmemBytes<float, __nv_bfloat16>()>>>(
                dH, dWdb, dY, M, d_ffn, d_model);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            printf("CUDA error (bf16 weights): %s\n", cudaGetErrorString(cudaGetLastError()));
            return 2;
        }
        std::vector<float> H_a((size_t)M * d_ffn), Y_a((size_t)M * d_model);
        cudaMemcpy(H_a.data(), dH, H_a.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(Y_a.data(), dY, Y_a.size() * sizeof(float), cudaMemcpyDeviceToHost);
        const float hea = MaxAbsErr(H_ref_a, H_a), yea = MaxAbsErr(Y_ref_a, Y_a);
        printf("BF16 weights   GateUp max|err| = %.3e   Down max|err| = %.3e   (tol %.1e)\n",
               hea, yea, tol);
        ok = ok && (hea < tol) && (yea < tol);

        // Case B: everything BF16. H round-trips through BF16 storage between the stages,
        // so the oracle rounds H too — that intermediate narrowing is real, not error.
        std::vector<float> X_r = RoundToBf16(X);
        std::vector<float> H_ref_b((size_t)M * d_ffn), Y_ref_b((size_t)M * d_model);
        GateUpCPU(X_r, Wg_r, Wu_r, H_ref_b, M, d_model, d_ffn);
        H_ref_b = RoundToBf16(H_ref_b);
        DownCPU(H_ref_b, Wd_r, Y_ref_b, M, d_ffn, d_model);
        Y_ref_b = RoundToBf16(Y_ref_b);

        const std::vector<__nv_bfloat16> X_b = ToBf16(X);
        __nv_bfloat16* dXb = ToDevice(X_b);
        __nv_bfloat16 *dHb = nullptr, *dYb = nullptr;
        cudaMalloc(&dHb, (size_t)M * d_ffn * sizeof(__nv_bfloat16));
        cudaMalloc(&dYb, (size_t)M * d_model * sizeof(__nv_bfloat16));
        cudaMemset(dHb, 0, (size_t)M * d_ffn * sizeof(__nv_bfloat16));
        cudaMemset(dYb, 0, (size_t)M * d_model * sizeof(__nv_bfloat16));
        RunGateUpT<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>
            <<<NTiles(M, d_ffn), block,
               ExpertFfnGateUpSmemBytes<__nv_bfloat16, __nv_bfloat16>()>>>(
                dXb, dWgb, dWub, dHb, M, d_model, d_ffn);
        RunDownT<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>
            <<<NTiles(M, d_model), block,
               ExpertFfnDownSmemBytes<__nv_bfloat16, __nv_bfloat16>()>>>(
                dHb, dWdb, dYb, M, d_ffn, d_model);
        // All-BF16 stages exactly half the FP32 tile. Asserted, not assumed: this is
        // the claim that separates "BF16 in HBM" from "BF16 through the hierarchy".
        static_assert(ExpertFfnGateUpSmemBytes<__nv_bfloat16, __nv_bfloat16>() * 2 ==
                          ExpertFfnGateUpSmemBytes<float, float>(),
                      "BF16 staging must be half the FP32 staging");
        static_assert(ExpertFfnGateUpSmemBytes<float, float>() ==
                          EXPERT_FFN_GATEUP_SMEM_BYTES,
                      "FP32 instantiation must match the legacy sizing constant");
        if (cudaDeviceSynchronize() != cudaSuccess) {
            printf("CUDA error (all bf16): %s\n", cudaGetErrorString(cudaGetLastError()));
            return 2;
        }
        std::vector<__nv_bfloat16> H_bh((size_t)M * d_ffn), Y_bh((size_t)M * d_model);
        cudaMemcpy(H_bh.data(), dHb, H_bh.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        cudaMemcpy(Y_bh.data(), dYb, Y_bh.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        const std::vector<float> H_b = FromBf16(H_bh), Y_b = FromBf16(Y_bh);
        // One BF16 ulp at this magnitude, plus accumulation-order slack. The values here are
        // ~1e-2, and BF16 has 8 mantissa bits, so a representable result is within ~4e-5.
        const float bf_tol = 5e-4f;
        const float heb = MaxAbsErr(H_ref_b, H_b), yeb = MaxAbsErr(Y_ref_b, Y_b);
        printf("BF16 all       GateUp max|err| = %.3e   Down max|err| = %.3e   (tol %.1e)\n",
               heb, yeb, bf_tol);
        ok = ok && (heb < bf_tol) && (yeb < bf_tol);

        // The storage really is 2 bytes/element — otherwise "BF16" is just a name.
        static_assert(sizeof(__nv_bfloat16) == 2, "bf16 storage must be 2 bytes");

        cudaFree(dWgb); cudaFree(dWub); cudaFree(dWdb);
        cudaFree(dXb); cudaFree(dHb); cudaFree(dYb);
    }

    printf("expert_ffn_test: %s  (M=%u d_model=%u d_ffn=%u)\n",
           ok ? "PASS" : "FAIL", M, d_model, d_ffn);

    cudaFree(dX); cudaFree(dWg); cudaFree(dWu); cudaFree(dWd);
    cudaFree(dH); cudaFree(dY);
    return ok ? 0 : 1;
}
