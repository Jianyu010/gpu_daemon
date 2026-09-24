// router_topk_test.cu — G2.0 · router_topk body vs torch reference.
//
// Standalone single-shot build (no daemon objects). Runs the router_topk body
// (registered via InitRegistries) against a CPU reference that mirrors
// transformers.models.qwen3_5_moe.Qwen3_5MoeTopKRouter.forward + RMSNorm +
// shared gate + routed-carrier write, all in FP32.
//
// Build + run:
//   make router-topk-test ARCH=sm_89
//   ./build/router_topk_test

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

#include <cuda_runtime.h>

#include "core/shared/capacity.cuh"
#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/shared/data_substrate.cuh"
#include "core/shared/routed_carrier.cuh"
#include "core/device_side/worker/func_registry.cuh"
#include "tapid/worker_op.cuh"
#include "tapid/registry.cuh"
#include "models/model_assembly/qwen3_5_122b_moe/model_spec.cuh"

__constant__ DeviceConfig d_config;

using namespace qwen35_122b;

static int g_pass = 0, g_fail = 0;
static void report(const char* name, bool ok) {
    printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) g_pass++; else g_fail++;
}

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    return false; } } while (0)

__global__ void RunRouterKernel(const float* h1, const float* nw, const float* rw,
                                const float* sw, float* out, uint32_t rows)
{
    const ThreadLayout t{threadIdx.x, blockDim.x};
    tapid::TileCtx ctx{};
    ctx.row_beg = 0u;
    ctx.row_end = rows;
    ctx.col_beg = 0u;
    ctx.col_end = kCarrierWidth;
    ctx.K = kHidden;
    ctx.N = kCarrierWidth;
    ctx.in_stride = kHidden;
    ctx.out_stride = kCarrierWidth;
    ctx.weight_stride = kHidden;
    ctx.in_[0] = h1;
    ctx.wt_[0] = nw;
    ctx.wt_[1] = rw;
    ctx.wt_[2] = sw;
    ctx.out_ = out;
    ctx.in_dtype = DType::F32;
    ctx.wt_dtype[0] = DType::F32;
    ctx.wt_dtype[1] = DType::F32;
    ctx.wt_dtype[2] = DType::F32;
    ctx.out_dtype = DType::F32;
    ctx.n_in = 1u;
    ctx.n_wt = 3u;
    ctx.tl = t;
    tapid::WorkerBodyFn body = WorkerBodyFor(qwen35_122b::op::RouterTopk);
    if (body == nullptr) { out[0] = -12345.0f; return; }
    body(ctx);
}

// Host-side slot writer mirroring the device WriteRouteSlot (bit-pattern store).
static inline float host_uint_as_float(uint32_t u) {
    float f; memcpy(&f, &u, sizeof(f)); return f;
}
static inline uint32_t host_float_as_uint(float f) {
    uint32_t u; memcpy(&u, &f, sizeof(u)); return u;
}
static void WriteRouteSlotHost(float* row, uint32_t col, uint32_t expert, float w, uint8_t pi)
{
    row[col + ROUTED_SLOT_EXPERT] = host_uint_as_float(expert);
    row[col + ROUTED_SLOT_WEIGHT] = w;
    row[col + ROUTED_SLOT_PAYIDX] = host_uint_as_float((uint32_t)pi);
}

// CPU reference — mirrors the HF forward exactly (FP32).
static void ref_router(const float* h1, const float* nw, const float* rw,
                       const float* sw, float* out, uint32_t rows)
{
    const uint32_t pc = kCarrierPayloads * kHidden;
    for (uint32_t r = 0; r < rows; r++) {
        const float* hr = h1 + (uint64_t)r * kHidden;
        float* orow = out + (uint64_t)r * kCarrierWidth;

        float sum_sq = 0.0f;
        for (uint32_t c = 0; c < kHidden; c++) sum_sq += hr[c] * hr[c];
        const float inv_rms = rsqrtf(sum_sq / (float)kHidden + kRmsNormEps);

        // payload 0 = x_norm, payload 1 = h1
        for (uint32_t c = 0; c < kHidden; c++) {
            const float x = hr[c] * inv_rms * nw[c];
            orow[c] = x;
            orow[kHidden + c] = hr[c];
        }

        // router logits + top-8 by logit
        float top_val[kTopK], top_id[kTopK];
        for (uint32_t i = 0; i < kTopK; i++) { top_val[i] = -INFINITY; top_id[i] = 0u; }
        for (uint32_t e = 0; e < kNumExperts; e++) {
            float dot = 0.0f;
            const float* we = rw + (uint64_t)e * kHidden;
            for (uint32_t c = 0; c < kHidden; c++) dot += orow[c] * we[c];
            for (uint32_t i = 0; i < kTopK; i++) {
                if (dot > top_val[i]) {
                    for (uint32_t j = kTopK - 1u; j > i; j--) { top_val[j] = top_val[j-1u]; top_id[j] = top_id[j-1u]; }
                    top_val[i] = dot; top_id[i] = e;
                    break;
                }
            }
        }
        const float m = top_val[0];
        float denom = 0.0f;
        for (uint32_t i = 0; i < kTopK; i++) denom += expf(top_val[i] - m);
        for (uint32_t i = 0; i < kTopK; i++) {
            const float w = expf(top_val[i] - m) / denom;
            WriteRouteSlotHost(orow, RoutedSlotCol(pc, i), top_id[i], w, 0u);
        }
        // shared gate
        float sg = 0.0f;
        for (uint32_t c = 0; c < kHidden; c++) sg += orow[c] * sw[c];
        const float g = 1.0f / (1.0f + expf(-sg));
        WriteRouteSlotHost(orow, RoutedSlotCol(pc, kSharedSlot), SHARED_EXPERT_ID, g, 0u);
        WriteRouteSlotHost(orow, RoutedSlotCol(pc, kResidualSlot), EXPERT_SELF, 1.0f, 1u);
    }
}

static bool test_router_topk(uint32_t rows) {
    std::vector<float> h1((size_t)rows * kHidden);
    std::vector<float> nw(kHidden), rw((size_t)kNumExperts * kHidden), sw(kHidden);
    for (uint32_t i = 0; i < h1.size(); i++) h1[i] = sinf((float)i * 0.01f) * 0.5f;
    for (uint32_t i = 0; i < nw.size(); i++) nw[i] = cosf((float)i * 0.013f) * 0.02f;
    for (uint32_t i = 0; i < rw.size(); i++) rw[i] = sinf((float)i * 0.007f) * 0.03f;
    for (uint32_t i = 0; i < sw.size(); i++) sw[i] = cosf((float)i * 0.017f) * 0.02f;

    float *d_h1, *d_nw, *d_rw, *d_sw, *d_out;
    CK(cudaMalloc(&d_h1, h1.size() * sizeof(float)));
    CK(cudaMalloc(&d_nw, nw.size() * sizeof(float)));
    CK(cudaMalloc(&d_rw, rw.size() * sizeof(float)));
    CK(cudaMalloc(&d_sw, sw.size() * sizeof(float)));
    CK(cudaMalloc(&d_out, (size_t)rows * kCarrierWidth * sizeof(float)));
    CK(cudaMemcpy(d_h1, h1.data(), h1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_nw, nw.data(), nw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rw, rw.data(), rw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sw, sw.data(), sw.size() * sizeof(float), cudaMemcpyHostToDevice));

    RunRouterKernel<<<1, 256>>>(d_h1, d_nw, d_rw, d_sw, d_out, rows);
    CK(cudaDeviceSynchronize());

    std::vector<float> got((size_t)rows * kCarrierWidth);
    CK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> want((size_t)rows * kCarrierWidth);
    ref_router(h1.data(), nw.data(), rw.data(), sw.data(), want.data(), rows);

    double max_abs = 0.0, max_rel = 0.0;
    for (uint32_t i = 0; i < got.size(); i++) {
        const double a = got[i], b = want[i];
        const double d = fabs(a - b);
        max_abs = d > max_abs ? d : max_abs;
        const double rel = fabs(b) > 1e-9 ? d / fabs(b) : d;
        max_rel = rel > max_rel ? rel : max_rel;
    }
    const bool ok = max_abs < 1e-4f && max_rel < 1e-4f;
    printf("  rows=%u max_abs=%g max_rel=%g\n", rows, max_abs, max_rel);
    report("router_topk vs torch reference (payload+slots)", ok);

    // Slot round-trip: the slots must decode to the same expert ids/weights/payload idx.
    bool slots_ok = true;
    const uint32_t pc = kCarrierPayloads * kHidden;
    for (uint32_t r = 0; r < rows && slots_ok; r++) {
        const float* row = want.data() + (uint64_t)r * kCarrierWidth;
        for (uint32_t s = 0; s < kCarrierSlots; s++) {
            const uint32_t col = RoutedSlotCol(pc, s);
            const uint32_t e = host_float_as_uint(row[col + ROUTED_SLOT_EXPERT]);
            const uint8_t pi = (uint8_t)host_float_as_uint(row[col + ROUTED_SLOT_PAYIDX]);
            if (s < kTopK && (e >= kNumExperts || pi != 0u)) slots_ok = false;
            if (s == kSharedSlot && (e != SHARED_EXPERT_ID || pi != 0u)) slots_ok = false;
            if (s == kResidualSlot && (e != EXPERT_SELF || pi != 1u)) slots_ok = false;
        }
    }
    report("routing slot expert/payload encoding", slots_ok);

    cudaFree(d_h1); cudaFree(d_nw); cudaFree(d_rw); cudaFree(d_sw); cudaFree(d_out);
    return ok && slots_ok;
}

int main() {
    int n = 0; cudaGetDeviceCount(&n);
    if (n == 0) { printf("router_topk_test: NO GPU\n"); return 0; }
    cudaSetDevice(0);
    if (!tapid::InitRegistries()) { printf("InitRegistries failed\n"); return 1; }
    if (WorkerBodyFor(qwen35_122b::op::RouterTopk) == nullptr) {
        printf("router_topk body not registered\n"); return 1;
    }
    test_router_topk(16);
    test_router_topk(256);
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
