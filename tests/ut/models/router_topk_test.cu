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
#include <cuda_bf16.h>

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
    if (!body(ctx) && threadIdx.x == 0u) out[0] = -12345.0f;
}

// Mixed-dtype kernel: FP32 norm scale (loader-exact `1+w`), BF16 router/shared
// projection matrices. This is the pairing the FP32-norm fix produces.
__global__ void RunRouterKernelMixed(const float* h1, const float* nw,
                                     const __nv_bfloat16* rw,
                                     const __nv_bfloat16* sw,
                                     float* out, uint32_t rows)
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
    ctx.wt_dtype[1] = DType::BF16;
    ctx.wt_dtype[2] = DType::BF16;
    ctx.out_dtype = DType::F32;
    ctx.n_in = 1u;
    ctx.n_wt = 3u;
    ctx.tl = t;
    tapid::WorkerBodyFn body = WorkerBodyFor(qwen35_122b::op::RouterTopk);
    if (body == nullptr) { out[0] = -12345.0f; return; }
    if (!body(ctx) && threadIdx.x == 0u) out[0] = -12345.0f;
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

// BF16 host helpers: quantize a float vector the way the device stores BF16,
// then widen it back so the CPU reference reads the same values the device does.
static inline std::vector<__nv_bfloat16> quantize_bf16(const std::vector<float>& v)
{
    std::vector<__nv_bfloat16> out(v.size());
    for (size_t i = 0; i < v.size(); i++) out[i] = __nv_bfloat16(v[i]);
    return out;
}
static inline std::vector<float> widen_bf16(const std::vector<__nv_bfloat16>& v)
{
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); i++) out[i] = (float)v[i];
    return out;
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
            double exact_dot = 0.0;
            const float* we = rw + (uint64_t)e * kHidden;
            for (uint32_t c = 0; c < kHidden; c++)
                exact_dot += (double)orow[c] * (double)we[c];
            const float dot = (float)exact_dot;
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
        if (!std::isfinite(a) || !std::isfinite(b)) { max_abs = INFINITY; break; }
        const double d = fabs(a - b);
        max_abs = d > max_abs ? d : max_abs;
        const double rel = fabs(b) > 1e-9 ? d / fabs(b) : d;
        max_rel = rel > max_rel ? rel : max_rel;
    }
    const bool ok = max_abs < 1e-4f && max_rel < 1e-4f;
    printf("  rows=%u max_abs=%g max_rel=%g\n", rows, max_abs, max_rel);
    report("router_topk vs scalar reference (payload+slots)", ok);

    // Slot round-trip: the slots must decode to the same expert ids/weights/payload idx.
    bool slots_ok = true;
    const uint32_t pc = kCarrierPayloads * kHidden;
    for (uint32_t r = 0; r < rows && slots_ok; r++) {
        const float* row = got.data() + (uint64_t)r * kCarrierWidth;
        const float* ref = want.data() + (uint64_t)r * kCarrierWidth;
        for (uint32_t s = 0; s < kCarrierSlots; s++) {
            const uint32_t col = RoutedSlotCol(pc, s);
            const uint32_t e = host_float_as_uint(row[col + ROUTED_SLOT_EXPERT]);
            // This sinusoidal fixture has nearly tied logits (e.g. experts 87
            // and 203 at row 216). CPU/GPU FP32 reduction can swap their rank;
            // routing semantics require the same selected expert set and the
            // correct weight associated with each expert, not CPU rank order.
            uint32_t ref_slot = s;
            if (s < kTopK) {
                ref_slot = kTopK;
                for (uint32_t j = 0; j < kTopK; ++j)
                    if (host_float_as_uint(ref[RoutedSlotCol(pc, j) + ROUTED_SLOT_EXPERT]) == e)
                        ref_slot = j;
                for (uint32_t j = 0; j < s; ++j)
                    if (host_float_as_uint(row[RoutedSlotCol(pc, j) + ROUTED_SLOT_EXPERT]) == e)
                        slots_ok = false;
                if (ref_slot == kTopK) { slots_ok = false; continue; }
            }
            const uint32_t ref_col = RoutedSlotCol(pc, ref_slot);
            if (e != host_float_as_uint(ref[ref_col + ROUTED_SLOT_EXPERT]) ||
                host_float_as_uint(row[col + ROUTED_SLOT_PAYIDX]) !=
                    host_float_as_uint(ref[ref_col + ROUTED_SLOT_PAYIDX]) ||
                fabsf(row[col + ROUTED_SLOT_WEIGHT] - ref[ref_col + ROUTED_SLOT_WEIGHT]) > 1e-4f)
                slots_ok = false;
            const uint8_t pi = (uint8_t)host_float_as_uint(row[col + ROUTED_SLOT_PAYIDX]);
            if (s < kTopK && (e >= kNumExperts || pi != 0u)) slots_ok = false;
            if (s == kSharedSlot && (e != SHARED_EXPERT_ID || pi != 0u)) slots_ok = false;
            if (s == kResidualSlot && (e != EXPERT_SELF || pi != 1u)) slots_ok = false;
        }
    }
    report("routing selected expert set, weights and payload encoding", slots_ok);

    cudaFree(d_h1); cudaFree(d_nw); cudaFree(d_rw); cudaFree(d_sw); cudaFree(d_out);
    return ok && slots_ok;
}

static bool test_router_topk_mixed(uint32_t rows) {
    // FP32 norm scale (loader `float(w) + 1`), BF16 router/shared projections.
    std::vector<float> h1((size_t)rows * kHidden);
    std::vector<float> nw(kHidden);
    std::vector<float> rw_f((size_t)kNumExperts * kHidden), sw_f(kHidden);
    for (uint32_t i = 0; i < h1.size(); i++) h1[i] = sinf((float)i * 0.01f) * 0.5f;
    for (uint32_t i = 0; i < nw.size(); i++) nw[i] = cosf((float)i * 0.013f) * 0.02f + 1.0f;
    for (uint32_t i = 0; i < rw_f.size(); i++) rw_f[i] = sinf((float)i * 0.007f) * 0.03f;
    for (uint32_t i = 0; i < sw_f.size(); i++) sw_f[i] = cosf((float)i * 0.017f) * 0.02f;

    const std::vector<__nv_bfloat16> rw_bf = quantize_bf16(rw_f);
    const std::vector<__nv_bfloat16> sw_bf = quantize_bf16(sw_f);

    float *d_h1, *d_nw, *d_out;
    __nv_bfloat16 *d_rw, *d_sw;
    CK(cudaMalloc(&d_h1, h1.size() * sizeof(float)));
    CK(cudaMalloc(&d_nw, nw.size() * sizeof(float)));
    CK(cudaMalloc(&d_rw, rw_bf.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_sw, sw_bf.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_out, (size_t)rows * kCarrierWidth * sizeof(float)));
    CK(cudaMemcpy(d_h1, h1.data(), h1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_nw, nw.data(), nw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rw, rw_bf.data(), rw_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sw, sw_bf.data(), sw_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    RunRouterKernelMixed<<<1, 256>>>(d_h1, d_nw, d_rw, d_sw, d_out, rows);
    CK(cudaDeviceSynchronize());

    std::vector<float> got((size_t)rows * kCarrierWidth);
    CK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // The device reads BF16 projections, so the reference compares against the
    // exact BF16->FP32 widening of those matrices (norm stays FP32).
    std::vector<float> want((size_t)rows * kCarrierWidth);
    ref_router(h1.data(), nw.data(), widen_bf16(rw_bf).data(),
               widen_bf16(sw_bf).data(), want.data(), rows);

    double max_abs = 0.0, max_rel = 0.0;
    for (uint32_t i = 0; i < got.size(); i++) {
        const double a = got[i], b = want[i];
        if (!std::isfinite(a) || !std::isfinite(b)) { max_abs = INFINITY; break; }
        const double d = fabs(a - b);
        max_abs = d > max_abs ? d : max_abs;
        const double rel = fabs(b) > 1e-9 ? d / fabs(b) : d;
        max_rel = rel > max_rel ? rel : max_rel;
    }
    const bool ok = max_abs < 1e-4f && max_rel < 1e-4f;
    printf("  rows=%u max_abs=%g max_rel=%g (mixed FP32 norm / BF16 projection)\n",
           rows, max_abs, max_rel);
    report("router_topk mixed-dtype FP32 norm + BF16 projection", ok);
    bool slots_ok = true;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t slot = 0; slot < kCarrierSlots; ++slot) {
            const size_t c = (size_t)r * kCarrierWidth + RoutedSlotCol(kCarrierPayloads * kHidden, slot);
            for (uint32_t field : {ROUTED_SLOT_EXPERT, ROUTED_SLOT_PAYIDX})
                slots_ok = slots_ok && host_float_as_uint(got[c + field]) == host_float_as_uint(want[c + field]);
        }
    }
    report("mixed-dtype router exact expert ids and payload slots", slots_ok);

    cudaFree(d_h1); cudaFree(d_nw); cudaFree(d_rw); cudaFree(d_sw); cudaFree(d_out);
    return ok;
}

// A serial FP32 dot loses the small term between two large cancelling terms.
// The eighth selected expert must be 0 (logit ~1), not 8 (logit ~0.5).
static bool test_close_route_cancellation() {
    std::vector<float> h(kHidden, 1.0f), n(kHidden, 1.0f),
        w(kNumExperts * kHidden, 0.0f), shared(kHidden, 0.0f);
    w[0] = 67108864.0f; w[1] = 1.0f; w[2] = -67108864.0f;
    for (uint32_t e=1; e<=7; ++e) w[e*kHidden] = 10.0f + e;
    w[8*kHidden] = 0.5f;
    auto wb = quantize_bf16(w), sb = quantize_bf16(shared);
    float *dh, *dn, *out; __nv_bfloat16 *dw, *ds;
    CK(cudaMalloc(&dh, h.size()*sizeof(float)));
    CK(cudaMalloc(&dn, n.size()*sizeof(float)));
    CK(cudaMalloc(&dw, wb.size()*sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&ds, sb.size()*sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&out, kCarrierWidth*sizeof(float)));
    CK(cudaMemcpy(dh,h.data(),h.size()*sizeof(float),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dn,n.data(),n.size()*sizeof(float),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw,wb.data(),wb.size()*sizeof(__nv_bfloat16),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds,sb.data(),sb.size()*sizeof(__nv_bfloat16),cudaMemcpyHostToDevice));
    RunRouterKernelMixed<<<1,256>>>(dh,dn,dw,ds,out,1);
    CK(cudaDeviceSynchronize());
    std::vector<float> got(kCarrierWidth);
    CK(cudaMemcpy(got.data(),out,got.size()*sizeof(float),cudaMemcpyDeviceToHost));
    const auto eighth = host_float_as_uint(got[RoutedSlotCol(kCarrierPayloads*kHidden,7)]);
    report("cancelling dot retains small term and selects expert 0 over 8", eighth == 0u);
    cudaFree(dh); cudaFree(dn); cudaFree(dw); cudaFree(ds); cudaFree(out);
    return eighth == 0u;
}

int main() {
    int n = 0; cudaGetDeviceCount(&n);
    if (n == 0) { printf("router_topk_test: NO GPU\n"); return 77; }
    cudaSetDevice(0);
    if (!tapid::InitRegistries()) { printf("InitRegistries failed\n"); return 1; }
    test_close_route_cancellation();
    test_router_topk(16);
    test_router_topk(256);
    test_router_topk_mixed(16);
    test_router_topk_mixed(256);
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
