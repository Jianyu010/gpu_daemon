// expert_weights_test.cu — C-EP1 · ExpertWeightTable resolution gate (spec §8.5).
//
// Standalone single-shot build (no daemon objects). Exercises the MoE expert
// weight table contract: per-(layer, expert) slot packing, the shared-expert
// slot (id == MAX_EXPERTS_PER_LAYER == 256), and miss behaviour (unbound slot,
// out-of-range layer/expert). Admission/tiling is a JobIssuer concern and is NOT
// tested here.
//
// Build + run:
//   make expert-weights-test ARCH=sm_89
//   ./build/expert_weights_test

#include <cstdio>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>
#include <cuda/atomic>

#include "core/shared/capacity.cuh"
#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/shared/data_substrate.cuh"

// The substrate header's d_config-backed resolve wrapper needs a constant bundle;
// this standalone gate links no daemon object, so a zero-initialized copy is fine.
__constant__ DeviceConfig d_config;

static int g_pass = 0, g_fail = 0;
static void report(const char* name, bool ok) {
    printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) g_pass++; else g_fail++;
}

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    return false; } } while (0)

// Resolve (layer, expert) through the table and write the entry (or the miss
// sentinel) to out[slot].
__global__ void resolve_kernel(const ExpertWeightTable* table,
                               const uint32_t* layer, const uint32_t* expert,
                               uint64_t* gate_out, uint64_t* down_out,
                               uint16_t* dtype_out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const ExpertWeightEntry e = ResolveExpertWeightEntry(table, layer[i], expert[i]);
    gate_out[i] = e.gate_up;
    down_out[i] = e.down;
    dtype_out[i] = (uint16_t)e.dtype;
}

static bool test_resolve() {
    // Build a table with three entries: routed expert 5 on layer 0, routed expert
    // 255 on layer 3, and the shared expert (256) on layer 3. Leave everything
    // else unbound.
    void* d_gate_0 = nullptr; void* d_down_0 = nullptr;
    void* d_gate_1 = nullptr; void* d_down_1 = nullptr;
    void* d_gate_s = nullptr; void* d_down_s = nullptr;
    CK(cudaMalloc(&d_gate_0, 4096)); CK(cudaMalloc(&d_down_0, 4096));
    CK(cudaMalloc(&d_gate_1, 4096)); CK(cudaMalloc(&d_down_1, 4096));
    CK(cudaMalloc(&d_gate_s, 4096)); CK(cudaMalloc(&d_down_s, 4096));

    ExpertWeightTable h{};
    for (uint32_t l = 0; l < (uint32_t)MAX_LAYERS; l++)
        for (uint32_t e = 0; e <= (uint32_t)MAX_EXPERTS_PER_LAYER; e++)
            h.local_slot[l][e] = EXPERT_SLOT_UNBOUND;

    uint32_t slot = 0;
    h.local_slot[0][5] = slot;     h.entry[slot++] = ExpertWeightEntry{(uint64_t)d_gate_0, (uint64_t)d_down_0, DType::BF16};
    h.local_slot[3][255] = slot;   h.entry[slot++] = ExpertWeightEntry{(uint64_t)d_gate_1, (uint64_t)d_down_1, DType::F32};
    h.local_slot[3][256] = slot;   h.entry[slot++] = ExpertWeightEntry{(uint64_t)d_gate_s, (uint64_t)d_down_s, DType::BF16};
    const uint32_t used_slots = slot;

    ExpertWeightTable* d_table = nullptr;
    CK(cudaMalloc(&d_table, sizeof(ExpertWeightTable)));
    CK(cudaMemcpy(d_table, &h, sizeof(ExpertWeightTable), cudaMemcpyHostToDevice));

    // Cases: (layer, expert, expect_hit, expect_gate, expect_down, expect_dtype)
    struct Case { uint32_t layer, expert; bool hit; uint64_t gate, down; uint16_t dtype; };
    const std::vector<Case> cases = {
        {0, 5, true, (uint64_t)d_gate_0, (uint64_t)d_down_0, (uint16_t)DType::BF16},
        {3, 255, true, (uint64_t)d_gate_1, (uint64_t)d_down_1, (uint16_t)DType::F32},
        {3, 256, true, (uint64_t)d_gate_s, (uint64_t)d_down_s, (uint16_t)DType::BF16},
        {0, 6, false, 0, 0, (uint16_t)DType::F32},      // unbound routed
        {2, 256, false, 0, 0, (uint16_t)DType::F32},    // unbound shared
        {64, 0, false, 0, 0, (uint16_t)DType::F32},     // layer out of range
        {0, 257, false, 0, 0, (uint16_t)DType::F32},    // expert out of range
    };
    const uint32_t n = (uint32_t)cases.size();
    std::vector<uint32_t> h_layer(n), h_expert(n);
    for (uint32_t i = 0; i < n; i++) { h_layer[i] = cases[i].layer; h_expert[i] = cases[i].expert; }

    uint32_t *d_layer = nullptr, *d_expert = nullptr;
    uint64_t *d_gate_out = nullptr, *d_down_out = nullptr;
    uint16_t *d_dtype_out = nullptr;
    CK(cudaMalloc(&d_layer, n * sizeof(uint32_t)));
    CK(cudaMalloc(&d_expert, n * sizeof(uint32_t)));
    CK(cudaMalloc(&d_gate_out, n * sizeof(uint64_t)));
    CK(cudaMalloc(&d_down_out, n * sizeof(uint64_t)));
    CK(cudaMalloc(&d_dtype_out, n * sizeof(uint16_t)));
    CK(cudaMemcpy(d_layer, h_layer.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_expert, h_expert.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));

    resolve_kernel<<<1, 32>>>(d_table, d_layer, d_expert, d_gate_out, d_down_out, d_dtype_out, n);
    CK(cudaDeviceSynchronize());

    std::vector<uint64_t> h_gate(n), h_down(n);
    std::vector<uint16_t> h_dtype(n);
    CK(cudaMemcpy(h_gate.data(), d_gate_out, n * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_down.data(), d_down_out, n * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dtype.data(), d_dtype_out, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    bool ok = true;
    for (uint32_t i = 0; i < n; i++) {
        const Case& c = cases[i];
        const bool got_hit = (h_gate[i] != 0u || h_down[i] != 0u);
        const bool matches = h_gate[i] == c.gate && h_down[i] == c.down &&
                             (uint16_t)h_dtype[i] == c.dtype;
        if (got_hit != c.hit || !matches) {
            printf("  case %u (layer=%u expert=%u): hit=%d want=%d gate=%llx/%llx "
                   "down=%llx/%llx dtype=%u/%u\n",
                   i, c.layer, c.expert, (int)got_hit, (int)c.hit,
                   (unsigned long long)h_gate[i], (unsigned long long)c.gate,
                   (unsigned long long)h_down[i], (unsigned long long)c.down,
                   (unsigned)h_dtype[i], (unsigned)c.dtype);
            ok = false;
        }
    }
    report("expert-weight resolve (hit/miss/shared/out-of-range)", ok);
    report("slot pack does not overflow MAX_LOCAL_EXPERT_SLOTS", used_slots < MAX_LOCAL_EXPERT_SLOTS);

    cudaFree(d_table); cudaFree(d_gate_0); cudaFree(d_down_0); cudaFree(d_gate_1);
    cudaFree(d_down_1); cudaFree(d_gate_s); cudaFree(d_down_s);
    cudaFree(d_layer); cudaFree(d_expert); cudaFree(d_gate_out); cudaFree(d_down_out);
    cudaFree(d_dtype_out);
    return ok;
}

int main() {
    const bool have_gpu = [] {
        int n = 0; cudaGetDeviceCount(&n); return n > 0;
    }();
    if (!have_gpu) {
        printf("expert_weights_test: NO GPU\n");
        return 0;
    }
    cudaSetDevice(0);
    test_resolve();
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
