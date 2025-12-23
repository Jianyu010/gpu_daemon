#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <string>
#include "../include/common.h"
#include "../include/device_proto.cuh"
#include "../include/binio.h"

// --- Global Kernel Entry Point ---
__global__ void entry_kernel(
    Mailbox* mA, Mailbox* mB,
    const float* x32,
    float* tmpA1, float* tmpB1,
    float* tmpA2, float* tmpB2,
    float* tmpA3, float* tmpB3,
    float* logits32, float* probs32,
    int* out_argmax,
    const float* W1, const float* W2
) {
    if (blockIdx.x == 0) {
        run_daemon(mA, mB, x32, tmpA1, tmpB1, tmpA2, tmpB2, tmpA3, tmpB3, logits32, probs32, out_argmax, W1, W2);
    } else if (blockIdx.x == 1) {
        run_worker(mA);
    } else if (blockIdx.x == 2) {
        run_worker(mB);
    }
}

static void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::cerr << "CUDA error: " << msg << " : " << cudaGetErrorString(e) << "\n";
        std::exit(1);
    }
}

static void compare_vec32(const float* gpu, const float* ref,
                          const char* name, float atol=1e-4f, float rtol=1e-3f) {
    float max_abs = 0.0f, max_rel = 0.0f;
    int worst = -1;
    bool ok = true;

    for (int i = 0; i < 32; ++i) {
        float a = gpu[i], b = ref[i];
        float abs_err = std::fabs(a - b);
        float rel_err = abs_err / (std::fabs(b) + 1e-12f);
        if (abs_err > max_abs) { max_abs = abs_err; worst = i; }
        if (rel_err > max_rel) { max_rel = rel_err; }
        if (!(abs_err <= atol || rel_err <= rtol)) ok = false;
    }

    std::cout << name << ": " << (ok ? "PASS" : "FAIL")
              << "  max_abs=" << max_abs
              << "  max_rel=" << max_rel << "\n";
    if (worst >= 0) {
        std::cout << "  worst i=" << worst
                  << " gpu=" << gpu[worst]
                  << " ref=" << ref[worst] << "\n";
    }
}

// --- Host Main ---
int main() {

    std::string dir = "data";

    // (Setup code identical to previous example, abbreviated for brevity)
    int vec_size = 32; int mat_size = 256;
    
    float *d_x, *d_W1, *d_W2, *d_tmpA1, *d_tmpB1, *d_tmpA2, *d_tmpB2, *d_tmpA3, *d_tmpB3;
    float *d_logits, *d_probs; int *d_argmax;
    Mailbox *d_mA, *d_mB;

    // Allocations
    ck(cudaMalloc(&d_x, 32 * sizeof(float)), "malloc d_x");
    ck(cudaMalloc(&d_W1, 256 * sizeof(float)), "malloc d_W1");
    ck(cudaMalloc(&d_W2, 256 * sizeof(float)), "malloc d_W2");

    ck(cudaMalloc(&d_tmpA1, 16 * sizeof(float)), "malloc d_tmpA1");
    ck(cudaMalloc(&d_tmpB1, 16 * sizeof(float)), "malloc d_tmpB1");
    ck(cudaMalloc(&d_tmpA2, 16 * sizeof(float)), "malloc d_tmpA2");
    ck(cudaMalloc(&d_tmpB2, 16 * sizeof(float)), "malloc d_tmpB2");
    ck(cudaMalloc(&d_tmpA3, 16 * sizeof(float)), "malloc d_tmpA3");
    ck(cudaMalloc(&d_tmpB3, 16 * sizeof(float)), "malloc d_tmpB3");

    ck(cudaMalloc(&d_logits, 32 * sizeof(float)), "malloc d_logits");
    ck(cudaMalloc(&d_probs,  32 * sizeof(float)), "malloc d_probs");
    ck(cudaMalloc(&d_argmax, sizeof(int)), "malloc d_argmax");

    ck(cudaMalloc(&d_mA, sizeof(Mailbox)), "malloc d_mA");
    ck(cudaMalloc(&d_mB, sizeof(Mailbox)), "malloc d_mB");
    ck(cudaMemset(d_mA, 0, sizeof(Mailbox)), "memset d_mA");
    ck(cudaMemset(d_mB, 0, sizeof(Mailbox)), "memset d_mB");

    // Load meaningful inputs from binary
    std::vector<float> h_x  = read_f32(dir + "/x_32.bin", 32);
    std::vector<float> h_W1 = read_f32(dir + "/W1_16x16.bin", 256);
    std::vector<float> h_W2 = read_f32(dir + "/W2_16x16.bin", 256);
    
    ck(cudaMemcpy(d_x,  h_x.data(),  32  * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
    ck(cudaMemcpy(d_W1, h_W1.data(), 256 * sizeof(float), cudaMemcpyHostToDevice), "H2D W1");
    ck(cudaMemcpy(d_W2, h_W2.data(), 256 * sizeof(float), cudaMemcpyHostToDevice), "H2D W2");

    std::cout << "Launching..." << std::endl;
    
    // Launch
    entry_kernel<<<3, 32>>>(
        d_mA, d_mB, d_x,
        d_tmpA1, d_tmpB1, d_tmpA2, d_tmpB2, d_tmpA3, d_tmpB3,
        d_logits, d_probs, d_argmax, d_W1, d_W2
    );
    ck(cudaGetLastError(), "kernel launch");
    ck(cudaDeviceSynchronize(), "device sync");
    std::cout << "Done." << std::endl;

    // Copy results back
    std::vector<float> h_logits(32), h_probs(32);
    int h_argmax = -1;
    ck(cudaMemcpy(h_logits.data(), d_logits, 32 * sizeof(float), cudaMemcpyDeviceToHost), "D2H logits");
    ck(cudaMemcpy(h_probs.data(),  d_probs,  32 * sizeof(float), cudaMemcpyDeviceToHost), "D2H probs");
    ck(cudaMemcpy(&h_argmax,       d_argmax, sizeof(int),       cudaMemcpyDeviceToHost), "D2H argmax");

    // Load Python reference outputs and compare
    std::vector<float> ref_logits = read_f32(dir + "/logits_ref.bin", 32);
    std::vector<float> ref_probs  = read_f32(dir + "/probs_ref.bin",  32);
    int ref_argmax = read_i32_1(dir + "/argmax_ref.bin");

    compare_vec32(h_logits.data(), ref_logits.data(), "LOGITS");
    compare_vec32(h_probs.data(),  ref_probs.data(),  "PROBS");
    std::cout << "ARGMAX: gpu=" << h_argmax << " ref=" << ref_argmax
              << (h_argmax == ref_argmax ? " PASS" : " FAIL") << "\n";

    // ... Free memory ...
    cudaFree(d_x);
    cudaFree(d_W1);
    cudaFree(d_W2);

    cudaFree(d_tmpA1); cudaFree(d_tmpB1);
    cudaFree(d_tmpA2); cudaFree(d_tmpB2);
    cudaFree(d_tmpA3); cudaFree(d_tmpB3);

    cudaFree(d_logits);
    cudaFree(d_probs);
    cudaFree(d_argmax);

    cudaFree(d_mA);
    cudaFree(d_mB);
    return 0;
}