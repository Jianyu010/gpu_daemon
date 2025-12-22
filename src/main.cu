#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "../include/common.h"
#include "../include/device_proto.cuh"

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

// --- Host Main ---
int main() {
    // (Setup code identical to previous example, abbreviated for brevity)
    int vec_size = 32; int mat_size = 256;
    
    float *d_x, *d_W1, *d_W2, *d_tmpA1, *d_tmpB1, *d_tmpA2, *d_tmpB2, *d_tmpA3, *d_tmpB3;
    float *d_logits, *d_probs; int *d_argmax;
    Mailbox *d_mA, *d_mB;

    // ... Allocations ...
    cudaMalloc(&d_x, 32*4); cudaMalloc(&d_W1, 256*4); cudaMalloc(&d_W2, 256*4);
    cudaMalloc(&d_tmpA1, 16*4); cudaMalloc(&d_tmpB1, 16*4);
    cudaMalloc(&d_tmpA2, 16*4); cudaMalloc(&d_tmpB2, 16*4);
    cudaMalloc(&d_tmpA3, 16*4); cudaMalloc(&d_tmpB3, 16*4);
    cudaMalloc(&d_logits, 32*4); cudaMalloc(&d_probs, 32*4); cudaMalloc(&d_argmax, 4);
    cudaMalloc(&d_mA, sizeof(Mailbox)); cudaMalloc(&d_mB, sizeof(Mailbox));
    cudaMemset(d_mA, 0, sizeof(Mailbox)); cudaMemset(d_mB, 0, sizeof(Mailbox));

    // Dummy Data Init
    std::vector<float> h_x(32, 1.0f);
    std::vector<float> h_W(256, 0.01f);
    cudaMemcpy(d_x, h_x.data(), 32*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_W1, h_W.data(), 256*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_W2, h_W.data(), 256*4, cudaMemcpyHostToDevice);

    std::cout << "Launching..." << std::endl;
    
    // Launch
    entry_kernel<<<3, 32>>>(
        d_mA, d_mB, d_x,
        d_tmpA1, d_tmpB1, d_tmpA2, d_tmpB2, d_tmpA3, d_tmpB3,
        d_logits, d_probs, d_argmax, d_W1, d_W2
    );
    
    cudaDeviceSynchronize();
    std::cout << "Done." << std::endl;

    // ... Free memory ...
    return 0;
}