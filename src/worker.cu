#include <cuda_runtime.h>
#include "../include/common.h"
#include "../include/device_proto.cuh"

// --- Helper Math Functions (Internal to this file) ---
__device__ __forceinline__ void gemv16(const float* W, const float* v, float* out) {
    int tid = threadIdx.x;
    if (tid < 16) {
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < 16; k++) acc += W[tid * 16 + k] * v[k];
        out[tid] = acc;
    }
}

__device__ __forceinline__ void vsinh16(const float* in, float* out) {
    int tid = threadIdx.x;
    if (tid < 16) out[tid] = sinhf(in[tid]);
}

// --- Main Worker Logic ---
__device__ void run_worker(Mailbox* m) {
    int last_seq = 0;
    while (true) {
        int seq = m->seq;
        if (seq == last_seq) continue;

        int op = m->op;
        if (op == OP_EXIT) break;

        if (op == OP_MATMUL1 || op == OP_MATMUL2) {
            gemv16(m->W, m->in, m->out);
        } else if (op == OP_SINH) {
            vsinh16(m->in, m->out);
        }

        __threadfence();
        m->done_seq = seq;
        last_seq = seq;
    }
}