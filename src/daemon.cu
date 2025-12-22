#include <cuda_runtime.h>
#include "../include/common.h"
#include "../include/device_proto.cuh"

// --- Helper: Softmax (Internal) ---
__device__ int softmax32_argmax(const float* logits, float* probs_out) {
    int tid = threadIdx.x;
    float x = logits[tid];

    float maxv = x;
    for (int offset = 16; offset > 0; offset >>= 1)
        maxv = fmaxf(maxv, __shfl_xor_sync(0xffffffff, maxv, offset));
    maxv = __shfl_sync(0xffffffff, maxv, 0);

    float e = expf(x - maxv);
    float s = e;
    for (int offset = 16; offset > 0; offset >>= 1)
        s += __shfl_xor_sync(0xffffffff, s, offset);
    float sum = __shfl_sync(0xffffffff, s, 0);

    probs_out[tid] = e / sum;

    int is_max = (x == maxv);
    unsigned mask = __ballot_sync(0xffffffff, is_max);
    return __ffs(mask) - 1; 
}

// --- Main Daemon Logic ---
__device__ void run_daemon(
    Mailbox* mA, Mailbox* mB,
    const float* x32,
    float* tmpA1, float* tmpB1,
    float* tmpA2, float* tmpB2,
    float* tmpA3, float* tmpB3,
    float* logits32, float* probs32,
    int* out_argmax,
    const float* W1, const float* W2
) {
    // Only thread 0 manages the sequence logic usually, 
    // but we need the whole warp for synchronization.
    
    const float* xA = x32;
    const float* xB = x32 + 16;
    int seqA = 1, seqB = 1;

    auto issue = [&](Mailbox* m, int& seq, int op, const float* in, float* out, const float* W) {
        if (threadIdx.x == 0) {
            m->op = op; m->in = in; m->out = out; m->W = W;
            __threadfence();
            m->seq = seq;
        }
        __syncthreads();
        seq++;
    };

    auto wait_done = [&](Mailbox* m, int target_seq) {
        if (threadIdx.x == 0) {
            while (m->done_seq != target_seq) {}
        }
        __syncthreads();
    };

    // 1. MatMul1
    issue(mA, seqA, OP_MATMUL1, xA, tmpA1, W1);
    issue(mB, seqB, OP_MATMUL1, xB, tmpB1, W1);
    wait_done(mA, seqA - 1); wait_done(mB, seqB - 1);

    // 2. Sinh
    issue(mA, seqA, OP_SINH, tmpA1, tmpA2, nullptr);
    issue(mB, seqB, OP_SINH, tmpB1, tmpB2, nullptr);
    wait_done(mA, seqA - 1); wait_done(mB, seqB - 1);

    // 3. MatMul2
    issue(mA, seqA, OP_MATMUL2, tmpA2, tmpA3, W2);
    issue(mB, seqB, OP_MATMUL2, tmpB2, tmpB3, W2);
    wait_done(mA, seqA - 1); wait_done(mB, seqB - 1);

    // 4. Merge
    int tid = threadIdx.x;
    if (tid < 16) logits32[tid] = tmpA3[tid];
    else if (tid < 32) logits32[tid] = tmpB3[tid - 16];
    __syncthreads();

    int arg = softmax32_argmax(logits32, probs32);
    if (threadIdx.x == 0) *out_argmax = arg;

    // Shutdown
    issue(mA, seqA, OP_EXIT, nullptr, nullptr, nullptr);
    issue(mB, seqB, OP_EXIT, nullptr, nullptr, nullptr);
}