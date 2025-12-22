#ifndef DEVICE_PROTO_CUH
#define DEVICE_PROTO_CUH

#include "common.h"

// Defined in src/worker.cu
__device__ void run_worker(Mailbox* m);

// Defined in src/daemon.cu
__device__ void run_daemon(
    Mailbox* mA, Mailbox* mB,
    const float* x32,
    float* tmpA1, float* tmpB1,
    float* tmpA2, float* tmpB2,
    float* tmpA3, float* tmpB3,
    float* logits32,
    float* probs32,
    int* out_argmax,
    const float* W1, const float* W2
);

#endif