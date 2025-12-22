#ifndef COMMON_H
#define COMMON_H

// Operation codes for the workers
enum Op : int {
    OP_IDLE    = 0,
    OP_MATMUL1 = 1,
    OP_SINH    = 2,
    OP_MATMUL2 = 3,
    OP_EXIT    = 99 // Signal to stop workers
};

// Communication structure in Global Memory
struct Mailbox {
    volatile int seq;       // Scheduler increments to signal "new command"
    int op;                 // Operation to perform
    const float* in;        // Input buffer pointer
    float* out;             // Output buffer pointer
    const float* W;         // Weight matrix pointer (if needed)
    volatile int done_seq;  // Worker writes == seq when done
};

#endif // COMMON_H