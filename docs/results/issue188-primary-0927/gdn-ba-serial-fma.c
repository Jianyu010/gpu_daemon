#include <math.h>
#include <stddef.h>

// x: [2,3072], w: [64,3072] BF16 checkpoint values widened exactly to F32.
// Ascending-K, one explicitly fused FP32 operation per term.
void ep188_project_ba(const float *x, const float *w, float *out) {
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 64; ++col) {
            float acc = 0.0f;
            for (int k = 0; k < 3072; ++k) {
                acc = fmaf(x[row * 3072 + k], w[col * 3072 + k], acc);
            }
            out[row * 64 + col] = acc;
        }
    }
}
