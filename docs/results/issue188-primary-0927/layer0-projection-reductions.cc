#include <cmath>
#include <cstdint>

// Modes: serial FP32 FMA; FP64 serial FMA rounded to FP32; interleaved
// FP32 groups 2/4/8 with fixed ascending final sum; 128-term FP32 blocks.
extern "C" void project_modes(const float* x, const float* w, float* out,
                               int32_t rows, int32_t width, int32_t depth,
                               int32_t threads) {
    constexpr int32_t modes = 6;
    #pragma omp parallel for collapse(2) schedule(static) num_threads(threads)
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < width; ++c) {
            const float* xp = x + (int64_t)r * depth;
            const float* wp = w + (int64_t)c * depth;
            float serial = 0.f, g2[2] = {}, g4[4] = {}, g8[8] = {};
            float block = 0.f, block_total = 0.f;
            double fp64 = 0.0;
            for (int32_t k = 0; k < depth; ++k) {
                const float xv = xp[k], wv = wp[k];
                serial = std::fma(xv, wv, serial);
                fp64 = std::fma((double)xv, (double)wv, fp64);
                g2[k & 1] = std::fma(xv, wv, g2[k & 1]);
                g4[k & 3] = std::fma(xv, wv, g4[k & 3]);
                g8[k & 7] = std::fma(xv, wv, g8[k & 7]);
                block = std::fma(xv, wv, block);
                if ((k & 127) == 127) {
                    block_total += block;
                    block = 0.f;
                }
            }
            float sum2 = 0.f, sum4 = 0.f, sum8 = 0.f;
            for (int32_t i = 0; i < 2; ++i) sum2 += g2[i];
            for (int32_t i = 0; i < 4; ++i) sum4 += g4[i];
            for (int32_t i = 0; i < 8; ++i) sum8 += g8[i];
            if ((depth & 127) != 0) block_total += block;
            const float values[modes] = {serial, (float)fp64, sum2, sum4,
                                          sum8, block_total};
            for (int32_t m = 0; m < modes; ++m)
                out[((int64_t)m * rows + r) * width + c] = values[m];
        }
    }
}
