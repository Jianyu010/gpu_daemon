#include <cmath>
#include <cstdint>

extern "C" void serial_fma_projection(const float* x, const float* w,
                                       float* out, int32_t rows,
                                       int32_t width, int32_t depth, int32_t cpu_threads) {
    // x: [rows, depth], w: HF [width, depth]. One ordered FP32 FMA stream
    // per output, corresponding to TAPID's ascending-K output projection.
    #pragma omp parallel for collapse(2) schedule(static) num_threads(cpu_threads)
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < width; ++c) {
            float acc = 0.0f;
            for (int32_t k = 0; k < depth; ++k)
                acc = std::fma(x[(int64_t)r * depth + k],
                               w[(int64_t)c * depth + k], acc);
            out[(int64_t)r * width + c] = acc;
        }
    }
}
