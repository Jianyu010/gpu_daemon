// Independent calibration helper; does not stop or modify TAPID kernels.
// Build: nvcc -std=c++17 -arch=sm_80 -shared -Xcompiler -fPIC \
//          tools/moe_clock_probe.cu -o build/libmoe_clock_probe.so
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>

__global__ void ProbeClock(uint64_t* out) {
    uint64_t ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    *out = ns;
}

extern "C" int tapid_moe_clock_probe(int gpu, uint64_t* device_ns,
                                    uint64_t* host_before_ns, uint64_t* host_after_ns) {
    if (!device_ns || !host_before_ns || !host_after_ns) return -1;
    cudaError_t error = cudaSetDevice(gpu);
    if (error != cudaSuccess) return (int)error;
    cudaStream_t stream{};
    uint64_t* output = nullptr;
    error = cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking);
    if (error != cudaSuccess) return (int)error;
    // Stream-ordered allocation/free avoids cudaFree's device-wide wait while
    // the persistent TAPID kernel is resident.
    error = cudaMallocAsync(&output,sizeof(uint64_t),stream);
    if (error == cudaSuccess) {
        const auto clock = [] {
            return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        *host_before_ns = clock();
        ProbeClock<<<1,1,0,stream>>>(output);
        error = cudaGetLastError();
        if (error == cudaSuccess)
            error = cudaMemcpyAsync(device_ns,output,sizeof(uint64_t),cudaMemcpyDeviceToHost,stream);
        if (error == cudaSuccess) error = cudaStreamSynchronize(stream);
        *host_after_ns = clock();
    }
    if (output) {
        cudaFreeAsync(output,stream);
        cudaStreamSynchronize(stream);
    }
    cudaStreamDestroy(stream);
    return (int)error;
}
