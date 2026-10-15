#include <cuda_runtime.h>
#include "models/workerop/qwen3_5_122b_moe/hf_gdn_chunk.cuh"

__global__ void ChunkProbe(const float* input,float* output,uint32_t rows) {
    extern __shared__ float scratch[];
    tapid::gdn_accuracy::HfChunkScanHead(input,output,rows,20612u,16384u,blockIdx.x,16u,64u,scratch);
    for(uint32_t t=threadIdx.x;t<rows*128u;t+=blockDim.x) {
        uint32_t row=t/128u,col=t%128u;
        output[(uint64_t)row*16384u+8192u+blockIdx.x*128u+col]=input[(uint64_t)row*20612u+12288u+blockIdx.x*128u+col];
    }
}
extern "C" int tapid_gdn_chunk_probe(int gpu,const float* input,float* output,uint32_t rows) {
    cudaError_t code=cudaSetDevice(gpu);if(code!=cudaSuccess)return code;
    code=cudaFuncSetAttribute(ChunkProbe,cudaFuncAttributeMaxDynamicSharedMemorySize,
                             tapid::gdn_accuracy::kChunkScanSharedFloats*sizeof(float));
    if(code!=cudaSuccess)return code;
    ChunkProbe<<<64,256,tapid::gdn_accuracy::kChunkScanSharedFloats*sizeof(float)>>>(input,output,rows);
    code=cudaGetLastError();return code==cudaSuccess?cudaDeviceSynchronize():code;
}
