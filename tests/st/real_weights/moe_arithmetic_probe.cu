#include "tapid/worker_op.cuh"
#include "models/workerop/common/expert_ffn.cuh"
#include "models/workerop/qwen3_5_122b_moe/hf_ffn.cuh"
#undef REGISTER_WORKER_OP
#define REGISTER_WORKER_OP(...)
#include "models/workerop/qwen3_5_122b_moe/router_topk.cu"

__global__ void RouterProbe(const float* x,const float* scale,const __nv_bfloat16* router,
                           const __nv_bfloat16* shared,float* output,uint32_t rows) {
    uint32_t begin=blockIdx.x*8u,end=min(begin+8u,rows);
    RouterTopkRows(x,3072u,begin,end,threadIdx.x,blockDim.x,scale,router,shared,output,6174u);
}
__global__ void GateProbe(const float* x,const __nv_bfloat16* weight,float* output,uint32_t rows) {
    ThreadLayout t{threadIdx.x,blockDim.x};
    uint32_t begin=blockIdx.x*32u,end=min(begin+32u,rows),col=blockIdx.y*256u;
    GateUpSwiGLUTileStridedT<float,__nv_bfloat16,__nv_bfloat16,float>(x,weight,weight+3072u*1024u,output,
        begin,end,col,min(col+256u,1024u),3072u,1024u,3072u,1024u,1024u,t);
}
__global__ void DownProbe(const float* x,const __nv_bfloat16* weight,float* output,uint32_t rows) {
    ThreadLayout t{threadIdx.x,blockDim.x};
    uint32_t begin=blockIdx.x*32u,end=min(begin+32u,rows),col=blockIdx.y*256u;
    DownTileT<float,__nv_bfloat16,float>(x,weight,output,begin,end,col,min(col+256u,3072u),1024u,3072u,t);
}
extern "C" int tapid_moe_router_probe(int gpu,const float* x,const float* scale,const void* router,const void* shared,float* y,uint32_t rows) {
    cudaError_t code=cudaSetDevice(gpu);if(code!=cudaSuccess)return code;
    RouterProbe<<<(rows+7u)/8u,256,8192u>>>(x,scale,(const __nv_bfloat16*)router,(const __nv_bfloat16*)shared,y,rows);
    code=cudaGetLastError();return code==cudaSuccess?cudaDeviceSynchronize():code;
}
extern "C" int tapid_moe_ffn_probe(int gpu,const float* x,const void* gate,const void* down,float* intermediate,float* y,uint32_t rows) {
    cudaError_t code=cudaSetDevice(gpu);if(code!=cudaSuccess)return code;
    code=cudaFuncSetAttribute(GateProbe,cudaFuncAttributeMaxDynamicSharedMemorySize,57344);if(code!=cudaSuccess)return code;
    code=cudaFuncSetAttribute(DownProbe,cudaFuncAttributeMaxDynamicSharedMemorySize,57344);if(code!=cudaSuccess)return code;
    GateProbe<<<dim3((rows+31u)/32u,4),256,57344u>>>(x,(const __nv_bfloat16*)gate,intermediate,rows);
    code=cudaGetLastError();if(code!=cudaSuccess)return code;
    DownProbe<<<dim3((rows+31u)/32u,12),256,57344u>>>(intermediate,(const __nv_bfloat16*)down,y,rows);
    code=cudaGetLastError();return code==cudaSuccess?cudaDeviceSynchronize():code;
}

__global__ void GateHfProbe(const float* x,const __nv_bfloat16* weight,float* output,uint32_t rows,bool shared) {
    auto order=shared?qwen35_122b::accuracy::Reduction{384u,false,false}:qwen35_122b::accuracy::RoutedReduction(rows);
    qwen35_122b::accuracy::GateUp(x,weight,weight+3072u*1024u,output,
        blockIdx.x*32u,min(blockIdx.x*32u+32u,rows),blockIdx.y*256u,blockIdx.y*256u+256u,3072u,1024u,order);
}
__global__ void DownHfProbe(const float* x,const __nv_bfloat16* weight,float* output,uint32_t rows,bool shared) {
    auto order=shared?qwen35_122b::accuracy::Reduction{1024u,false,false}:qwen35_122b::accuracy::RoutedDownReduction(rows);
    qwen35_122b::accuracy::Down(x,weight,output,blockIdx.x*32u,min(blockIdx.x*32u+32u,rows),
        blockIdx.y*256u,blockIdx.y*256u+256u,1024u,3072u,order);
}
extern "C" int tapid_moe_hf_ffn_probe(int gpu,const float* x,const void* gate,const void* down,float* intermediate,float* y,uint32_t rows,uint32_t shared) {
    cudaError_t code=cudaSetDevice(gpu);if(code!=cudaSuccess)return code;
    code=cudaFuncSetAttribute(GateHfProbe,cudaFuncAttributeMaxDynamicSharedMemorySize,57344);if(code!=cudaSuccess)return code;
    code=cudaFuncSetAttribute(DownProbe,cudaFuncAttributeMaxDynamicSharedMemorySize,57344);if(code!=cudaSuccess)return code;
    code=cudaFuncSetAttribute(DownHfProbe,cudaFuncAttributeMaxDynamicSharedMemorySize,57344);if(code!=cudaSuccess)return code;
    GateHfProbe<<<dim3((rows+31u)/32u,4),256,57344u>>>(x,(const __nv_bfloat16*)gate,intermediate,rows,shared!=0);
    code=cudaGetLastError();if(code!=cudaSuccess)return code;
    DownHfProbe<<<dim3((rows+31u)/32u,12),256,57344u>>>(intermediate,(const __nv_bfloat16*)down,y,rows,shared!=0);
    code=cudaGetLastError();return code==cudaSuccess?cudaDeviceSynchronize():code;
}
