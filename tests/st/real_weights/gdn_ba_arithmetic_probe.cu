// GPU-free compilation; call only after the persistent session closes.
// Compare generic FP32 split-K arithmetic with HF on identical actual operands.
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void Probe(const float* x,const float* w,float* y,
                      uint32_t rows,uint32_t cols,uint32_t k,uint32_t parts,uint32_t align)
{
    uint32_t item=blockIdx.x*blockDim.x+threadIdx.x;
    if(item>=rows*cols)return;
    uint32_t row=item/cols,col=item%cols;
    uint32_t slice=((k+parts-1u)/parts+align-1u)/align*align;
    float total=0.f;
    for(uint32_t start=0;start<k;start+=slice) {
        float partial=0.f;
        for(uint32_t i=start;i<k && i<start+slice;i++)
            partial=__fmaf_rn(x[(uint64_t)row*k+i],w[(uint64_t)i*cols+col],partial);
        total=__fadd_rn(total,partial);
    }
    y[item]=total;
}

extern "C" int tapid_gdn_ba_arithmetic_probe(int gpu,const float* x,const float* w,float* y,
                                            uint32_t rows,uint32_t cols,uint32_t k,uint32_t parts,uint32_t align)
{
    cudaError_t code=cudaSetDevice(gpu);
    if(code!=cudaSuccess)return code;
    Probe<<<(rows*cols+255u)/256u,256u>>>(x,w,y,rows,cols,k,parts,align);
    code=cudaGetLastError();
    return code==cudaSuccess ? cudaDeviceSynchronize() : code;
}

__global__ void ProbeSliced(const float* x,const float* w,float* y,uint32_t rows,
                           uint32_t width,uint32_t stride,uint32_t merge)
{
    const uint32_t item=blockIdx.x*blockDim.x+threadIdx.x;
    if(item>=rows*128u)return;
    const uint32_t row=item/128u,col=item%128u;
    float total=0.f;
    for(uint32_t outer=0;outer<3072u;outer+=1024u) {
        float sums[4]={};
        for(uint32_t i=0;i<256u;i++) {
            for(uint32_t part=0;part<4u;part++) {
                uint32_t k=outer+(i/stride)*4u*stride+part*stride+i%stride;
                sums[part]=__fmaf_rn(x[(uint64_t)row*3072u+k],w[(uint64_t)k*128u+col],sums[part]);
            }
        }
        float partial;
        if(merge==0)partial=__fadd_rn(__fadd_rn(__fadd_rn(sums[0],sums[1]),sums[2]),sums[3]);
        else if(merge==1)partial=__fadd_rn(__fadd_rn(sums[0],sums[1]),__fadd_rn(sums[2],sums[3]));
        else if(merge==2)partial=__fadd_rn(__fadd_rn(sums[0],sums[2]),__fadd_rn(sums[1],sums[3]));
        else partial=__fadd_rn(__fadd_rn(__fadd_rn(sums[0],sums[2]),sums[1]),sums[3]);
        total=__fadd_rn(total,partial);
    }
    y[item]=total;
}
extern "C" int tapid_gdn_ba_sliced_probe(int gpu,const float* x,const float* w,float* y,
                                        uint32_t rows,uint32_t stride,uint32_t merge)
{
    cudaError_t code=cudaSetDevice(gpu);
    if(code!=cudaSuccess)return code;
    ProbeSliced<<<(rows*128u+255u)/256u,256u>>>(x,w,y,rows,3072u,stride,merge);
    code=cudaGetLastError();
    return code==cudaSuccess?cudaDeviceSynchronize():code;
}
