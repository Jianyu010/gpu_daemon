#ifndef TAPID_HF_PROJECTION_CUH
#define TAPID_HF_PROJECTION_CUH
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace tapid::accuracy {
// Generic FP32 x BF16 SIMT projection with explicit ascending split-K merge.
// Shape/platform selection belongs to the calling model, not this tile body.
template<bool Streams4=false>
__device__ void SplitProjection(const float* x,const __nv_bfloat16* w,float* y,
    uint32_t rb,uint32_t re,uint32_t cb,uint32_t ce,uint32_t wc,
    uint32_t width,uint32_t xs,uint32_t ws,uint32_t ys,uint32_t chunk) {
    extern __shared__ char hf_projection_smem[];
    float* sx=reinterpret_cast<float*>(hf_projection_smem);
    auto* sw=reinterpret_cast<__nv_bfloat16*>(sx+32u*16u);
    const uint32_t tid=threadIdx.x;
    for(uint32_t row=rb;row<re;row+=32u)for(uint32_t col=cb;col<ce;col+=128u) {
        float total[16]={};
        for(uint32_t begin=0;begin<width;begin+=chunk) {
            float partial[Streams4?4:1][16]={};const uint32_t end=min(begin+chunk,width);
            for(uint32_t base=begin;base<end;base+=16u) {
                for(uint32_t i=tid;i<32u*16u;i+=blockDim.x) {
                    const uint32_t r=row+i/16u,k=base+i%16u;
                    sx[i]=(r<re && k<end)?x[(uint64_t)r*xs+k]:0.0f;
                }
                for(uint32_t i=tid;i<16u*128u;i+=blockDim.x) {
                    const uint32_t k=base+i/128u,c=col+i%128u;
                    sw[i]=(k<end && c<ce)?w[(uint64_t)k*ws+wc+c-cb]:__float2bfloat16(0.0f);
                }
                __syncthreads();
                #pragma unroll
                for(uint32_t k=0;k<16u;k++) {
                    const float weight=__bfloat162float(sw[k*128u+(tid&127u)]);
                    const uint32_t p=Streams4?((base-begin+k)%32u)/8u:0u;
                    #pragma unroll
                    for(uint32_t r=0;r<16u;r++)if(base+k<end)
                        partial[p][r]=__fmaf_rn(sx[((tid>>7u)*16u+r)*16u+k],weight,partial[p][r]);
                }
                __syncthreads();
            }
            #pragma unroll
            for(uint32_t r=0;r<16u;r++) {
                float value=partial[0][r];
                if constexpr(Streams4)value=__fadd_rn(__fadd_rn(partial[0][r],partial[1][r]),__fadd_rn(partial[2][r],partial[3][r]));
                total[r]=__fadd_rn(total[r],value);
            }
        }
        #pragma unroll
        for(uint32_t r=0;r<16u;r++) {
            const uint32_t outrow=row+(tid>>7u)*16u+r,outcol=col+(tid&127u);
            if(outrow<re && outcol<ce)y[(uint64_t)outrow*ys+outcol]=total[r];
        }
        __syncthreads();
    }
}
}
#endif
