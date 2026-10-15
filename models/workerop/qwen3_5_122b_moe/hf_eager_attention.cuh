#ifndef TAPID_HF_EAGER_ATTENTION_CUH
#define TAPID_HF_EAGER_ATTENTION_CUH
#include <cuda_runtime.h>
#include <cfloat>
namespace tapid::accuracy {
// Explicit eager FP32 arithmetic for the pinned 1024-token, 256-wide shape.
// Real QK and P@V use ascending FMA; probabilities follow PersistentSoftmax's
// per-lane serial sum and butterfly reduction. No reference tensors are read.
__device__ void EagerAttention1024(const float* input,float* output,uint32_t row_beg,uint32_t row_end,
    uint32_t head,uint32_t kv_head,uint32_t qdim,uint32_t koffset,uint32_t voffset,uint32_t xs,uint32_t ys) {
    extern __shared__ float hf_attention_smem[];
    const uint32_t warp=threadIdx.x/32u,lane=threadIdx.x%32u;
    float* scores=hf_attention_smem+warp*1024u;
    for(uint32_t begin=row_beg;begin<row_end;begin+=8u) {
        const uint32_t row=begin+warp;
        if(row<row_end) {
            float maximum=-FLT_MAX;
            for(uint32_t key=lane;key<1024u;key+=32u) {
                float score=0.0f;
                if(key<=row)for(uint32_t d=0;d<256u;d++)
                    score=__fmaf_rn(input[(uint64_t)row*xs+head*256u+d],
                        input[(uint64_t)key*xs+koffset+kv_head*256u+d],score);
                score=key<=row?__fmul_rn(score,.0625f):-FLT_MAX;
                scores[key]=score;maximum=fmaxf(maximum,score);
            }
            #pragma unroll
            for(uint32_t d=16u;d;d/=2u)maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffffu,maximum,d));
            float total=0.0f;
            for(uint32_t key=lane;key<1024u;key+=32u) {
                const float value=expf(__fsub_rn(scores[key],maximum));
                scores[key]=value;total=__fadd_rn(total,value);
            }
            #pragma unroll
            for(uint32_t d=16u;d;d/=2u)total=__fadd_rn(total,__shfl_xor_sync(0xffffffffu,total,d));
            for(uint32_t key=lane;key<1024u;key+=32u)scores[key]=__fdiv_rn(scores[key],total);
            __syncwarp();
            for(uint32_t d=lane;d<256u;d+=32u) {
                float value=0.0f;
                for(uint32_t key=0;key<1024u;key++)
                    value=__fmaf_rn(scores[key],input[(uint64_t)key*xs+voffset+kv_head*256u+d],value);
                const float gate=input[(uint64_t)row*xs+qdim+head*256u+d];
                const float sigmoid=__fdiv_rn(1.0f,__fadd_rn(1.0f,expf(-gate)));
                output[(uint64_t)row*ys+head*256u+d]=__fmul_rn(value,sigmoid);
            }
        }
        // Keep every warp in the same CTA epoch before reusing scratch.
        __syncthreads();
    }
}
}
#endif
