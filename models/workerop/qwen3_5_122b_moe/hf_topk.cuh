#ifndef TAPID_QWEN35_HF_TOPK_CUH
#define TAPID_QWEN35_HF_TOPK_CUH
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define TAPID_TOPK_INLINE __host__ __device__ __forceinline__
#else
#define TAPID_TOPK_INLINE inline
#endif
namespace qwen35_122b::accuracy {
TAPID_TOPK_INLINE void TopkSwap(float* keys,uint32_t* ids,bool* valid,
    uint32_t pos,uint32_t other,bool direction) {
    const bool swap=(keys[pos]>keys[other] && valid[pos]) || !valid[other];
    if(swap==direction) {
        float key=keys[pos];keys[pos]=keys[other];keys[other]=key;
        uint32_t id=ids[pos];ids[pos]=ids[other];ids[other]=id;
        bool v=valid[pos];valid[pos]=valid[other];valid[other]=v;
    }
}
// Pinned Torch CUDA top-k: gather >kth by index, append kth ties, then the
// unstable padded-32 bitonic network. Equal probabilities affect grouped sum
// order. No fixture rows, expert IDs, probabilities or activations are stored.
TAPID_TOPK_INLINE void Topk256Eight(const float* probabilities,float* top_values,uint32_t* top_ids) {
    float keys[32]={};uint32_t ids[32]={};bool valid[32]={};
    const float threshold=top_values[7];uint32_t found=0u;
    for(uint32_t e=0;e<256u;e++)if(probabilities[e]>threshold) {
        keys[found]=probabilities[e];ids[found]=e;valid[found]=true;++found;
    }
    for(uint32_t e=0;e<256u && found<8u;e++)if(probabilities[e]==threshold) {
        keys[found]=probabilities[e];ids[found]=e;valid[found]=true;++found;
    }
    for(uint32_t size=2u;size<32u;size*=2u)for(uint32_t stride=size/2u;stride;stride/=2u)
        for(uint32_t t=0;t<16u;t++) {
            const uint32_t pos=2u*t-(t&(stride-1u));
            TopkSwap(keys,ids,valid,pos,pos+stride,(t&(size/2u))!=0u);
        }
    for(uint32_t stride=16u;stride;stride/=2u)for(uint32_t t=0;t<16u;t++) {
        const uint32_t pos=2u*t-(t&(stride-1u));TopkSwap(keys,ids,valid,pos,pos+stride,false);
    }
    for(uint32_t i=0;i<8u;i++){top_values[i]=keys[i];top_ids[i]=ids[i];}
}
}
#undef TAPID_TOPK_INLINE
#endif
