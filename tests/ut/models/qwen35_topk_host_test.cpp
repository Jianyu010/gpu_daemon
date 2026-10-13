// Pinned CUDA Torch 2.6 tie oracle, measured on A800 on 2026-10-13.
#include "models/workerop/qwen3_5_122b_moe/hf_topk.cuh"
#include <cassert>
#include <cstdio>
int main() {
    float probabilities[256]={}, values[8]={}; uint32_t ids[8]={};
    for (unsigned i=0;i<9;i++) probabilities[i]=1.f;
    for (unsigned i=0;i<8;i++) values[i]=1.f;
    qwen35_122b::accuracy::Topk256Eight(probabilities,values,ids);
    const uint32_t oracle[8]={7,6,4,5,1,0,2,3};
    for(unsigned i=0;i<8;i++) { assert(ids[i]==oracle[i]); assert(values[i]==1.f); }
    // Seven strictly larger probabilities plus a boundary tie.
    for(unsigned i=0;i<7;i++) probabilities[i]=float(9-i);
    values[7]=1.f;
    qwen35_122b::accuracy::Topk256Eight(probabilities,values,ids);
    for(unsigned i=0;i<8;i++) { assert(ids[i]==i); assert(values[i]==(i<7?float(9-i):1.f)); }
    std::puts("PASS: HF top-k rank-eight ties and sorted strict prefix");
}
