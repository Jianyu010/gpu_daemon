#ifndef TAPID_QWEN35_HF_FFN_CUH
#define TAPID_QWEN35_HF_FFN_CUH
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "models/workerop/common/hf_projection.cuh"
#include "models/model_assembly/qwen3_5_122b_moe/model_spec.cuh"

namespace qwen35_122b::accuracy {
static_assert(kHidden == 3072u && kMoeIntermediate == 1024u,
              "HF FFN reduction table is calibrated for hidden=3072, intermediate=1024");
static_assert(tapid::capacity::kThreadsPerWorker == 256u,
              "HF FFN tile arithmetic requires 256 worker threads");
struct Reduction {uint32_t chunk; bool streams4; bool vector;};
// Shape-only diagnostic policy measured with the pinned sm80 / Torch 2.6.0
// FP32 reference. Public CUDA launch parameters were recorded for every
// M=1..1024, N=2048, K=3072. No weights, tokens or expert IDs enter this policy.
// Other platforms/shapes retain the existing arithmetic when the opt-in flag
// is disabled. This is not a portable cuBLAS algorithm-selection contract.
__device__ __forceinline__ Reduction RoutedReduction(uint32_t rows) {
    if(rows==1)return {3072u,false,true};
    if(rows<17)return {154u,false,false};
    if(rows<24)return {119u,false,false};
    if(rows<30)return {512u,true,false};
    if(rows<59)return {237u,false,false};
    if(rows<97)return {615u,true,false};
    if(rows<130)return {615u,false,false};
    if(rows<150)return {3072u,true,false};
    if(rows<172)return {308u,false,false};
    if(rows<183)return {439u,false,false};
    if(rows<193)return {384u,false,false};
    if(rows<201)return {439u,false,false};
    if(rows<257)return {615u,false,false};
    if(rows<289)return {768u,false,false};
    if(rows<310)return {3072u,true,false};
    if(rows<321)return {615u,false,false};
    if(rows<353)return {3072u,true,false};
    if(rows<417)return {3072u,false,false};
    if(rows<481)return {768u,false,false};
    if(rows<577)return {615u,false,false};
    if(rows<865)return {3072u,false,false};
    if(rows<929)return {768u,false,false};
    return {3072u,false,false};
}
__device__ __forceinline__ Reduction RoutedDownReduction(uint32_t rows) {
    if(rows<7u)return {rows==1u?512u:256u,false,true};
    if(rows<17)return {256u,true,false};
    if(rows<37)return {128u,false,false};
    if(rows==37)return {114u,false,false};
    if(rows<59)return {342u,false,false};
    if(rows<65)return {512u,true,false};
    if(rows<109)return {1024u,true,false};
    if(rows<129)return {205u,false,false};
    if(rows==129)return {128u,false,false};
    if(rows<150)return {1024u,true,false};
    if(rows<172)return {103u,false,false};
    if(rows<193)return {342u,false,false};
    if(rows<198)return {147u,false,false};
    if(rows<201)return {205u,false,false};
    if(rows>=289 && rows<321)return {512u,false,false};
    return {1024u,false,false};
}
__device__ void Down(const float* x,const __nv_bfloat16* w,float* out,
    uint32_t rb,uint32_t re,uint32_t cb,uint32_t ce,uint32_t xs,uint32_t os,Reduction order) {
    if(order.vector) {
        const uint32_t columns=ce-cb;
        for(uint32_t item=threadIdx.x;item<(re-rb)*columns;item+=blockDim.x) {
            const uint32_t row=rb+item/columns,col=cb+item%columns;
            float totals[16]={};
            // Small-N GEMV/GEMM: cache-sized K chunks are merged per lane,
            // then all 16 lane results are added serially in ascending order.
            for(uint32_t begin=0;begin<1024u;begin+=order.chunk) {
                #pragma unroll
                for(uint32_t p=0;p<16u;p++) {
                    float partial=0;
                    for(uint32_t k=begin+p;k<begin+order.chunk;k+=16u)
                        partial=__fmaf_rn(x[(uint64_t)row*xs+k],__bfloat162float(w[(uint64_t)k*3072u+col]),partial);
                    totals[p]=__fadd_rn(totals[p],partial);
                }
            }
            float value=totals[0];
            #pragma unroll
            for(uint32_t p=1;p<16u;p++)value=__fadd_rn(value,totals[p]);
            out[(uint64_t)row*os+col]=value;
        }
        return;
    }
    if(order.streams4)tapid::accuracy::SplitProjection<true>(x,w,out,rb,re,cb,ce,cb,1024u,xs,3072u,os,order.chunk);
    else tapid::accuracy::SplitProjection<false>(x,w,out,rb,re,cb,ce,cb,1024u,xs,3072u,os,order.chunk);
}

template<bool Streams4>
__device__ void GateUpTile(const float* x,const __nv_bfloat16* gate,const __nv_bfloat16* up,float* out,
    uint32_t rb,uint32_t re,uint32_t cb,uint32_t ce,uint32_t xs,uint32_t os,Reduction order) {
    // 32 rows x 128 columns, two thread row groups, 16 rows per thread.
    // Smaller fragments keep split totals and partials below the register limit.
    extern __shared__ char hf_ffn_smem[];
    float* sx=reinterpret_cast<float*>(hf_ffn_smem);
    auto* sg=reinterpret_cast<__nv_bfloat16*>(sx+32u*32u);
    auto* su=sg+32u*128u;
    const uint32_t tid=threadIdx.x,col=cb+(tid&127u),rowbase=rb+(tid>>7u)*16u;
    float totalg[16]={},totalu[16]={};
    for(uint32_t begin=0;begin<3072u;begin+=order.chunk) {
        float pg[Streams4?4:1][16]={},pu[Streams4?4:1][16]={};
        const uint32_t end=min(begin+order.chunk,3072u);
        for(uint32_t base=begin;base<end;base+=32u) {
            for(uint32_t i=tid;i<32u*32u;i+=blockDim.x) {
                const uint32_t r=i/32u,k=base+i%32u;
                sx[i]=(rb+r<re && k<end)?x[(uint64_t)(rb+r)*xs+k]:0.0f;
            }
            for(uint32_t i=tid;i<32u*128u;i+=blockDim.x) {
                const uint32_t k=base+i/128u,c=cb+i%128u;
                const bool valid=k<end && c<ce;
                sg[i]=valid?gate[(uint64_t)k*1024u+c]:__float2bfloat16(0.0f);
                su[i]=valid?up[(uint64_t)k*1024u+c]:__float2bfloat16(0.0f);
            }
            __syncthreads();
            #pragma unroll
            for(uint32_t k=0;k<32u;k++) {
                const uint32_t p=Streams4?k/8u:0u;
                const float g=__bfloat162float(sg[k*128u+(tid&127u)]);
                const float u=__bfloat162float(su[k*128u+(tid&127u)]);
                #pragma unroll
                for(uint32_t r=0;r<16u;r++) {
                    const float value=sx[((tid>>7u)*16u+r)*32u+k];
                    // Padded K values must not add an extra rounded operation.
                    if(base+k<end) {
                        pg[p][r]=__fmaf_rn(value,g,pg[p][r]);
                        pu[p][r]=__fmaf_rn(value,u,pu[p][r]);
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for(uint32_t r=0;r<16u;r++) {
            float g=pg[0][r],u=pu[0][r];
            if constexpr(Streams4) {
                g=__fadd_rn(__fadd_rn(pg[0][r],pg[1][r]),__fadd_rn(pg[2][r],pg[3][r]));
                u=__fadd_rn(__fadd_rn(pu[0][r],pu[1][r]),__fadd_rn(pu[2][r],pu[3][r]));
            }
            totalg[r]=__fadd_rn(totalg[r],g);totalu[r]=__fadd_rn(totalu[r],u);
        }
    }
    #pragma unroll
    for(uint32_t r=0;r<16u;r++)if(rowbase+r<re && col<ce) {
        const float silu=__fdiv_rn(totalg[r],__fadd_rn(1.0f,expf(-totalg[r])));
        out[(uint64_t)(rowbase+r)*os+col]=__fmul_rn(silu,totalu[r]);
    }
}

__device__ void GateUp(const float* x,const __nv_bfloat16* gate,const __nv_bfloat16* up,float* out,
    uint32_t rb,uint32_t re,uint32_t cb,uint32_t ce,uint32_t xs,uint32_t os,Reduction order) {
    if(order.vector) {
        for(uint32_t c=cb+threadIdx.x;c<ce;c+=blockDim.x) {
            float g[32]={},u[32]={};
            for(uint32_t k=0;k<3072u;k+=32u) {
                #pragma unroll
                for(uint32_t p=0;p<32u;p++) {
                    float value=x[(uint64_t)rb*xs+k+p];
                    g[p]=__fmaf_rn(value,__bfloat162float(gate[(uint64_t)(k+p)*1024u+c]),g[p]);
                    u[p]=__fmaf_rn(value,__bfloat162float(up[(uint64_t)(k+p)*1024u+c]),u[p]);
                }
            }
            #pragma unroll
            for(uint32_t stride=16u;stride;stride/=2u) {
                #pragma unroll
                for(uint32_t p=0;p<stride;p++){g[p]=__fadd_rn(g[p],g[p+stride]);u[p]=__fadd_rn(u[p],u[p+stride]);}
            }
            out[(uint64_t)rb*os+c]=__fmul_rn(__fdiv_rn(g[0],__fadd_rn(1.0f,expf(-g[0]))),u[0]);
        }
        return;
    }
    for(uint32_t r=rb;r<re;r+=32u)for(uint32_t c=cb;c<ce;c+=128u) {
        if(order.streams4)GateUpTile<true>(x,gate,up,out,r,min(r+32u,re),c,min(c+128u,ce),xs,os,order);
        else GateUpTile<false>(x,gate,up,out,r,min(r+32u,re),c,min(c+128u,ce),xs,os,order);
        __syncthreads();
    }
}
}
#endif
