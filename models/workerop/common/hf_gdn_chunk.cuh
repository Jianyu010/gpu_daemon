#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// Diagnostic native 64-token gated-delta chunk arithmetic. The inputs are
// actual prepared Q/K/V/g/beta; no reference values enter this implementation.
// FP32 operation order follows the installed HF torch_chunk_gated_delta_rule.
namespace tapid::gdn_accuracy {
constexpr uint32_t kChunkScanSharedFloats=64u*64u+64u*128u+128u;

__device__ inline float ChunkTriangleSum(const float* row,const float* matrix,uint32_t n,uint32_t col)
{
    // ATen Reduce.cuh keeps these <64-value noncontiguous reductions in
    // one thread: four interleaved accumulators, combined in source order.
    // The input is a materialized multiplication, so do not fuse the MAC.
    float parts[4]={};
    for(uint32_t r=0;r<n;r++)parts[r%4u]=__fadd_rn(parts[r%4u],__fmul_rn(row[r],matrix[r*64u+col]));
    return __fadd_rn(__fadd_rn(__fadd_rn(parts[0],parts[1]),parts[2]),parts[3]);
}

__device__ inline void HfChunkScanHead(const float* input,float* output,uint32_t rows,
                                     uint32_t in_stride,uint32_t out_stride,uint32_t head,
                                     uint32_t nk,uint32_t nv,float* scratch)
{
    const uint32_t tid=threadIdx.x;
    const uint32_t kh=head/(nv/nk),qoff=kh*128u,koff=nk*128u+qoff;
    const uint32_t qkv=2u*nk*128u+nv*128u,gb=qkv+nv*128u,voff=2u*nk*128u+head*128u;
    float* a=scratch;float* temporary=a+4096u;
    float* cumulative=temporary+8192u;float* original_row=cumulative+64u;
    float state[128]={},value[64]={};
    const float query_scale=rsqrtf(128.f);
    for(uint32_t base=0;base<rows;base+=64u) {
        // ATen ScanUtils.cuh uses a 16-x-thread Sklansky scan for these
        // (head,chunk,64) tensors: two 32-value blocks and explicit carry.
        if(tid<64u)cumulative[tid]=base+tid<rows?input[(uint64_t)(base+tid)*in_stride+gb+head]:0.f;
        __syncthreads();
        for(uint32_t segment=0;segment<64u;segment+=32u) {
            if(tid==0)cumulative[segment]=__fadd_rn(cumulative[segment],segment?cumulative[segment-1u]:0.f);
            __syncthreads();
            for(uint32_t m=0;m<=4u;m++) {
                if(tid<16u) {
                    uint32_t size=1u<<m;
                    uint32_t begin=((tid>>m)<<(m+1u))|size;
                    uint32_t target=segment+begin+(tid%size),source=segment+begin-1u;
                    cumulative[target]=__fadd_rn(cumulative[target],cumulative[source]);
                }
                __syncthreads();
            }
        }
        // Strictly lower triangular -K_beta @ K^T times chunk decay.
        for(uint32_t item=tid;item<4096u;item+=blockDim.x) {
            uint32_t t=item/64u,j=item%64u;
            float dot=0.f;
            if(j<t && base+t<rows && base+j<rows) {
                const float beta=input[(uint64_t)(base+t)*in_stride+gb+nv+head];
                for(uint32_t k=0;k<128u;k++) {
                    float kb=__fmul_rn(input[(uint64_t)(base+t)*in_stride+koff+k],beta);
                    dot=__fmaf_rn(kb,input[(uint64_t)(base+j)*in_stride+koff+k],dot);
                }
                dot=__fmul_rn(dot,expf(__fsub_rn(cumulative[t],cumulative[j])));
            }
            a[item]=-dot;
        }
        __syncthreads();
        for(uint32_t t=1;t<64u;t++) {
            if(tid<t)original_row[tid]=a[t*64u+tid];
            __syncthreads();
            if(tid<t)a[t*64u+tid]=__fadd_rn(original_row[tid],ChunkTriangleSum(original_row,a,t,tid));
            __syncthreads();
        }
        for(uint32_t item=tid;item<4096u;item+=blockDim.x)
            a[item]=__fadd_rn(a[item],item/64u==item%64u?1.f:0.f);
        __syncthreads();
        // value=A @ V_beta, kept private per value dimension.
        if(tid<128u)for(uint32_t t=0;t<64u;t++) {
            float dot=0.f;
            for(uint32_t j=0;j<64u;j++) {
                float vb=base+j<rows?__fmul_rn(input[(uint64_t)(base+j)*in_stride+voff+tid],
                    input[(uint64_t)(base+j)*in_stride+gb+nv+head]):0.f;
                dot=__fmaf_rn(a[t*64u+j],vb,dot);
            }
            value[t]=dot;
        }
        // K_cumdecay=A @ (K_beta * exp(cumulative)).
        for(uint32_t item=tid;item<8192u;item+=blockDim.x) {
            uint32_t t=item/128u,k=item%128u;float dot=0.f;
            for(uint32_t j=0;j<64u;j++) {
                float kb=base+j<rows?__fmul_rn(input[(uint64_t)(base+j)*in_stride+koff+k],
                    input[(uint64_t)(base+j)*in_stride+gb+nv+head]):0.f;
                kb=__fmul_rn(kb,expf(cumulative[j]));
                dot=__fmaf_rn(a[t*64u+j],kb,dot);
            }
            temporary[item]=dot;
        }
        __syncthreads();
        if(tid<128u)for(uint32_t t=0;t<64u;t++) {
            float dot=0.f;
            for(uint32_t k=0;k<128u;k++)dot=__fmaf_rn(temporary[t*128u+k],state[k],dot);
            value[t]=__fsub_rn(value[t],dot);
        }
        // Reuse A for query-key attention; temporary for V_new.
        for(uint32_t item=tid;item<4096u;item+=blockDim.x) {
            uint32_t t=item/64u,j=item%64u;float dot=0.f;
            if(base+t<rows && base+j<rows)for(uint32_t k=0;k<128u;k++) {
                float q=__fmul_rn(input[(uint64_t)(base+t)*in_stride+qoff+k],query_scale);
                dot=__fmaf_rn(q,input[(uint64_t)(base+j)*in_stride+koff+k],dot);
            }
            a[item]=__fmul_rn(dot,j<=t?expf(__fsub_rn(cumulative[t],cumulative[j])):0.f);
        }
        __syncthreads();
        if(tid<128u)for(uint32_t t=0;t<64u;t++)temporary[t*128u+tid]=value[t];
        __syncthreads();
        if(tid<128u)for(uint32_t t=0;t<64u && base+t<rows;t++) {
            float inter=0.f,local=0.f;
            for(uint32_t k=0;k<128u;k++) {
                float q=__fmul_rn(input[(uint64_t)(base+t)*in_stride+qoff+k],query_scale);
                q=__fmul_rn(q,expf(cumulative[t]));
                inter=__fmaf_rn(q,state[k],inter);
            }
            for(uint32_t j=0;j<64u;j++)local=__fmaf_rn(a[t*64u+j],value[j],local);
            output[(uint64_t)(base+t)*out_stride+head*128u+tid]=__fadd_rn(inter,local);
        }
        if(tid<128u)for(uint32_t k=0;k<128u;k++) {
            float dot=0.f;
            for(uint32_t j=0;j<64u;j++) {
                float kd=base+j<rows?input[(uint64_t)(base+j)*in_stride+koff+k]:0.f;
                kd=__fmul_rn(kd,expf(__fsub_rn(cumulative[63],cumulative[j])));
                dot=__fmaf_rn(kd,value[j],dot);
            }
            state[k]=__fadd_rn(__fmul_rn(state[k],expf(cumulative[63])),dot);
        }
        __syncthreads();
    }
}
} // namespace tapid::gdn_accuracy
