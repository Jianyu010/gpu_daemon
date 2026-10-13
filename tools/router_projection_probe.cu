// Standalone arithmetic experiment, outside the persistent runtime. No weights,
// expert IDs or fixture values are compiled into these generic reductions.
#include <cuda_runtime.h>
#include <math.h>

template<int Parts, bool Contiguous, bool Separate, bool Descending=false>
__global__ void Project(const float* x, const float* w, float* out, int rows, int width, int experts)
{
    int item=blockIdx.x*blockDim.x+threadIdx.x;
    if(item>=rows*experts) return;
    const float* a=x+(item/experts)*width;
    const float* b=w+(item%experts)*width;
    float sum[Parts]={};
    for(int i=0;i<width/Parts;i++) {
        #pragma unroll
        for(int p=0;p<Parts;p++) {
            int k=Contiguous?p*(width/Parts)+i:i*Parts+p;
            if(Separate) sum[p]=__fadd_rn(sum[p],__fmul_rn(a[k],b[k]));
            else sum[p]=__fmaf_rn(a[k],b[k],sum[p]);
        }
    }
    // Tree merge describes the rounding order explicitly.
    if constexpr (Descending) {
        #pragma unroll
        for(int stride=Parts/2;stride;stride/=2) {
            #pragma unroll
            for(int p=0;p<stride;p++) sum[p]=__fadd_rn(sum[p],sum[p+stride]);
        }
    } else {
        #pragma unroll
        for(int stride=1;stride<Parts;stride*=2) {
            #pragma unroll
            for(int p=0;p<Parts;p+=2*stride) sum[p]=__fadd_rn(sum[p],sum[p+stride]);
        }
    }
    out[item]=sum[0];
}

__global__ void ProjectChunkStreams(const float* x,const float* w,float* out,int rows,int width,int experts,int slices)
{
    int item=blockIdx.x*blockDim.x+threadIdx.x;
    if(item>=rows*experts)return;
    const float* a=x+(item/experts)*width;const float* b=w+(item%experts)*width;
    int chunk=(width+slices-1)/slices;float total=0;
    for(int begin=0;begin<width;begin+=chunk) {
        float sums[4]={};
        for(int base=begin;base<begin+chunk && base<width;base+=32) {
            for(int p=0;p<4;p++)for(int j=0;j<8;j++) {
                int k=base+p*8+j;
                if(k<begin+chunk && k<width)sums[p]=__fmaf_rn(a[k],b[k],sums[p]);
            }
        }
        total=__fadd_rn(total,__fadd_rn(__fadd_rn(sums[0],sums[1]),__fadd_rn(sums[2],sums[3])));
    }
    out[item]=total;
}

__global__ void ProjectPermuted(const float* x,const float* w,float* out,int rows,int width,int experts,int order)
{
    int item=blockIdx.x*blockDim.x+threadIdx.x;
    if(item>=rows*experts) return;
    const float* a=x+(item/experts)*width;
    const float* b=w+(item%experts)*width;
    float sum=0;
    int tile=order<24?16:32;
    for(int base=0;base<width;base+=tile) {
        for(int j=0;j<tile;j++) {
            int k;
            if(order<16) k=(j+order)%tile;
            else if(order<24) k=j^(1<<(order-16)%4);
            else if(order<32) k=(j+4*(order-24))%tile;
            else if(order<37) k=j^(1<<(order-32));
            else if(order==37) k=(j%4)*8+j/4;
            else if(order==38) k=(j%8)*4+j/8;
            else if(order==39) k=(j%2)*16+j/2;
            else if(order==40) k=(j%16)*2+j/16;
            else k=tile-1-j;
            sum=__fmaf_rn(a[base+k],b[base+k],sum);
        }
    }
    out[item]=sum;
}

__global__ void NormalizeSerial(const float* h,const float* scale,float* out,int rows,int width,float eps)
{
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=rows) return;
    float sum=0;
    for(int c=0;c<width;c++) sum=__fmaf_rn(h[row*width+c],h[row*width+c],sum);
    float inv=rsqrtf(sum/width+eps);
    for(int c=0;c<width;c++) out[row*width+c]=h[row*width+c]*inv*scale[c];
}

__global__ void ProjectSliced(const float* x,const float* w,float* out,int rows,int width,int experts,int alignment,int slices)
{
    int item=blockIdx.x*blockDim.x+threadIdx.x;
    if(item>=rows*experts) return;
    const float* a=x+(item/experts)*width;
    const float* b=w+(item%experts)*width;
    int chunk=((width+slices-1)/slices+alignment-1)/alignment*alignment;
    float sum=0;
    for(int begin=0;begin<width;begin+=chunk) {
        float partial=0;
        for(int k=begin;k<width&&k<begin+chunk;k++) partial=__fmaf_rn(a[k],b[k],partial);
        sum=__fadd_rn(sum,partial);
    }
    out[item]=sum;
}
extern "C" int router_normalize(const float* h,const float* scale,float* out,int rows,int width,float eps,void* stream)
{
    NormalizeSerial<<<(rows+127)/128,128,0,(cudaStream_t)stream>>>(h,scale,out,rows,width,eps);
    return (int)cudaGetLastError();
}

__global__ void NormalizeWarp(const float* h,const float* scale,float* out,int rows,int width,float eps)
{
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int lane=threadIdx.x%32;
    if(row>=rows) return;
    float v[4]={};
    for(int base=4*lane;base<width;base+=128) {
        #pragma unroll
        for(int i=0;i<4;i++) v[i]=__fadd_rn(v[i],__fmul_rn(h[row*width+base+i],h[row*width+base+i]));
    }
    float sum=__fadd_rn(__fadd_rn(__fadd_rn(v[0],v[1]),v[2]),v[3]);
    #pragma unroll
    for(int delta=1;delta<32;delta*=2) sum=__fadd_rn(sum,__shfl_down_sync(0xffffffff,sum,delta));
    sum=__shfl_sync(0xffffffff,sum,0);
    float mean=__fmul_rn(sum,__fdiv_rn(1.0f,(float)width));
    float inv=rsqrtf(__fadd_rn(mean,eps));
    for(int c=lane;c<width;c+=32) out[row*width+c]=__fmul_rn(__fmul_rn(h[row*width+c],inv),scale[c]);
}
extern "C" int router_normalize_warp(const float* h,const float* scale,float* out,int rows,int width,float eps,void* stream)
{
    NormalizeWarp<<<(rows+3)/4,128,0,(cudaStream_t)stream>>>(h,scale,out,rows,width,eps);
    return (int)cudaGetLastError();
}

__global__ void NormalizeGated(const float* x,const float* z,const float* scale,float* out,int rows,int width,float eps)
{
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int lane=threadIdx.x%32;
    if(row>=rows)return;
    float v[4]={};
    for(int base=lane;base<width;base+=128) {
        #pragma unroll
        for(int i=0;i<4;i++)if(base+32*i<width) {
            float a=x[row*width+base+32*i];
            v[i]=__fadd_rn(v[i],__fmul_rn(a,a));
        }
    }
    float sum=__fadd_rn(__fadd_rn(__fadd_rn(v[0],v[1]),v[2]),v[3]);
    #pragma unroll
    for(int d=1;d<32;d*=2)sum=__fadd_rn(sum,__shfl_down_sync(0xffffffff,sum,d));
    sum=__shfl_sync(0xffffffff,sum,0);
    float inv=rsqrtf(__fadd_rn(__fmul_rn(sum,__fdiv_rn(1.0f,(float)width)),eps));
    for(int c=lane;c<width;c+=32) {
        float gate=z[row*width+c];
        float silu=__fdiv_rn(gate,__fadd_rn(1.0f,expf(-gate)));
        out[row*width+c]=__fmul_rn(__fmul_rn(scale[c],__fmul_rn(x[row*width+c],inv)),silu);
    }
}
extern "C" int router_normalize_gated(const float* x,const float* z,const float* scale,float* out,int rows,int width,float eps,void* stream)
{
    if(width!=128 || rows<1)return (int)cudaErrorInvalidValue;
    NormalizeGated<<<(rows+3)/4,128,0,(cudaStream_t)stream>>>(x,z,scale,out,rows,width,eps);
    return (int)cudaGetLastError();
}

extern "C" int router_project(const float* x,const float* w,float* out,
                              int rows,int width,int experts,int variant,void* stream)
{
    if(rows<1||width<1||width%32||experts<1) return (int)cudaErrorInvalidValue;
    dim3 grid((rows*experts+127)/128),block(128);
    cudaStream_t s=(cudaStream_t)stream;
    if(variant>=210 && variant<242) {
        ProjectChunkStreams<<<grid,block,0,s>>>(x,w,out,rows,width,experts,variant-209);
        return (int)cudaGetLastError();
    }
    if(variant>=242 && variant<250) {
        switch(variant) {
            case 242:Project<32,false,false,true><<<grid,block,0,s>>>(x,w,out,rows,width,experts);break;
            case 243:Project<32,false,true,true><<<grid,block,0,s>>>(x,w,out,rows,width,experts);break;
            case 244:Project<64,false,false,true><<<grid,block,0,s>>>(x,w,out,rows,width,experts);break;
            case 245:Project<64,false,true,true><<<grid,block,0,s>>>(x,w,out,rows,width,experts);break;
            case 246:Project<128,false,false,true><<<grid,block,0,s>>>(x,w,out,rows,width,experts);break;
            case 247:Project<128,false,true,true><<<grid,block,0,s>>>(x,w,out,rows,width,experts);break;
            case 248:Project<256,false,false,true><<<grid,block,0,s>>>(x,w,out,rows,width,experts);break;
            case 249:Project<256,false,true,true><<<grid,block,0,s>>>(x,w,out,rows,width,experts);break;
        }
        return (int)cudaGetLastError();
    }
    if(variant>=179 && variant<210) {
        ProjectSliced<<<grid,block,0,s>>>(x,w,out,rows,width,experts,1,variant-177);
        return (int)cudaGetLastError();
    }
    if(variant>=79 && variant<179) {
        int i=variant-79;
        ProjectSliced<<<grid,block,0,s>>>(x,w,out,rows,width,experts,8<<(i%4),8+i/4);
        return (int)cudaGetLastError();
    }
    if(variant==78) {
        ProjectSliced<<<grid,block,0,s>>>(x,w,out,rows,width,experts,1,5);
        return (int)cudaGetLastError();
    }
    if(variant>=58 && variant<78) {
        int i=variant-58;
        ProjectSliced<<<grid,block,0,s>>>(x,w,out,rows,width,experts,8<<(i%4),3+i/4);
        return (int)cudaGetLastError();
    }
    if(variant>=16 && variant<58) {
        ProjectPermuted<<<grid,block,0,s>>>(x,w,out,rows,width,experts,variant-16);
        return (int)cudaGetLastError();
    }
    #define LAUNCH(N,C,S) Project<N,C,S><<<grid,block,0,s>>>(x,w,out,rows,width,experts)
    switch(variant) {
      case 0: LAUNCH(1,false,false);break;
      case 1: LAUNCH(2,false,false);break;
      case 2: LAUNCH(4,false,false);break;
      case 3: LAUNCH(8,false,false);break;
      case 4: LAUNCH(16,false,false);break;
      case 5: LAUNCH(32,false,false);break;
      case 6: LAUNCH(2,true,false);break;
      case 7: LAUNCH(4,true,false);break;
      case 8: LAUNCH(8,true,false);break;
      case 9: LAUNCH(16,true,false);break;
      case 10: LAUNCH(32,true,false);break;
      case 11: LAUNCH(1,false,true);break;
      case 12: LAUNCH(4,false,true);break;
      case 13: LAUNCH(8,false,true);break;
      case 14: LAUNCH(16,false,true);break;
      case 15: LAUNCH(32,false,true);break;
      default:return (int)cudaErrorInvalidValue;
    }
    return (int)cudaGetLastError();
}
