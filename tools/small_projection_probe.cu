#include <cuda_runtime.h>
__global__ void SmallOrders(const float* x,const float* w,float* out,int rows,int columns,
    int lanes,int unroll,int layout,int separate,int independent,int merge,int descending) {
    int item=blockIdx.x*blockDim.x+threadIdx.x;if(item>=rows*columns)return;
    const float* a=x+(item/columns)*1024;const float* b=w+(item%columns)*1024;
    float p[128]={};
    for(int base=0;base<1024;base+=lanes*unroll)for(int lane=0;lane<lanes;lane++)for(int j=0;j<unroll;j++) {
        int k=base+(layout?lane+lanes*j:lane*unroll+j),index=independent?lane*unroll+j:lane;
        if(separate)p[index]=__fadd_rn(p[index],__fmul_rn(a[k],b[k]));
        else p[index]=__fmaf_rn(a[k],b[k],p[index]);
    }
    float v[32]={};
    for(int lane=0;lane<lanes;lane++) {
        if(!independent){v[lane]=p[lane];continue;}
        float* z=p+lane*unroll;
        if(merge==0)for(int j=0;j<unroll;j++)v[lane]=__fadd_rn(v[lane],z[j]);
        else if(merge==1)for(int j=unroll-1;j>=0;j--)v[lane]=__fadd_rn(v[lane],z[j]);
        else if(merge==2) {
            for(int stride=1;stride<unroll;stride*=2)for(int j=0;j<unroll;j+=2*stride)z[j]=__fadd_rn(z[j],z[j+stride]);
            v[lane]=z[0];
        } else {
            for(int stride=unroll/2;stride;stride/=2)for(int j=0;j<stride;j++)z[j]=__fadd_rn(z[j],z[j+stride]);
            v[lane]=z[0];
        }
    }
    if(descending)for(int stride=lanes/2;stride;stride/=2)for(int j=0;j<stride;j++)v[j]=__fadd_rn(v[j],v[j+stride]);
    else for(int stride=1;stride<lanes;stride*=2)for(int j=0;j<lanes;j+=2*stride)v[j]=__fadd_rn(v[j],v[j+stride]);
    out[item]=v[0];
}
extern "C" int small_orders(const float* x,const float* w,float* out,int rows,int columns,
    int lanes,int unroll,int layout,int separate,int independent,int merge,int descending,void* stream) {
    if(lanes<1 || lanes>32 || unroll<1 || unroll>128/lanes ||
       (lanes&(lanes-1)) || (unroll&(unroll-1)) || columns<1 || rows<1)return cudaErrorInvalidValue;
    SmallOrders<<<(rows*columns+127)/128,128,0,(cudaStream_t)stream>>>(x,w,out,rows,columns,lanes,unroll,layout,separate,independent,merge,descending);
    return cudaGetLastError();
}
__global__ void PreciseSmall(const float* x,const float* w,float* out,int rows,int columns) {
    int item=blockIdx.x*blockDim.x+threadIdx.x;if(item>=rows*columns)return;
    double sum=0;for(int k=0;k<1024;k++)sum+=(double)x[(item/columns)*1024+k]*(double)w[(item%columns)*1024+k];
    out[item]=(float)sum;
}
extern "C" int small_precise(const float* x,const float* w,float* out,int rows,int columns,void* stream) {
    PreciseSmall<<<(rows*columns+127)/128,128,0,(cudaStream_t)stream>>>(x,w,out,rows,columns);return cudaGetLastError();
}
__global__ void SerialTile(const float* x,const float* w,float* out,int rows,int columns,int lanes,int chunk) {
    int item=blockIdx.x*blockDim.x+threadIdx.x;if(item>=rows*columns)return;
    const float* a=x+(item/columns)*1024;const float* b=w+(item%columns)*1024;
    float totals[32]={};
    for(int begin=0;begin<1024;begin+=chunk)for(int p=0;p<lanes;p++) {
        float partial=0;for(int k=begin+p;k<1024 && k<begin+chunk;k+=lanes)partial=__fmaf_rn(a[k],b[k],partial);
        totals[p]=__fadd_rn(totals[p],partial);
    }
    float sum=totals[0];for(int p=1;p<lanes;p++)sum=__fadd_rn(sum,totals[p]);out[item]=sum;
}
extern "C" int small_serial_tile(const float* x,const float* w,float* out,int rows,int columns,int lanes,int chunk,void* stream) {
    SerialTile<<<(rows*columns+127)/128,128,0,(cudaStream_t)stream>>>(x,w,out,rows,columns,lanes,chunk);return cudaGetLastError();
}
