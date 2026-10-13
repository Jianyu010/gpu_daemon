// Standalone cuBLAS arithmetic diagnosis. Never attach to a persistent runtime.
// The callback makes no CUDA calls; parameter metadata is queried afterwards
// from the driving host thread using CUDA's public cuFuncGetParamInfo API.
#include <cuda.h>
#include <cupti.h>
#include <cstdio>
#include <cstring>

namespace {
CUpti_SubscriberHandle subscriber;
CUfunction function=nullptr;
size_t count=0, offsets[64]={}, sizes[64]={};
bool subscribed=false;
void callback(void*,CUpti_CallbackDomain domain,CUpti_CallbackId id,const CUpti_CallbackData* d) {
    if(domain!=CUPTI_CB_DOMAIN_DRIVER_API || d->callbackSite!=CUPTI_API_ENTER ||
       !d->symbolName || std::strcmp(d->symbolName,"ampere_sgemm_32x128_tn"))return;
    CUfunction f=nullptr;void** params=nullptr;
    unsigned gx=0,gy=0,gz=0;
    if(id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel) {
        auto p=static_cast<const cuLaunchKernel_params*>(d->functionParams);
        f=p->f;params=p->kernelParams;gx=p->gridDimX;gy=p->gridDimY;gz=p->gridDimZ;
    } else if(id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx) {
        auto p=static_cast<const cuLaunchKernelEx_params*>(d->functionParams);
        f=p->f;params=p->kernelParams;gx=p->config->gridDimX;gy=p->config->gridDimY;gz=p->config->gridDimZ;
    } else return;
    if(function && function!=f)return;
    function=f;
    std::fprintf(stderr,"router_launch grid=[%u,%u,%u] params=%zu\n",gx,gy,gz,count);
    if(!params)return;
    for(size_t i=0;i<count;i++) {
        if(!params[i])return;
        std::fprintf(stderr,"param[%zu] offset=%zu bytes=%zu u32=[",i,offsets[i],sizes[i]);
        for(size_t j=0;j+4<=sizes[i];j+=4) {
            unsigned value;std::memcpy(&value,static_cast<const char*>(params[i])+j,4);
            std::fprintf(stderr,"%s%u",j?",":"",value);
        }
        std::fprintf(stderr,"]\n");
    }
}
}

extern "C" int router_launch_begin() {
    CUptiResult code=cuptiSubscribe(&subscriber,reinterpret_cast<CUpti_CallbackFunc>(callback),nullptr);
    if(code!=CUPTI_SUCCESS)return code;
    subscribed=true;
    code=cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
    if(code==CUPTI_SUCCESS)code=cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx);
    return code;
}
extern "C" int router_launch_metadata() {
    if(!function)return -1;
    for(size_t i=0;i<64;i++) {
        size_t offset=0,size=0;
        CUresult code=cuFuncGetParamInfo(function,i,&offset,&size);
        if(code==CUDA_ERROR_INVALID_VALUE){count=i;return 0;}
        if(code!=CUDA_SUCCESS)return code;
        if(size>512)return -2;
        offsets[i]=offset;sizes[i]=size;
    }
    return -3;
}
extern "C" void router_launch_end() {
    if(subscribed){cuptiUnsubscribe(subscriber);subscribed=false;}
}
