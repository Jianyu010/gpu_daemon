// Public CUDA/CUPTI launch metadata for standalone arithmetic diagnosis.
// Never subscribe while a TAPID persistent runtime is active. Callbacks copy
// parameter bytes only; CUDA metadata queries run on the driving host thread.
#include <cuda.h>
#include <cupti.h>
#include <cstdio>
#include <cstring>

namespace {
struct Function { CUfunction handle; size_t count, sizes[64]; char name[256]; };
Function functions[32]{};
size_t used=0;
CUpti_SubscriberHandle subscriber;
bool subscribed=false;
char launches[32768]{};
size_t length=0;
void callback(void*,CUpti_CallbackDomain domain,CUpti_CallbackId,
              const CUpti_CallbackData* d) {
    if(domain!=CUPTI_CB_DOMAIN_DRIVER_API || d->callbackSite!=CUPTI_API_ENTER || !d->symbolName)return;
    if(!std::strstr(d->symbolName,"gemm") && !std::strstr(d->symbolName,"gemv"))return;
    CUfunction f=nullptr;void** args=nullptr;unsigned gx=0,gy=0,gz=0;
    if(!std::strcmp(d->functionName,"cuLaunchKernel")) {
        auto p=static_cast<const cuLaunchKernel_params*>(d->functionParams);
        f=p->f;args=p->kernelParams;gx=p->gridDimX;gy=p->gridDimY;gz=p->gridDimZ;
    } else if(!std::strcmp(d->functionName,"cuLaunchKernelEx")) {
        auto p=static_cast<const cuLaunchKernelEx_params*>(d->functionParams);
        f=p->f;args=p->kernelParams;gx=p->config->gridDimX;gy=p->config->gridDimY;gz=p->config->gridDimZ;
    } else return;
    size_t index=0;while(index<used && functions[index].handle!=f)++index;
    if(index==used) {
        if(used==32)return;
        functions[used].handle=f;std::snprintf(functions[used].name,256,"%s",d->symbolName);++used;
    }
    auto& entry=functions[index];
    if(length>sizeof(launches)-4096)return;
    length+=std::snprintf(launches+length,sizeof(launches)-length,"%s{\"name\":\"%s\",\"grid\":[%u,%u,%u],\"parameters\":[",length?",":"",entry.name,gx,gy,gz);
    for(size_t i=0;i<entry.count && args;i++) {
        length+=std::snprintf(launches+length,sizeof(launches)-length,"%s[",i?",":"");
        for(size_t j=0;j+4<=entry.sizes[i];j+=4) {
            unsigned v;std::memcpy(&v,static_cast<const char*>(args[i])+j,4);
            length+=std::snprintf(launches+length,sizeof(launches)-length,"%s%u",j?",":"",v);
        }
        length+=std::snprintf(launches+length,sizeof(launches)-length,"]");
    }
    length+=std::snprintf(launches+length,sizeof(launches)-length,"]}");
}
}
extern "C" int projection_inventory_begin() {
    auto code=cuptiSubscribe(&subscriber,reinterpret_cast<CUpti_CallbackFunc>(callback),nullptr);
    if(code!=CUPTI_SUCCESS)return code;
    subscribed=true;
    code=cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
    if(code==CUPTI_SUCCESS)code=cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx);
    return code;
}
extern "C" int projection_inventory_metadata() {
    for(size_t i=0;i<used;i++) {
        auto& entry=functions[i];
        for(size_t j=0;j<64;j++) {
            size_t offset=0,size=0;auto code=cuFuncGetParamInfo(entry.handle,j,&offset,&size);
            if(code==CUDA_ERROR_INVALID_VALUE){entry.count=j;break;}
            if(code!=CUDA_SUCCESS || size>512)return -1;
            entry.sizes[j]=size;
        }
    }
    length=0;launches[0]=0;return 0;
}
extern "C" const char* projection_inventory_read() {return launches;}
extern "C" void projection_inventory_end() {
    if(subscribed){cuptiUnsubscribe(subscriber);subscribed=false;}
}
