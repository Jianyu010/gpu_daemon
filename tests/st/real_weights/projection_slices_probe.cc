// CPU-only arithmetic order diagnosis; no CUDA/runtime state is touched.
#include <cmath>
#include <cstdint>
extern "C" void sliced_projection(const float* x,const float* w,float* out,
    int rows,int columns,int width,int slices,int streams4) {
    const int chunk=(width+slices-1)/slices;
    #pragma omp parallel for
    for(int item=0;item<rows*columns;item++) {
        const float* a=x+(item/columns)*width;
        const float* b=w+(item%columns)*width;float total=0;
        for(int begin=0;begin<width;begin+=chunk) {
            float p[4]={};
            for(int k=begin;k<width && k<begin+chunk;k++) {
                int index=streams4?((k-begin)%32)/8:0;
                p[index]=std::fma(a[k],b[k],p[index]);
            }
            float sum=streams4?((p[0]+p[1])+(p[2]+p[3])):p[0];
            total=total+sum;
        }
        out[item]=total;
    }
}
