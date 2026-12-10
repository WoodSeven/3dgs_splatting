#include <cuda_runtime.h>
#include "cuda_backend.h"

__global__ void filterMeans(int count,const float* raw,const float* scales,const float* opacity,
                            const float* view,const float* camera,CudaFilter filter,float* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    bool keep=filterKeeps(filter,raw[3*i],raw[3*i+1],raw[3*i+2],
                          scales[3*i],scales[3*i+1],scales[3*i+2],opacity[i]);
    for(int j=0;j<3;++j)output[3*i+j]=keep?raw[3*i+j]:camera[j]-10.f*view[2+4*j];
}
void applyFilterToMeans(int count,const float* raw,const float* scales,const float* opacity,
                        const float* view,const float* camera,const CudaFilter& filter,float* output) {
    if(count>0)filterMeans<<<(count+255)/256,256>>>(count,raw,scales,opacity,view,camera,filter,output);
}

__global__ void convertPlanar(const float* src, uchar4* dst, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = w * h;
    if (i >= n) return;
    int out = (h - 1 - i / w) * w + i % w;
    dst[out] = make_uchar4(
        static_cast<unsigned char>(255.f * fminf(1.f, fmaxf(0.f, src[i])) + .5f),
        static_cast<unsigned char>(255.f * fminf(1.f, fmaxf(0.f, src[n+i])) + .5f),
        static_cast<unsigned char>(255.f * fminf(1.f, fmaxf(0.f, src[2*n+i])) + .5f), 255);
}
void planarFloatToRGBA8(const float* planar, void* rgba, int width, int height) {
    convertPlanar<<<(width * height + 255) / 256, 256>>>(planar, static_cast<uchar4*>(rgba), width, height);
}
