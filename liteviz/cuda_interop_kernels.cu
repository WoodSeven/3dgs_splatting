#include "cuda_backend.h"
#include <cuda_runtime.h>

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
