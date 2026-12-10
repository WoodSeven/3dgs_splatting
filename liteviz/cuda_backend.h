#pragma once
#include <cstddef>

// CUDA-facing interface: no Eigen, GLFW, ImGui or OpenGL headers.
void planarFloatToRGBA8(const float* planar, void* rgba, int width, int height);

struct CudaFilter {
    int cropEnabled, cropShape;
    float cropCenter[3], cropRadius, cropHalfExtents[3];
    int scaleFilterEnabled;
    float maxSplatScale;
    int opacityFilterEnabled;
    float minOpacity;
};

#ifdef __CUDACC__
#define LITEVIZ_FILTER_HD __host__ __device__
#else
#define LITEVIZ_FILTER_HD
#endif
// Explicit non-contracted arithmetic makes inclusive sphere boundaries agree
// between MSVC /fp:precise and CUDA, without changing rasterizer math flags.
LITEVIZ_FILTER_HD inline float filterSquare(float x) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(x, x);
#else
    return x*x;
#endif
}
LITEVIZ_FILTER_HD inline float filterAdd(float x, float y) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(x,y);
#else
    return x+y;
#endif
}
LITEVIZ_FILTER_HD inline bool filterActive(const CudaFilter& f) {
    return f.cropEnabled || f.scaleFilterEnabled || f.opacityFilterEnabled;
}
LITEVIZ_FILTER_HD inline bool filterKeeps(const CudaFilter& f, float x, float y, float z,
                                        float sx, float sy, float sz, float opacity) {
    if (f.cropEnabled) {
        float dx=x-f.cropCenter[0], dy=y-f.cropCenter[1], dz=z-f.cropCenter[2];
        if (f.cropShape==0) {
            float squared=filterAdd(filterAdd(filterSquare(dx),filterSquare(dy)),filterSquare(dz));
            if (!(squared<=filterSquare(f.cropRadius))) return false;
        } else if (!(dx<=f.cropHalfExtents[0] && dx>=-f.cropHalfExtents[0] &&
                     dy<=f.cropHalfExtents[1] && dy>=-f.cropHalfExtents[1] &&
                     dz<=f.cropHalfExtents[2] && dz>=-f.cropHalfExtents[2])) return false;
    }
    if (f.scaleFilterEnabled) {
        float largest=sx;
        if(largest<sy)largest=sy;
        if(largest<sz)largest=sz;
        if (!(largest<=f.maxSplatScale)) return false;
    }
    if (f.opacityFilterEnabled && !(opacity>=f.minOpacity)) return false;
    return true;
}
#undef LITEVIZ_FILTER_HD

void applyFilterToMeans(int count, const float* rawMeans, const float* scales,
                        const float* opacities, const float* view3dgs,
                        const float* cameraWorld, const CudaFilter& filter, float* outMeans);

struct CudaFrame {
    int width, height, degree;
    float scale, tanX, tanY;
    float view[16], projection[16], camera[3], background[3];
    CudaFilter filter;
};
