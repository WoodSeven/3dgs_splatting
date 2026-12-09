#pragma once
#include <cstddef>

// CUDA-facing interface: no Eigen, GLFW, ImGui or OpenGL headers.
void planarFloatToRGBA8(const float* planar, void* rgba, int width, int height);

struct CudaFrame {
    int width, height, degree;
    float scale, tanX, tanY;
    float view[16], projection[16], camera[3], background[3];
};
