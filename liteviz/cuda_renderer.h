#pragma once
#include <memory>
#include <string>
#include "cuda_backend.h"

struct GaussianData;
class CudaRenderer {
public:
    // Construct/destroy while the viewer's GL context is current.
    explicit CudaRenderer(const GaussianData& data, const std::string& shaderDirectory, bool forceStaging = false);
    ~CudaRenderer();
    CudaRenderer(const CudaRenderer&) = delete;
    CudaRenderer& operator=(const CudaRenderer&) = delete;
    void render(const CudaFrame& frame);
    float gpuMilliseconds() const;
    bool usesInterop() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
