#ifdef _WIN32
#include <windows.h>
#endif
#include <glad/glad.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <liteviz/cuda_renderer.h>
#include <liteviz/dataloader.h>
#include <liteviz/shader.h>
#include <cuda_rasterizer/rasterizer.h>
#include <algorithm>
#include <stdexcept>

namespace {
void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}
struct DeviceBuffer {
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    char* ptr = nullptr;
    size_t capacity = 0;
    ~DeviceBuffer() { cudaFree(ptr); }
    void reset() { cudaFree(ptr); ptr = nullptr; capacity = 0; }
    char* reserve(size_t size) {
        if (size > capacity) {
            reset();
            size_t available, total;
            check(cudaMemGetInfo(&available, &total), "CUDA memory budget");
            if (size + 128ull * 1024 * 1024 > available)
                throw std::runtime_error("CUDA VRAM budget exceeded; reduce Sampling Ratio or window size.");
            check(cudaMalloc(reinterpret_cast<void**>(&ptr), size), "cudaMalloc");
            capacity = size;
        }
        return ptr;
    }
    float* floats() { return reinterpret_cast<float*>(ptr); }
    void upload(const float* source, size_t count) {
        reserve(count * sizeof(float));
        check(cudaMemcpy(ptr, source, count * sizeof(float), cudaMemcpyHostToDevice), "Upload CUDA input");
    }
};
}

struct CudaRenderer::Impl {
    DeviceBuffer means, rotations, scales, opacities, sh, parameters, filteredMeans;
    DeviceBuffer geometry, binning, image, output, rgba;
    cudaGraphicsResource* resource = nullptr;
    unsigned char* host = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    GLuint pbo = 0, texture = 0, vao = 0;
    std::unique_ptr<Shader> shader;
    int width = 0, height = 0, count = 0, maxDegree = 0;
    float gpuMs = 0;
    bool allowInterop = true;

    ~Impl() {
        releaseImage();
        if (vao) glDeleteVertexArrays(1, &vao);
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }
    void releaseImage() {
        if (resource) { cudaGraphicsUnregisterResource(resource); resource = nullptr; }
        if (pbo) { glDeleteBuffers(1, &pbo); pbo = 0; }
        if (texture) { glDeleteTextures(1, &texture); texture = 0; }
        if (host) { cudaFreeHost(host); host = nullptr; }
        output.reset(); rgba.reset();
        width = height = 0;
    }
    void resize(int w, int h) {
        if (width == w && height == h) return;
        check(cudaDeviceSynchronize(), "Resize synchronization");
        releaseImage();
        size_t pixels = size_t(w) * h;
        output.reserve(pixels * 3 * sizeof(float));
        glGenTextures(1, &texture);
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        if (allowInterop) {
            glGenBuffers(1, &pbo);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
            glBufferData(GL_PIXEL_UNPACK_BUFFER, pixels * 4, nullptr, GL_STREAM_DRAW);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
            cudaError_t result = cudaGraphicsGLRegisterBuffer(&resource, pbo, cudaGraphicsRegisterFlagsWriteDiscard);
            if (result != cudaSuccess) {
                std::cerr << "CUDA/OpenGL PBO interop unavailable (" << cudaGetErrorString(result)
                          << "); using pinned-host staging (Optimus fallback).\n";
                cudaGetLastError();
                resource = nullptr;
                allowInterop = false;
                glDeleteBuffers(1, &pbo); pbo = 0;
            }
        }
        if (!resource) {
            rgba.reserve(pixels * 4);
            check(cudaHostAlloc(reinterpret_cast<void**>(&host), pixels * 4, cudaHostAllocDefault), "Pinned staging allocation");
        }
        width = w; height = h;
    }
};

CudaRenderer::CudaRenderer(const GaussianData& data, const std::string& shaders, bool forceStaging)
    : impl(std::make_unique<Impl>()) {
    auto& p = *impl;
    if (!data.size()) throw std::runtime_error("Empty CUDA scene");
    unsigned int deviceCount = 0;
    int devices[8];
    cudaError_t match = cudaGLGetDevices(&deviceCount, devices, 8, cudaGLDeviceListAll);
    p.allowInterop = !forceStaging && match == cudaSuccess && deviceCount > 0;
    if (match != cudaSuccess) cudaGetLastError();
    check(cudaSetDevice(p.allowInterop ? devices[0] : 0), "Select CUDA device");
    if (!p.allowInterop) std::cout << "CUDA presentation: pinned-host staging (forced or no matching GL device).\n";
    cudaDeviceProp properties;
    int device; check(cudaGetDevice(&device), "Current CUDA device");
    check(cudaGetDeviceProperties(&properties, device), "CUDA properties");
    std::cout << "CUDA GPU: " << properties.name << " (sm_" << properties.major << properties.minor << ")\n";
    p.count = static_cast<int>(data.size());
    // Explicit row-major packing: Eigen's MatrixXf::data() is column-major.
    auto upload = [&](DeviceBuffer& target, const Eigen::MatrixXf& matrix, int columns) {
        std::vector<float> packed(data.size() * columns, 0.f);
        for (int i = 0; i < p.count; ++i)
            for (int j = 0; j < std::min<int>(columns, matrix.cols()); ++j)
                packed[size_t(i) * columns + j] = matrix(i, j);
        target.upload(packed.data(), packed.size());
    };
    upload(p.means, data.xyz, 3);
    upload(p.rotations, data.rot, 4);
    upload(p.scales, data.scale, 3);
    upload(p.opacities, data.opacity, 1);
    upload(p.sh, data.sh, 48); // [N,16,3], pad unavailable SH bands with zero.
    for (int d = 1; d <= 3; ++d) if (data.sh_dim() >= 3 * (d+1) * (d+1)) p.maxDegree = d;
    p.parameters.reserve(38 * sizeof(float));
    check(cudaEventCreate(&p.start), "Start event");
    check(cudaEventCreate(&p.stop), "Stop event");
    p.shader = std::make_unique<Shader>((shaders + "/draw_quad.vert").c_str(), (shaders + "/draw_quad.frag").c_str(), false);
    glGenVertexArrays(1, &p.vao);
}
CudaRenderer::~CudaRenderer() = default;
float CudaRenderer::gpuMilliseconds() const { return impl->gpuMs; }
bool CudaRenderer::usesInterop() const { return impl->resource != nullptr; }

void CudaRenderer::render(const CudaFrame& f) {
    if (f.width <= 0 || f.height <= 0) return;
    auto& p = *impl;
    p.resize(f.width, f.height);
    float params[38];
    std::copy_n(f.view, 16, params);
    std::copy_n(f.projection, 16, params + 16);
    std::copy_n(f.camera, 3, params + 32);
    std::copy_n(f.background, 3, params + 35);
    check(cudaEventRecord(p.start), "Record start");
    p.parameters.upload(params, 38);
    float* d = p.parameters.floats();
    const float* means=p.means.floats();
    if(filterActive(f.filter)) {
        p.filteredMeans.reserve(size_t(p.count)*3*sizeof(float));
        applyFilterToMeans(p.count,p.means.floats(),p.scales.floats(),p.opacities.floats(),
                           d,d+32,f.filter,p.filteredMeans.floats());
        check(cudaGetLastError(),"Filter means");
        means=p.filteredMeans.floats();
    }
    CudaRasterizer::Rasterizer::forward(
        [&](size_t n) { return p.geometry.reserve(n); },
        [&](size_t n) { return p.binning.reserve(n); },
        [&](size_t n) { return p.image.reserve(n); },
        p.count, std::clamp(f.degree, 0, p.maxDegree), 16, d + 35, f.width, f.height,
        means, p.sh.floats(), nullptr, p.opacities.floats(), p.scales.floats(), f.scale,
        p.rotations.floats(), nullptr, d, d + 16, d + 32, f.tanX, f.tanY, false, p.output.floats());
    check(cudaGetLastError(), "Official forward rasterizer");
    void* destination = p.rgba.ptr;
    bool mapped = false;
    try {
        if (p.resource) {
            check(cudaGraphicsMapResources(1, &p.resource), "Map CUDA PBO");
            mapped = true;
            size_t bytes;
            check(cudaGraphicsResourceGetMappedPointer(&destination, &bytes, p.resource), "Mapped PBO pointer");
            if (bytes < size_t(f.width) * f.height * 4) throw std::runtime_error("PBO size mismatch");
        }
        planarFloatToRGBA8(p.output.floats(), destination, f.width, f.height);
        check(cudaGetLastError(), "Planar RGBA conversion");
        if (mapped) {
            check(cudaGraphicsUnmapResources(1, &p.resource), "Unmap CUDA PBO");
            mapped = false;
        } else {
            check(cudaMemcpyAsync(p.host, destination, size_t(f.width) * f.height * 4, cudaMemcpyDeviceToHost), "Pinned staging transfer");
        }
        check(cudaEventRecord(p.stop), "Record stop");
        check(cudaEventSynchronize(p.stop), "CUDA frame completion");
        check(cudaEventElapsedTime(&p.gpuMs, p.start, p.stop), "GPU elapsed time");
    } catch (...) {
        if (mapped) cudaGraphicsUnmapResources(1, &p.resource);
        throw;
    }
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, p.texture);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, p.resource ? p.pbo : 0);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, f.width, f.height, GL_RGBA, GL_UNSIGNED_BYTE, p.resource ? nullptr : p.host);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    p.shader->bind(false);
    p.shader->set_uniform("image");
    glBindVertexArray(p.vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glEnable(GL_BLEND);
}
