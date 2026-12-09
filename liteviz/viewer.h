#pragma once
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>
#include <liteviz/renderer.h>
#include <liteviz/resources.h>
#ifdef LITEVIZ_HAS_CUDA
#include <liteviz/cuda_renderer.h>
#endif
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <stdexcept>

class LiteViewer {
    using Clock = std::chrono::steady_clock;
    inline static LiteViewer* viewer = nullptr;
    std::string title;
    Viewport viewport;
    GLFWwindow* window = nullptr;
    bool imguiReady = false, glfwReady = false, pendingResample = false;
    bool cameraInitialized = false, forceStaging = false, dragging = false;
    Eigen::Vector2f previousMouse = Eigen::Vector2f::Zero();
    Eigen::Vector4f clearColor{.2f, .2f, .2f, 1.f};
    GaussianData fullData, sampledData;
    RenderConfig config;
    std::unique_ptr<Renderer> renderer;
    std::unique_ptr<Shader> splatShader;
#ifdef LITEVIZ_HAS_CUDA
    std::unique_ptr<CudaRenderer> cudaRenderer;
#endif
    int backend = 0;
    float sampleRatio = .1f, renderMs = 0, gpuMs = 0;
    GLuint timeQuery = 0;
    bool queryPending = false;
    std::string backendError;

    static double milliseconds(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b-a).count();
    }
    bool capturesMouse() const { return imguiReady && ImGui::GetIO().WantCaptureMouse; }
    void ensureCuda() {
#ifdef LITEVIZ_HAS_CUDA
        if (!cudaRenderer) cudaRenderer = std::make_unique<CudaRenderer>(sampledData, Resources::locate("liteviz/shaders"), forceStaging);
#else
        throw std::runtime_error("This build has no CUDA backend");
#endif
    }
    void switchBackend(int selected) {
        if (selected == 1) {
            try { ensureCuda(); }
            catch (const std::exception& error) {
                backendError = error.what();
                std::cerr << "CUDA unavailable: " << backendError << "\n";
                backend = 0; return;
            }
        }
        backend = selected;
    }
    void applySampling() {
        // Release old GPU allocations before constructing replacements.
#ifdef LITEVIZ_HAS_CUDA
        cudaRenderer.reset();
#endif
        renderer.reset();
        sampledData = sampleRatio >= 1.f ? fullData : GaussianData::downsample_random(fullData, sampleRatio);
        renderer = std::make_unique<Renderer>(sampledData, splatShader.get());
        config.num_primitives = sampledData.size(); config.max_sh_dim = sampledData.sh_dim();
        backendError.clear();
        if (!cameraInitialized) {
            viewport.camera.setRotationCenter(fullData.xyz.colwise().mean());
            cameraInitialized = true;
        }
        if (backend == 1) switchBackend(1);
    }
    bool init() {
        if (!glfwInit()) return false;
        glfwReady = true;
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        window = glfwCreateWindow(viewport.windowSize.x(), viewport.windowSize.y(), title.c_str(), nullptr, nullptr);
        if (!window) return false;
        glfwMakeContextCurrent(window);
        if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
            std::cerr << "GLAD init failed\n"; return false;
        }
        std::cout << "OpenGL GPU: " << glGetString(GL_RENDERER) << "\n";
        glfwSwapInterval(0);
        glfwSetMouseButtonCallback(window, mouseButtonCallback);
        glfwSetCursorPosCallback(window, cursorPosCallback);
        glfwSetScrollCallback(window, scrollCallback);
        IMGUI_CHECKVERSION(); ImGui::CreateContext();
        ImGui::GetIO().IniFilename = nullptr;
        ImGui::GetIO().ConfigWindowsMoveFromTitleBarOnly = true;
        ImGui::StyleColorsDark();
        ImGui_ImplGlfw_InitForOpenGL(window, true); ImGui_ImplOpenGL3_Init("#version 430 core");
        imguiReady = true;
        try {
            auto font = Resources::locate("liteviz/assets/JetBrainsMono-Regular.ttf");
            ImGui::GetIO().Fonts->AddFontFromFileTTF(font.c_str(), 17.f);
        } catch (const std::exception&) { ImGui::GetIO().Fonts->AddFontDefault(); }
        auto shaders = Resources::locate("liteviz/shaders");
        std::cout << "Shader resources: " << shaders << "\n";
        splatShader = std::make_unique<Shader>((shaders+"/draw_splat.vert").c_str(), (shaders+"/draw_splat.frag").c_str(), false);
        glGenQueries(1, &timeQuery); updateWindowSize(); applySampling(); return true;
    }
    void shutdown() {
        if (window) glfwMakeContextCurrent(window);
#ifdef LITEVIZ_HAS_CUDA
        cudaRenderer.reset();
#endif
        renderer.reset(); splatShader.reset();
        if (timeQuery) { glDeleteQueries(1, &timeQuery); timeQuery = 0; }
        if (imguiReady) {
            ImGui_ImplOpenGL3_Shutdown(); ImGui_ImplGlfw_Shutdown(); ImGui::DestroyContext(); imguiReady = false;
        }
        if (window) { glfwDestroyWindow(window); window = nullptr; }
        if (glfwReady) { glfwTerminate(); glfwReady = false; }
    }
    void updateWindowSize() {
        glfwGetWindowSize(window, &viewport.windowSize.x(), &viewport.windowSize.y());
        glfwGetFramebufferSize(window, &viewport.frameBufferSize.x(), &viewport.frameBufferSize.y());
        glViewport(0, 0, viewport.frameBufferSize.x(), viewport.frameBufferSize.y());
    }
    void renderScene(bool synchronize = false) {
        if (viewport.frameBufferSize.x() <= 0 || viewport.frameBufferSize.y() <= 0) return;
        viewport.setFoV(config.fov); glClearBufferfv(GL_COLOR, 0, clearColor.data());
        auto begin = Clock::now();
        if (backend == 0) {
            if (queryPending) {
                GLint available; glGetQueryObjectiv(timeQuery, GL_QUERY_RESULT_AVAILABLE, &available);
                if (available || synchronize) {
                    GLuint64 elapsed; glGetQueryObjectui64v(timeQuery, GL_QUERY_RESULT, &elapsed);
                    gpuMs = static_cast<float>(elapsed * 1.e-6);
                }
            }
            glBeginQuery(GL_TIME_ELAPSED, timeQuery);
            renderer->config() = config; renderer->render(viewport);
            glEndQuery(GL_TIME_ELAPSED); queryPending = true;
        } else {
#ifdef LITEVIZ_HAS_CUDA
            CudaFrame frame{};
            frame.width = viewport.frameBufferSize.x(); frame.height = viewport.frameBufferSize.y();
            frame.degree = std::min<int>(3, config.render_mode); frame.scale = config.scale_modifier;
            auto tan = viewport.getTanXY(); frame.tanX = tan.x(); frame.tanY = tan.y();
            Eigen::Matrix4f flip = Eigen::Matrix4f::Identity(); flip(1,1) = flip(2,2) = -1.f;
            Eigen::Matrix4f view = flip * viewport.getViewMatrix();
            Eigen::Matrix4f proj = Eigen::Matrix4f::Zero();
            proj(0,0) = 1.f / tan.x(); proj(1,1) = 1.f / tan.y();
            proj(2,2) = viewport.zFar / (viewport.zFar - viewport.zNear);
            proj(2,3) = -viewport.zFar * viewport.zNear / (viewport.zFar - viewport.zNear); proj(3,2) = 1.f;
            Eigen::Matrix4f full = proj * view;
            std::copy_n(view.data(), 16, frame.view); std::copy_n(full.data(), 16, frame.projection);
            auto camera = viewport.camera.getPosition(); std::copy_n(camera.data(), 3, frame.camera);
            std::copy_n(clearColor.data(), 3, frame.background);
            try { cudaRenderer->render(frame); gpuMs = cudaRenderer->gpuMilliseconds(); }
            catch (const std::exception& error) {
                backendError = error.what();
                std::cerr << "CUDA render failed; falling back to OpenGL: " << backendError << "\n";
                cudaRenderer.reset(); backend = 0;
                if (synchronize) throw;
                return;
            }
#endif
        }
        if (synchronize) {
            glFinish();
            if (backend == 0) {
                GLuint64 elapsed; glGetQueryObjectui64v(timeQuery, GL_QUERY_RESULT, &elapsed);
                gpuMs = static_cast<float>(elapsed * 1.e-6);
            }
        }
        renderMs = static_cast<float>(milliseconds(begin, Clock::now()));
    }
    void configuration() {
        ImGui_ImplOpenGL3_NewFrame(); ImGui_ImplGlfw_NewFrame(); ImGui::NewFrame();
        ImGui::SetNextWindowSize(ImVec2(380, 0));
        ImGui::Begin("Configuration", nullptr, ImGuiWindowFlags_NoResize | ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::TextUnformatted("Render Backend");
        if (ImGui::RadioButton("OpenGL (Instanced)", backend == 0)) switchBackend(0);
#ifdef LITEVIZ_HAS_CUDA
        if (ImGui::RadioButton("CUDA (Tile-Based)", backend == 1)) switchBackend(1);
        if (backend == 1) ImGui::TextUnformatted(cudaRenderer->usesInterop() ? "CUDA-GL PBO interop" : "Pinned-host staging fallback");
#else
        ImGui::TextDisabled("CUDA disabled in this build");
#endif
        if (!backendError.empty()) ImGui::TextWrapped("CUDA: %s", backendError.c_str());
        const char* modes[] = {"SH-0", "SH-1", "SH-2", "SH-3", "DEPTH", "GAUSS BALL", "SURFEL (SH-3 stub)"};
        int mode = config.render_mode;
        if (backend == 1 && mode > 3) ImGui::TextDisabled("GL debug mode: CUDA displays SH-3");
        if (ImGui::Combo("Render Mode", &mode, modes, backend == 1 ? 4 : 7)) config.render_mode = static_cast<RenderConfig::RenderMode>(mode);
        ImGui::SliderFloat("Scale", &config.scale_modifier, .01f, 3.f);
        ImGui::SliderFloat("FoV", &config.fov, 10.f, 120.f);
        if (ImGui::Button("Reset Scale / FoV")) { config.scale_modifier = 1.f; config.fov = 60.f; }
        ImGui::ColorEdit3("Background", clearColor.data());
        if (ImGui::Checkbox("VSync", &config.vsync)) glfwSwapInterval(config.vsync ? 1 : 0);
        if (backend == 0) {
            ImGui::Checkbox("Depth Sort", &config.depth_sort);
            ImGui::SameLine(); if (ImGui::Button("Sort Once")) renderer->sortOnce(viewport);
            if (ImGui::Button("Cull Once")) { renderer->cullOnce(viewport); config.num_primitives = renderer->config().num_primitives; }
            ImGui::SameLine(); if (ImGui::Button("Reset Culling")) { renderer->resetCulling(); config.num_primitives = sampledData.size(); }
        } else ImGui::TextDisabled("CUDA sorts / culls on GPU every frame");
        ImGui::SetNextItemWidth(190);
        ImGui::SliderFloat("Sampling Ratio", &sampleRatio, .01f, 1.f, "%.2f");
        if (ImGui::Button("Resample")) pendingResample = true;
        ImGui::Text("Primitive Count: %zu", backend == 1 ? sampledData.size() : config.num_primitives);
        ImGui::Text("FPS: %.1f", ImGui::GetIO().Framerate);
        ImGui::Text("Render wall: %.2f ms | GPU: %.2f ms", renderMs, gpuMs);
        ImGui::End(); ImGui::Render(); ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    }
    std::vector<unsigned char> capture(const std::filesystem::path& file) {
        int w = viewport.frameBufferSize.x(), h = viewport.frameBufferSize.y();
        std::vector<unsigned char> pixels(size_t(w)*h*3);
        glPixelStorei(GL_PACK_ALIGNMENT, 1); glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
        std::ofstream out(file, std::ios::binary); out << "P6\n" << w << " " << h << "\n255\n";
        for (int y = h-1; y >= 0; --y) out.write(reinterpret_cast<char*>(pixels.data()+size_t(y)*w*3), size_t(w)*3);
        if (!out) throw std::runtime_error("Cannot write capture");
        return pixels;
    }
    void benchmark(const std::filesystem::path& directory) {
        std::filesystem::create_directories(directory);
        sampleRatio = 1.f; config.depth_sort = true; config.vsync = false; glfwSwapInterval(0); applySampling();
        // Fit the small test scene once, then freeze this pose for both backends.
        std::vector<float> distances; distances.reserve(fullData.size());
        Eigen::Vector3f center = viewport.camera.getCenter();
        for (int i = 0; i < fullData.xyz.rows(); ++i) distances.push_back((fullData.xyz.row(i).transpose()-center).norm());
        auto quantile = distances.begin() + distances.size()*95/100;
        std::nth_element(distances.begin(), quantile, distances.end());
        viewport.camera.setDistance(std::max(.5f, *quantile*2.5f));
        auto fixedView = viewport.getViewMatrix();
        std::ofstream cameraFile(directory / "camera.txt");
        cameraFile << "view (row print, column-major in memory):\n" << fixedView << "\nposition: " << viewport.camera.getPosition().transpose() << "\n";
        std::ofstream csv(directory / "benchmark.csv");
        csv << "backend,width,height,points,ratio,sh,scale,fov,frames,fps,frame_ms,render_wall_ms,gpu_ms,presentation\n";
        std::vector<unsigned char> reference;
        for (int selected = 0; selected < 2; ++selected) {
#ifndef LITEVIZ_HAS_CUDA
            if (selected == 1) break;
#endif
            switchBackend(selected);
            if (backend != selected) throw std::runtime_error(backendError);
            auto warmup = Clock::now();
            for (int i = 0; i < 30 || milliseconds(warmup, Clock::now()) < 500; ++i) { renderScene(true); glfwSwapBuffers(window); glfwPollEvents(); }
            double framesMs = 0, walls = 0, gpu = 0;
            int frames = 0;
            for (; frames < 120 || framesMs < 2000; ++frames) {
                auto start = Clock::now(); renderScene(true); glfwSwapBuffers(window); glfwPollEvents();
                framesMs += milliseconds(start, Clock::now()); walls += renderMs; gpu += gpuMs;
            }
            renderScene(true);
            auto pixels = capture(directory / (selected == 0 ? "opengl.ppm" : "cuda.ppm"));
            std::string presentation = "OpenGL";
#ifdef LITEVIZ_HAS_CUDA
            if (selected == 1) presentation = cudaRenderer->usesInterop() ? "PBO interop" : "pinned staging";
#endif
            csv << (selected == 0 ? "OpenGL" : "CUDA") << ',' << viewport.frameBufferSize.x() << ',' << viewport.frameBufferSize.y()
                << ',' << sampledData.size() << ",1,3,1,60," << frames << ',' << frames*1000/framesMs << ',' << framesMs/frames
                << ',' << walls/frames << ',' << gpu/frames << ',' << presentation << '\n';
            if (selected == 0) reference = pixels;
            else {
                double squared = 0, absolute = 0; size_t changed = 0;
                for (size_t i = 0; i < pixels.size(); ++i) {
                    double diff = double(pixels[i])-reference[i]; squared += diff*diff; absolute += std::abs(diff); if (std::abs(diff) > 16) ++changed;
                }
                std::ofstream metrics(directory / "comparison.txt");
                metrics << "RGB MAE (0..255): " << absolute/pixels.size() << "\nPSNR dB: " << 10*std::log10(255.*255.*pixels.size()/std::max(squared,1.e-12))
                        << "\nChannels with abs error >16: " << 100.*changed/pixels.size() << "%\n";
            }
            if (!viewport.getViewMatrix().isApprox(fixedView)) throw std::runtime_error("Camera changed during backend switch");
        }
        std::ofstream validation(directory / "validation.txt");
        for (int selected = 0; selected < 2; ++selected) {
#ifndef LITEVIZ_HAS_CUDA
            if (selected == 1) break;
#endif
            switchBackend(selected);
            if (backend != selected) throw std::runtime_error(backendError);
            for (int uiFrame = 0; uiFrame < 120; ++uiFrame) {
                renderScene(true); configuration(); glfwSwapBuffers(window); glfwPollEvents();
            }
            renderScene(true); configuration(); glFinish();
            capture(directory / (selected ? "cuda-ui.ppm" : "opengl-ui.ppm"));
            auto beforeMouse = viewport.getViewMatrix();
            ImGui::GetIO().WantCaptureMouse = true;
            scrollCallback(window, 0, 1);
            mouseButtonCallback(window, GLFW_MOUSE_BUTTON_LEFT, GLFW_PRESS, 0);
            cursorPosCallback(window, 200, 200);
            ImGui::GetIO().WantCaptureMouse = false;
            if (!viewport.getViewMatrix().isApprox(beforeMouse)) throw std::runtime_error("UI mouse capture changed camera");
            for (int degree = 0; degree < 4; ++degree) {
                config.render_mode = static_cast<RenderConfig::RenderMode>(degree); renderScene(true);
                capture(directory / (std::string(selected ? "cuda" : "opengl")+"-sh"+std::to_string(degree)+".ppm"));
            }
            for (float scale : {.5f, 1.5f}) { config.scale_modifier = scale; renderScene(true); }
            config.scale_modifier = 1.f;
            clearColor.head<3>() = Eigen::Vector3f(.1f, .3f, .6f); renderScene(true);
            clearColor.head<3>().setConstant(.2f);
            for (float fov : {35.f, 90.f}) { config.fov = fov; renderScene(true); }
            config.fov = 60.f;
            for (auto size : {Eigen::Vector2i(960,540), Eigen::Vector2i(1280,720)}) {
                glfwSetWindowSize(window, size.x(), size.y()); glfwPollEvents(); updateWindowSize(); renderScene(true);
            }
            viewport.frameBufferSize.setZero(); renderScene(true); updateWindowSize();
            for (float ratio : {.25f, 1.f}) { sampleRatio = ratio; applySampling(); renderScene(true); }
            if (!viewport.getViewMatrix().isApprox(fixedView)) throw std::runtime_error("Camera changed on resample");
            if (glGetError() != GL_NO_ERROR) throw std::runtime_error("OpenGL error in validation");
            validation << (selected ? "CUDA" : "OpenGL") << ": SH0..3, scale 0.5/1.5, background, FoV 35/90, resize 960x540/1280x720, zero framebuffer, resample .25/1, ImGui draw + captured mouse callbacks: PASS\n";
        }
        config.render_mode = RenderConfig::COLOR_SH_3;
        validation << "Shared view matrix unchanged across switch/resample: PASS\n";
        std::cout << "Benchmark and validation saved to " << directory.string() << "\n";
    }
    static void mouseButtonCallback(GLFWwindow* w, int button, int action, int) {
        if (action == GLFW_RELEASE) viewer->dragging = false;
        if (viewer->capturesMouse()) return;
        if ((button == GLFW_MOUSE_BUTTON_LEFT || button == GLFW_MOUSE_BUTTON_RIGHT) && action == GLFW_PRESS) {
            double x, y; glfwGetCursorPos(w, &x, &y); viewer->previousMouse = Eigen::Vector2f(float(x),float(y));
            viewer->viewport.camera.initScreenPos(viewer->previousMouse); viewer->dragging = true;
        }
    }
    static void cursorPosCallback(GLFWwindow* w, double x, double y) {
        if (viewer->capturesMouse()) { viewer->dragging = false; return; }
        if (!viewer->dragging) return;
        Eigen::Vector2f pos{float(x), float(y)};
        if (glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) viewer->viewport.camera.rotate(pos);
        else if (glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) viewer->viewport.camera.translate(pos-viewer->previousMouse);
        viewer->previousMouse = pos;
    }
    static void scrollCallback(GLFWwindow*, double, double y) {
        if (!viewer->capturesMouse()) viewer->viewport.camera.zoom(float(y));
    }
public:
    LiteViewer(std::string title, int width, int height) : title(std::move(title)), viewport(width,height) { viewer = this; }
    ~LiteViewer() { shutdown(); if (viewer == this) viewer = nullptr; }
    void initialize(const GaussianData& data) { fullData = data; }
    int run(const std::string& benchmarkDirectory = "", bool staging = false) {
        forceStaging = staging;
        if (!init()) { std::cerr << "Failed to initialize LiteViz\n"; return 1; }
        if (!benchmarkDirectory.empty()) { benchmark(benchmarkDirectory); return 0; }
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents(); updateWindowSize();
            if (viewport.frameBufferSize.x() == 0 || viewport.frameBufferSize.y() == 0) { glfwWaitEventsTimeout(.05); continue; }
            if (pendingResample) { applySampling(); pendingResample = false; }
            renderScene(); configuration(); glfwSwapBuffers(window);
        }
        return 0;
    }
};
