#pragma once
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>
#include <liteviz/renderer.h>
#include <liteviz/resources.h>
#include <liteviz/bounds_renderer.h>
#include <liteviz/scenes.h>
#include <liteviz/file_dialog.h>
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
    std::unique_ptr<BoundsRenderer> boundsRenderer;
    SceneFilterStats sceneStats;
    SceneFilterConfig sceneFilter,defaultFilter;
    ViewerOptions launch;
    bool benchmarkRunning=false,verificationUI=false;
#ifdef LITEVIZ_HAS_CUDA
    std::unique_ptr<CudaRenderer> cudaRenderer;
#endif
    int backend = 0;
    float sampleRatio = .1f, renderMs = 0, gpuMs = 0;
    GLuint timeQuery = 0;
    bool queryPending = false;
    std::string backendError;
    std::vector<SceneEntry> scenes;
    int activeSceneIndex=0,pendingSceneIndex=-1;
    std::vector<std::string> pendingScenePaths;
    bool pendingOpenDialog=false,keepCameraOnSwitch=false,autoFrameOnStart=false;
    std::string sceneError;
    double sceneLoadMs=0;

    void requestSceneSwitch(int index) { if(index>=0 && index<static_cast<int>(scenes.size()))pendingSceneIndex=index; }
    void requestSceneStep(int direction) {
        if(scenes.size()>1)requestSceneSwitch((activeSceneIndex+direction+static_cast<int>(scenes.size()))%static_cast<int>(scenes.size()));
    }
    void frameScene(const ViewerOptions& o) {
        viewport.camera.setRotationCenter(o.cameraSet?o.cameraTarget:sceneStats.sceneMedian);
        viewport.camera.setDistance(o.cameraSet?o.cameraDistance:std::max(.5f,sceneStats.sceneR95*2.5f));
        viewport.camera.setYawPitch(o.cameraSet?o.cameraYaw:45.f,o.cameraSet?o.cameraPitch:20.f);
    }
    void updateSceneTitle() {
        const std::string text=title+(scenes.empty()?"":" - "+scenes[activeSceneIndex].name);
        glfwSetWindowTitle(window,text.c_str());
    }
    bool performSceneLoad(int index) {
        const auto entry=scenes.at(index);GaussianData nextData;SceneFilterStats nextStats;
        const auto start=Clock::now();
        try {
            nextData=GaussianData::load_ply(entry.path.u8string().c_str(),3);
            nextStats=SceneFilterStats::from(nextData);
        } catch(const std::exception& e) {
            sceneError=e.what();std::cerr<<"Scene load failed (current scene retained): "<<sceneError<<'\n';return false;
        }
        const double loaded=milliseconds(start,Clock::now());
        // CPU parsing/statistics succeeded. No second scene is uploaded until BOTH old backends are gone.
        glFinish();
        const GLuint oldSplat=renderer?renderer->splatBuffer():0;
#ifdef LITEVIZ_HAS_CUDA
        cudaRenderer.reset();
#endif
        renderer.reset();glFinish();queryPending=false;
        if(oldSplat && glIsBuffer(oldSplat))throw std::runtime_error("Old scene SSBO survived release");
        std::cout<<"SCENE GPU released before upload: "<<entry.name<<'\n';
        fullData=std::move(nextData);sampledData=GaussianData{};
        sceneStats=nextStats;defaultFilter=sceneStats.defaults();sceneFilter=sceneFilterOptions(defaultFilter,entry.options);
        if(entry.options.sampleSet)sampleRatio=entry.options.sampleRatio;
        cameraInitialized=true;dragging=false;pendingResample=false;
        if(!keepCameraOnSwitch)frameScene(entry.options);
        applySampling();activeSceneIndex=index;sceneLoadMs=loaded;sceneError.clear();updateSceneTitle();
        std::cout<<"SCENE active: "<<entry.name<<" points="<<fullData.size()<<" sh_dim="<<fullData.sh_dim()<<" CPU_ms="<<sceneLoadMs<<'\n';
        return true;
    }
    void processSceneRequests() {
        if(pendingOpenDialog) {
            pendingOpenDialog=false;
#ifdef _WIN32
            auto result=openPlyFileDialog(GetActiveWindow());
            if(!result.path.empty())pendingScenePaths.push_back(result.path.u8string());
            else if(result.error)sceneError="Open PLY dialog failed: "+std::to_string(result.error);
#else
            sceneError="Native file picker is available on Windows; use drag/drop or CLI.";
#endif
        }
        if(!pendingScenePaths.empty()) {
            auto paths=std::move(pendingScenePaths);pendingScenePaths.clear();int first=-1;
            for(const auto& text:paths)try {
                auto path=std::filesystem::u8path(text);
                if(!isPlyPath(path)){sceneError="Only .ply files can be opened: "+path.filename().u8string();continue;}
                int found=-1;
                for(size_t i=0;i<scenes.size();++i)if(scenes[i].adHoc && sameScenePath(path,scenes[i].path)){found=static_cast<int>(i);break;}
                if(found<0){SceneEntry e;e.path=path;e.name=path.filename().u8string();e.adHoc=true;found=static_cast<int>(scenes.size());scenes.push_back(e);}
                if(first<0)first=found;
            }catch(const std::exception& e){sceneError=e.what();}
            if(first>=0)requestSceneSwitch(first);
        }
        if(pendingSceneIndex>=0){int index=pendingSceneIndex;pendingSceneIndex=-1;performSceneLoad(index);}
    }
    int sceneDegree() const {int d=0;for(int i=1;i<=3;++i)if(fullData.sh_dim()>=3*(i+1)*(i+1))d=i;return d;}
    void verifySwitching(const std::filesystem::path& directory);

    static double milliseconds(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b-a).count();
    }
    bool capturesMouse() const { return imguiReady && ImGui::GetIO().WantCaptureMouse; }
    void applyFilter() {
        if(renderer)config.num_primitives=renderer->setFilter(sceneFilter);
    }
    size_t keptCount() const { return backend==0?renderer->visibleCount():renderer->filterKeptCount(); }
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
        applyFilter();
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
        glfwSetDropCallback(window,dropCallback);
        glfwSetKeyCallback(window,keyCallback);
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
        glGenQueries(1, &timeQuery); updateWindowSize(); applySampling();
        if(launch.cameraSet) {
            viewport.camera.setRotationCenter(launch.cameraTarget);
            viewport.camera.setDistance(launch.cameraDistance);
            viewport.camera.setYawPitch(launch.cameraYaw,launch.cameraPitch);
        }
        else if(autoFrameOnStart)frameScene(launch);
        updateSceneTitle();
        return true;
    }
    void shutdown() {
        if (window) glfwMakeContextCurrent(window);
        boundsRenderer.reset();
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
            frame.filter=sceneFilter.cuda();
            frame.width = viewport.frameBufferSize.x(); frame.height = viewport.frameBufferSize.y();
            frame.degree = std::min<int>(sceneDegree(), config.render_mode); frame.scale = config.scale_modifier;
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
        if(sceneFilter.cropEnabled && sceneFilter.showBounds && (!benchmarkRunning || launch.benchmarkBounds)) {
            if(!boundsRenderer)boundsRenderer=std::make_unique<BoundsRenderer>(Resources::locate("liteviz/shaders"));
            boundsRenderer->draw(viewport,sceneFilter);
        }
    }
    void configuration() {
        ImGui_ImplOpenGL3_NewFrame(); ImGui_ImplGlfw_NewFrame(); ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10,10),ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(380, 0));
        ImGui::SetNextWindowSizeConstraints(ImVec2(380,0),ImVec2(380,std::max(200,viewport.windowSize.y()-20)));
        ImGui::Begin("Configuration", nullptr, ImGuiWindowFlags_NoResize | ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::TextUnformatted("Scene");
        if(!scenes.empty()) {
            ImGui::SetNextItemWidth(-1);
            if(ImGui::BeginCombo("##Scene",scenes[activeSceneIndex].name.c_str())) {
                for(size_t i=0;i<scenes.size();++i) {
                    ImGui::PushID(static_cast<int>(i));
                    if(ImGui::Selectable(scenes[i].name.c_str(),activeSceneIndex==static_cast<int>(i)))requestSceneSwitch(static_cast<int>(i));
                    ImGui::PopID();
                }
                ImGui::EndCombo();
            }
        }
        ImGui::BeginDisabled(scenes.size()<=1);
        if(ImGui::Button("< Prev"))requestSceneStep(-1);
        ImGui::SameLine();if(ImGui::Button("Next >"))requestSceneStep(1);
        ImGui::EndDisabled();
        ImGui::SameLine();if(ImGui::Button("Open PLY..."))pendingOpenDialog=true;
        ImGui::Checkbox("Keep Camera on Switch",&keepCameraOnSwitch);
        if(!scenes.empty())ImGui::TextWrapped("%s (%zu pts, loaded in %.1f ms)",scenes[activeSceneIndex].path.filename().u8string().c_str(),fullData.size(),sceneLoadMs);
        ImGui::TextDisabled("Tip: Drop .ply or press [ / ]");
        if(!sceneError.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text,ImVec4(1.f,.55f,.3f,1.f));ImGui::TextWrapped("%s",sceneError.c_str());ImGui::PopStyleColor();
        }
        ImGui::Separator();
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
        if(mode<=3 && mode>sceneDegree())ImGui::TextDisabled("Scene SH-%d: color capped to available bands",sceneDegree());
        ImGui::SliderFloat("Scale", &config.scale_modifier, .01f, 3.f);
        ImGui::SliderFloat("FoV", &config.fov, 10.f, 120.f);
        if (ImGui::Button("Reset Scale / FoV")) { config.scale_modifier = 1.f; config.fov = 60.f; }
        ImGui::ColorEdit3("Background", clearColor.data());
        if (ImGui::Checkbox("VSync", &config.vsync)) glfwSwapInterval(config.vsync ? 1 : 0);
        if (backend == 0) {
            ImGui::Checkbox("Depth Sort", &config.depth_sort);
            ImGui::SameLine(); if (ImGui::Button("Sort Once")) renderer->sortOnce(viewport);
            if (ImGui::Button("Cull Once")) { renderer->cullOnce(viewport); config.num_primitives = renderer->config().num_primitives; }
            ImGui::SameLine(); if (ImGui::Button("Reset Culling")) { renderer->resetCulling(); config.num_primitives = renderer->visibleCount(); }
        } else ImGui::TextDisabled("CUDA sorts / culls on GPU every frame");
        ImGui::SetNextItemWidth(190);
        ImGui::SliderFloat("Sampling Ratio", &sampleRatio, .01f, 1.f, "%.2f");
        if (ImGui::Button("Resample")) pendingResample = true;
        ImGui::Text("Visible Primitives: %zu / %zu",keptCount(),sampledData.size());
        if(verificationUI)ImGui::SetNextItemOpen(true,ImGuiCond_Always);
        if(ImGui::CollapsingHeader("Spatial Crop & Floater Filter",sceneFilter.anyActive()?ImGuiTreeNodeFlags_DefaultOpen:0)) {
            ImGui::PushItemWidth(190);
            bool changed=ImGui::Checkbox("Enable 3D Crop",&sceneFilter.cropEnabled);
            int shape=static_cast<int>(sceneFilter.cropShape);
            if(ImGui::Combo("Crop Shape",&shape,"Sphere\0Box (AABB)\0")){sceneFilter.cropShape=static_cast<CropShape>(shape);changed=true;}
            ImGui::TextUnformatted("Crop Center (X / Y / Z)");
            ImGui::SetNextItemWidth(-1);
            changed|=ImGui::DragFloat3("##Crop Center",sceneFilter.cropCenter.data(),std::max(1e-4f,sceneStats.sceneR95*.001f),0,0,"%.4f");
            if(ImGui::Button("Use Camera Target")){sceneFilter.cropCenter=viewport.camera.getCenter();changed=true;}
            ImGui::SameLine();if(ImGui::Button("Focus Camera"))viewport.camera.setRotationCenter(sceneFilter.cropCenter);
            float minimum=.02f*sceneStats.sceneR95,maximum=std::max(.1f,1.5f*sceneStats.sceneR95);
            if(sceneFilter.cropShape==CropShape::Sphere)changed|=ImGui::SliderFloat("Crop Radius",&sceneFilter.cropRadius,minimum,maximum,"%.4f");
            else {
                changed|=ImGui::SliderFloat("Half Extent X",&sceneFilter.cropHalfExtents.x(),minimum,maximum,"%.4f");
                changed|=ImGui::SliderFloat("Half Extent Y",&sceneFilter.cropHalfExtents.y(),minimum,maximum,"%.4f");
                changed|=ImGui::SliderFloat("Half Extent Z",&sceneFilter.cropHalfExtents.z(),minimum,maximum,"%.4f");
            }
            ImGui::Checkbox("Show Crop Wireframe",&sceneFilter.showBounds);
            ImGui::Separator();ImGui::TextUnformatted("Floater Filter");
            changed|=ImGui::Checkbox("Max Splat Scale",&sceneFilter.scaleFilterEnabled);
            changed|=ImGui::SliderFloat("Max Scale",&sceneFilter.maxSplatScale,.001f,std::max(sceneStats.sceneMaxScale99*2.f,.5f),"%.5f",ImGuiSliderFlags_Logarithmic);
            changed|=ImGui::Checkbox("Min Opacity",&sceneFilter.opacityFilterEnabled);
            changed|=ImGui::SliderFloat("Opacity Threshold",&sceneFilter.minOpacity,0.f,.95f,"%.3f");
            if(ImGui::Button("Reset Filter")){sceneFilter=defaultFilter;changed=true;}
            if(changed)applyFilter();
            ImGui::PopItemWidth();
        }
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
    void validateFilters(const std::filesystem::path& directory,std::ostream& validation) {
        const auto saved=sceneFilter;const auto fixed=viewport.getViewMatrix();
        const bool savedBounds=launch.benchmarkBounds;
        verificationUI=true;
        std::vector<std::pair<std::string,SceneFilterConfig>> cases;
        auto base=saved;
        if(!base.cropEnabled)base=defaultFilter;
        auto f=base;f.cropEnabled=true;f.cropShape=CropShape::Sphere;
        if(base.cropShape==CropShape::Box)f.cropRadius=base.cropHalfExtents.norm();
        f.scaleFilterEnabled=f.opacityFilterEnabled=false;cases.push_back({"sphere",f});
        f=base;f.cropEnabled=true;f.cropShape=CropShape::Box;f.scaleFilterEnabled=f.opacityFilterEnabled=false;cases.push_back({"box",f});
        f=base;f.cropEnabled=false;f.scaleFilterEnabled=true;f.opacityFilterEnabled=false;cases.push_back({"scale",f});
        f=base;f.cropEnabled=false;f.scaleFilterEnabled=false;f.opacityFilterEnabled=true;cases.push_back({"opacity",f});
        f=base;f.cropEnabled=f.scaleFilterEnabled=f.opacityFilterEnabled=true;cases.push_back({"combined",f});
        f=base;f.cropEnabled=true;f.cropShape=CropShape::Sphere;f.cropCenter.array()+=sceneStats.sceneR95*10000.f;
        f.cropRadius=.001f;f.showBounds=false;cases.push_back({"empty",f});
        std::ofstream counts(directory/"filter_cases.csv");counts<<"case,kept,sampled\n";
        GLuint immutable=renderer->splatBuffer();
        launch.benchmarkBounds=false;
        for(const auto& item:cases) {
            sceneFilter=item.second;applyFilter();size_t expected=0;
            for(int i=0;i<sampledData.xyz.rows();++i)
                if(passesFilter(sceneFilter,sampledData.xyz.row(i).transpose(),sampledData.scale.row(i).transpose(),sampledData.opacity(i)))++expected;
            if(expected!=renderer->filterKeptCount())throw std::runtime_error("CPU filter count mismatch");
            for(int i:renderer->activeIndices())if(!passesFilter(sceneFilter,sampledData.xyz.row(i).transpose(),sampledData.scale.row(i).transpose(),sampledData.opacity(i)))
                throw std::runtime_error("Filtered index leaked");
            counts<<item.first<<','<<expected<<','<<sampledData.size()<<'\n';
            for(int selected=0;selected<2;++selected) {
#ifndef LITEVIZ_HAS_CUDA
                if(selected==1)break;
#endif
                switchBackend(selected);renderScene(true);
                auto pixels=capture(directory/(item.first+(selected?"-cuda.ppm":"-opengl.ppm")));
                if(item.first=="empty")for(size_t i=0;i<pixels.size();++i)
                    if(pixels[i]!=static_cast<unsigned char>(clearColor[i%3]*255.f+.5f))throw std::runtime_error("Empty filter did not render background");
                if(renderer->splatBuffer()!=immutable)throw std::runtime_error("Filter reallocated splat SSBO");
                if(!viewport.getViewMatrix().isApprox(fixed))throw std::runtime_error("Filter changed camera");
                if(glGetError()!=GL_NO_ERROR)throw std::runtime_error("GL error in filter cases");
            }
            renderer->cullOnce(viewport);
            if(renderer->visibleCount()>expected)throw std::runtime_error("Frustum/filter intersection mismatch");
            auto changed=sceneFilter;changed.minOpacity=.95f;changed.opacityFilterEnabled=true;renderer->setFilter(changed);
            renderer->resetCulling();renderer->setFilter(sceneFilter);
            if(renderer->visibleCount()!=expected)throw std::runtime_error("Reset culling lost filter");
            validation<<item.first<<": predicate/count, both render paths, cull/filter/reset, immutable SSBO: PASS\n";
        }
        sceneFilter=defaultFilter;applyFilter();
        if(sceneFilter.anyActive() || renderer->visibleCount()!=sampledData.size())throw std::runtime_error("Reset Filter did not restore all points");
        for(int selected=0;selected<2;++selected) {
#ifndef LITEVIZ_HAS_CUDA
            if(selected==1)break;
#endif
            switchBackend(selected);renderScene(true);capture(directory/(selected?"reset-cuda.ppm":"reset-opengl.ppm"));
        }
        validation<<"Reset Filter restores defaults, all points, original raw CUDA path: PASS\n";
        // Exercise real production UI/render paths with changing filter state each frame.
        std::ofstream interaction(directory/"filter_interaction.csv");
        interaction<<"backend,frames,mean_ms,p95_ms,fps\n";
        for(int selected=0;selected<2;++selected) {
#ifndef LITEVIZ_HAS_CUDA
            if(selected==1)break;
#endif
            switchBackend(selected);std::vector<double> times;
            launch.benchmarkBounds=true;
            sceneFilter=cases[4].second;sceneFilter.showBounds=true;applyFilter();renderScene(true);
            for(int i=0;i<180;++i) {
                auto begin=Clock::now();float wave=.9f+.1f*std::sin(i*.1f);
                sceneFilter=cases[4].second;
                sceneFilter.showBounds=true;
                sceneFilter.cropRadius*=wave;sceneFilter.cropHalfExtents*=wave;
                sceneFilter.maxSplatScale*=wave;sceneFilter.minOpacity=std::min(.95f,sceneFilter.minOpacity+.02f*std::sin(i*.2f));
                applyFilter();renderScene(true);configuration();glFinish();glfwSwapBuffers(window);glfwPollEvents();
                times.push_back(milliseconds(begin,Clock::now()));
            }
            double total=0;for(double t:times)total+=t;std::sort(times.begin(),times.end());
            interaction<<(selected?"CUDA":"OpenGL")<<','<<times.size()<<','<<total/times.size()<<','<<times[times.size()*95/100]<<','<<times.size()*1000/total<<'\n';
            for(CropShape shape:{CropShape::Sphere,CropShape::Box}) {
                sceneFilter=cases[4].second;sceneFilter.cropShape=shape;sceneFilter.showBounds=true;applyFilter();
                launch.benchmarkBounds=false;renderScene(true);auto clean=capture(directory/"overlay-clean-before.ppm");
                launch.benchmarkBounds=true;renderScene(true);configuration();glFinish();
                capture(directory/(std::string(selected?"cuda":"opengl")+(shape==CropShape::Sphere?"-sphere-bounds-ui.ppm":"-box-bounds-ui.ppm")));
                launch.benchmarkBounds=false;renderScene(true);auto restored=capture(directory/"overlay-clean-after.ppm");
                if(clean!=restored)throw std::runtime_error("Bounds overlay leaked GL state");
            }
            if(!viewport.getViewMatrix().isApprox(fixed))throw std::runtime_error("UI filter sweep moved camera");
            if(glGetError()!=GL_NO_ERROR)throw std::runtime_error("GL error in filter interaction");
        }
        verificationUI=false;sceneFilter=saved;applyFilter();launch.benchmarkBounds=savedBounds;
        validation<<"Live filter sweeps + sphere/box wireframe UI, overlay GL state restoration, shared camera: PASS\n";
    }
    void benchmark(const std::filesystem::path& directory) {
        benchmarkRunning=true;
        std::filesystem::create_directories(directory);
        sampleRatio = launch.sampleSet?launch.sampleRatio:1.f; config.depth_sort = true; config.vsync = false; glfwSwapInterval(0); applySampling();
        // Fit the small test scene once, then freeze this pose for both backends.
        std::vector<float> distances; distances.reserve(fullData.size());
        Eigen::Vector3f center = viewport.camera.getCenter();
        for (int i = 0; i < fullData.xyz.rows(); ++i) distances.push_back((fullData.xyz.row(i).transpose()-center).norm());
        auto quantile = distances.begin() + distances.size()*95/100;
        std::nth_element(distances.begin(), quantile, distances.end());
        if(!launch.cameraSet)viewport.camera.setDistance(std::max(.5f, *quantile*2.5f));
        auto fixedView = viewport.getViewMatrix();
        std::ofstream cameraFile(directory / "camera.txt");
        cameraFile << "view (row print, column-major in memory):\n" << fixedView << "\nposition: " << viewport.camera.getPosition().transpose() << "\n";
        std::ofstream csv(directory / "benchmark.csv");
        csv << "backend,width,height,points,ratio,sh,scale,fov,frames,fps,frame_ms,render_wall_ms,gpu_ms,presentation,visible\n";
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
                << ',' << sampledData.size() << ',' << sampleRatio << ",3,1,60," << frames << ',' << frames*1000/framesMs << ',' << framesMs/frames
                << ',' << walls/frames << ',' << gpu/frames << ',' << presentation << ',' << keptCount() << '\n';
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
        const auto filterBeforeValidation=sceneFilter;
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
            if(sceneFilter!=filterBeforeValidation)throw std::runtime_error("Filter settings changed on resample");
            if (!viewport.getViewMatrix().isApprox(fixedView)) throw std::runtime_error("Camera changed on resample");
            if (glGetError() != GL_NO_ERROR) throw std::runtime_error("OpenGL error in validation");
            validation << (selected ? "CUDA" : "OpenGL") << ": SH0..3, scale 0.5/1.5, background, FoV 35/90, resize 960x540/1280x720, zero framebuffer, resample .25/1, ImGui draw + captured mouse callbacks: PASS\n";
        }
        config.render_mode = RenderConfig::COLOR_SH_3;
        validation << "Shared view matrix unchanged across switch/resample: PASS\n";
        if(launch.verifyFilters)validateFilters(directory,validation);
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
    static void dropCallback(GLFWwindow*,int count,const char** paths) {
        // GLFW provides UTF-8. Copy only; canonicalization and I/O happen between frames.
        for(int i=0;i<count;++i)viewer->pendingScenePaths.emplace_back(paths[i]);
    }
    static void keyCallback(GLFWwindow*,int key,int,int action,int) {
        if(action!=GLFW_PRESS || (viewer->imguiReady && ImGui::GetIO().WantCaptureKeyboard))return;
        if(key==GLFW_KEY_LEFT_BRACKET || key==GLFW_KEY_PAGE_UP)viewer->requestSceneStep(-1);
        else if(key==GLFW_KEY_RIGHT_BRACKET || key==GLFW_KEY_PAGE_DOWN)viewer->requestSceneStep(1);
    }
public:
    LiteViewer(std::string title, int width, int height) : title(std::move(title)), viewport(width,height) { viewer = this; }
    ~LiteViewer() { shutdown(); if (viewer == this) viewer = nullptr; }
    void initialize(const GaussianData& data,const ViewerOptions& options=ViewerOptions{}) {
        fullData=data;launch=options;
        sceneStats=SceneFilterStats::from(fullData);defaultFilter=sceneStats.defaults();sceneFilter=defaultFilter;
        sceneFilter=sceneFilterOptions(defaultFilter,options);
        if(options.sampleSet)sampleRatio=options.sampleRatio;
    }
    void setScenes(const std::vector<SceneEntry>& entries,double loadMs,bool frameOnStart) {
        scenes=entries;activeSceneIndex=0;sceneLoadMs=loadMs;autoFrameOnStart=frameOnStart;
    }
    int run(const std::string& benchmarkDirectory = "", bool staging = false) {
        forceStaging = staging;
        if (!init()) { std::cerr << "Failed to initialize LiteViz\n"; return 1; }
        if (!benchmarkDirectory.empty()) {
            if(launch.verifySwitching)verifySwitching(std::filesystem::u8path(benchmarkDirectory));
            else benchmark(std::filesystem::u8path(benchmarkDirectory));
            return 0;
        }
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents(); updateWindowSize();
            processSceneRequests();
            if (viewport.frameBufferSize.x() == 0 || viewport.frameBufferSize.y() == 0) { glfwWaitEventsTimeout(.05); continue; }
            if (pendingResample) { applySampling(); pendingResample = false; }
            renderScene(); configuration(); glfwSwapBuffers(window);
        }
        return 0;
    }
};

#include <liteviz/scene_validation.h>
