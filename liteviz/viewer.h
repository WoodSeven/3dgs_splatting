#ifndef __VIEWER_H__
#define __VIEWER_H__

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <filesystem>
#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>
#include <iostream>
#include <chrono>
#include <memory>
#include <liteviz/shader.h>
#include <liteviz/dataloader.h>
#include <liteviz/viewport.h>
#include <liteviz/renderer.h>
#include <algorithm>

class LiteViewer {
private:
    std::string title;
    Viewport viewport;
    static LiteViewer* viewer;
    GLFWwindow* window;
    ImGuiWindowFlags window_flags = 0;
    Eigen::Vector4f clearColor = Eigen::Vector4f(0.20f, 0.20f, 0.20f, 0.00f);
    bool any_window_active = false;

    // 动态采样相关
    GaussianData _fullData;
    std::unique_ptr<Renderer> _renderer;
    std::shared_ptr<Shader> _splatShader;
    float _sampleRatio = 0.1f;
    float _scaleModifier = 1.0f;
    int _renderMode = RenderConfig::COLOR_SH_3;
    bool _shadersInitialized = false;

public:
    LiteViewer(std::string title, int width, int height)
        : title(title), viewport(width, height) {
        viewer = this;
    }

    void initialize(const GaussianData& fullData) {
        _fullData = fullData;
    }

    void ensureShaders() {
        if (_shadersInitialized) return;
        std::string shader_path = std::string(RESOURCE_DIR) + "/liteviz/shaders";
        _splatShader = std::make_shared<Shader>(
            (shader_path + "/draw_splat.vert").c_str(),
            (shader_path + "/draw_splat.frag").c_str(),
            false
            );
        _shadersInitialized = true;
    }

    void applySampling() {
        if (_fullData.size() == 0) return;
        ensureShaders();
        GaussianData sampledData = GaussianData::downsample_random(_fullData, _sampleRatio);
        _renderer = std::make_unique<Renderer>(sampledData, _splatShader.get());
        if (sampledData.xyz.rows() > 0) {
            Eigen::Vector3f center = sampledData.xyz.colwise().mean();
            viewer->viewport.camera.setRotationCenter(center);
        }
        _renderer->config().scale_modifier = _scaleModifier;
        _renderer->config().render_mode = static_cast<RenderConfig::RenderMode>(_renderMode);
        _renderer->config().depth_sort = false;
        _renderer->config().vsync = false;
    }

    bool init() {
        if (!glfwInit()) {
            std::cerr << "Failed to initialize GLFW!" << std::endl;
            return false;
        }
        glfwWindowHint(GLFW_SAMPLES, 8);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_TRANSPARENT_FRAMEBUFFER, GLFW_FALSE);
        glfwWindowHint(GLFW_DEPTH_BITS, 24);
#ifdef __APPLE__
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif
        window = glfwCreateWindow(
            viewer->viewport.windowSize.x(),
            viewer->viewport.windowSize.y(),
            viewer->title.c_str(), NULL, NULL);
        if (window == NULL) {
            std::cerr << "Failed to create GLFW window!" << std::endl;
            glfwTerminate();
            return false;
        }
        glfwMakeContextCurrent(window);
        if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
            std::cerr << "GLAD init failed" << std::endl;
            glfwTerminate();
            return -1;
        }
        glfwSwapInterval(1);
        glfwSetMouseButtonCallback(window, mouseButtonCallback);
        glfwSetCursorPosCallback(window, cursorPosCallback);
        glfwSetScrollCallback(window, scrollCallback);
        glfwSetKeyCallback(window, keyCallback);
        glfwSetDropCallback(window, dropCallback);
        glEnable(GL_LINE_SMOOTH);
        glDepthFunc(GL_LEQUAL);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glBlendEquation(GL_FUNC_ADD);
        glEnable(GL_PROGRAM_POINT_SIZE);

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;
        io.ConfigWindowsMoveFromTitleBarOnly = true;
        ImGui::StyleColorsLight();
        const char* glsl_version = "#version 400";
        ImGui_ImplGlfw_InitForOpenGL(window, true);
        ImGui_ImplOpenGL3_Init(glsl_version);

        // 使用默认字体（英文），不再加载中文字体
        std::string font_path = std::string(RESOURCE_DIR) + "/liteviz/assets/JetBrainsMono-Regular.ttf";
        io.Fonts->AddFontFromFileTTF(font_path.c_str(), 24.0f);

        window_flags |= ImGuiWindowFlags_NoScrollbar;
        window_flags |= ImGuiWindowFlags_NoResize;
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 2.0f);
        ImGuiStyle& style = ImGui::GetStyle();
        style.WindowTitleAlign = ImVec2(0.5f, 0.5f);
        style.WindowPadding = ImVec2(6.0f, 6.0f);
        style.WindowRounding = 6.0f;
        style.WindowBorderSize = 0.0f;

        return true;
    }

    void updateWindowSize() {
        glfwGetWindowSize(viewer->window, &viewer->viewport.windowSize.x(), &viewer->viewport.windowSize.y());
        glfwGetFramebufferSize(viewer->window, &viewer->viewport.frameBufferSize.x(), &viewer->viewport.frameBufferSize.y());
        glViewport(0, 0, viewer->viewport.frameBufferSize.x(), viewer->viewport.frameBufferSize.y());
    }

    static void mouseButtonCallback(GLFWwindow* window, int button, int action, int mods) {
        if (viewer->any_window_active) return;
        if ((button == GLFW_MOUSE_BUTTON_LEFT || button == GLFW_MOUSE_BUTTON_RIGHT) && action == GLFW_PRESS) {
            double xpos, ypos;
            glfwGetCursorPos(window, &xpos, &ypos);
            viewer->viewport.camera.initScreenPos(Eigen::Vector2f(xpos, ypos));
        }
    }

    static void cursorPosCallback(GLFWwindow* window, double x, double y) {
        if (viewer->any_window_active) return;

        static Eigen::Vector2f lastPos;   // 仅用于右键平移的偏移量计算

        if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
            // 左键拖拽：旋转相机（rotate 内部会自行记录上一帧鼠标位置）
            viewer->viewport.camera.rotate(Eigen::Vector2f(x, y));
        }
        else if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) {
            // 右键拖拽：平移相机，根据像素偏移量移动场景
            Eigen::Vector2f currentPos(x, y);
            if (lastPos.norm() > 0) {
                Eigen::Vector2f offset = currentPos - lastPos;   // 像素偏移
                viewer->viewport.camera.translate(offset);
            }
            lastPos = currentPos;
        }
        else {
            // 无按键按下时，重置记录的上一次鼠标位置
            lastPos = Eigen::Vector2f(0, 0);
        }
    }

    static void scrollCallback(GLFWwindow* window, double xoffset, double yoffset) {
        if (viewer->any_window_active) return;
        const float delta = static_cast<float>(yoffset);
        if (std::abs(delta) < 1.0e-2f) return;
        viewer->viewport.camera.zoom(delta);
    }

    static void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {}
    static void dropCallback(GLFWwindow* window, int count, const char** paths) {
        if (viewer->any_window_active) return;
        if (count > 0) {
            std::string path(paths[0]);
            if (std::filesystem::exists(path)) {
                std::cout << "File dropped: " << path << std::endl;
            }
            else {
                std::cerr << "File does not exist: " << path << std::endl;
            }
        }
    }

    std::string getTimestamp() {
        auto now = std::chrono::system_clock::now();
        auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch());
        auto sectime = std::chrono::duration_cast<std::chrono::seconds>(now_ms);
        std::time_t timet = sectime.count();
        struct tm curtime;
#ifdef _WIN32
        localtime_s(&curtime, &timet);
#else
        localtime_r(&timet, &curtime);
#endif
        std::stringstream ss;
        ss << std::put_time(&curtime, "%Y-%m-%d-%H-%M-%S");
        return ss.str();
    }

    void configuration(RenderConfig& config) {
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        any_window_active = ImGui::IsAnyItemActive();

        ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.5f, 0.5f, 0.5f, 0.8f));
        ImGui::Begin("Configuration", nullptr, window_flags);
        ImGui::SetWindowSize(ImVec2(800, 0));   // 窗口加宽至450

        static const char* mode_items[] = {
            "COLOR(SH-0)", "COLOR(SH-1)", "COLOR(SH-2)", "COLOR(SH-3)",
            "DEPTH", "GAUSS BALL", "SURFEL"
        };
        static int current_item = config.render_mode;
        ImGui::SetNextItemWidth(-1);
        if (ImGui::Combo("Render Mode", &current_item, mode_items, 7)) {
            config.render_mode = static_cast<RenderConfig::RenderMode>(current_item);
            _renderMode = current_item;
        }

        ImGui::SetNextItemWidth(190);
        ImGui::SliderFloat("Scale", &config.scale_modifier, 0.01f, 3.0f, "Scale=%.2f");
        ImGui::SameLine();
        if (ImGui::Button("Reset##scale", ImVec2(85.0f, 0.0f))) {
            config.scale_modifier = 1.0f;
        }
        _scaleModifier = config.scale_modifier;

        ImGui::SetNextItemWidth(190);
        ImGui::SliderFloat("FoV", &config.fov, 10.0f, 120.0f, "FoV=%.1f");
        ImGui::SameLine();
        if (ImGui::Button("Reset##fov", ImVec2(85.0f, 0.0f))) {
            config.fov = 60.0f;
        }

        ImGui::Checkbox("Vertical Synch.", &config.vsync);
        ImGui::Checkbox("Depth Sort", &config.depth_sort);
        ImGui::SameLine();
        if (ImGui::Button("Sort Once")) {
            if (_renderer) {
                _renderer->sortOnce(viewport);
            }
        }

        ImGui::Separator();
        ImGui::Text("Frustum Culling");
        if (ImGui::Button("Cull Once")) {
            std::cout << "Cull Once button pressed" << std::endl;
            if (_renderer) {
                std::cout << "_renderer is valid, calling cullOnce" << std::endl;
                _renderer->cullOnce(viewport);
            }
            else {
                std::cout << "_renderer is null!" << std::endl;
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset Culling")) {
            if (_renderer) {
                _renderer->resetCulling();
            }
        }

        ImGui::Separator();
        ImGui::Text("Point Cloud Sampling");
        ImGui::SliderFloat("Sampling Ratio", &_sampleRatio, 0.01f, 1.0f, "%.2f");
        ImGui::SameLine();
        if (ImGui::Button("Resample")) {
            applySampling();
        }

        ImGui::Separator();
        ImGui::Text("Primitive Count: %zu", config.num_primitives);
        ImGui::Text("FPS: %.1f", ImGui::GetIO().Framerate);

        ImGui::End();
        ImGui::PopStyleColor();

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapInterval(config.vsync ? 1 : 0);
        viewer->viewport.setFoV(config.fov);
    }

    void run() {
        if (!init()) {
            std::cerr << "Failed to init LiteViz" << std::endl;
            return;
        }
        applySampling();

        while (!glfwWindowShouldClose(window)) {
            glClearBufferfv(GL_COLOR, 0, clearColor.data());
            updateWindowSize();
            if (_renderer) {
                _renderer->render(viewport);
                configuration(_renderer->config());
            }
            glfwSwapBuffers(window);
            glfwPollEvents();
        }
    }
};

LiteViewer* LiteViewer::viewer = nullptr;

#endif // __VIEWER_H__