# 系统架构与渲染管线（Architecture）

本文档面向开发者与 AI 助手，系统说明 `liteviz-gs` 的模块职责、数据流、GPU 缓冲内存布局、坐标系约定及构建机制。

---

## 1. 双后端结构

共享的 `LiteViewer::config`、`Viewport`、`sampledData` 是 A/B 对比的唯一状态。重采样先销毁旧 GPU 数据，保留相机和全部渲染设置；CUDA 延迟创建，首次切换时上传相同采样数据。

| 后端 | 数据与渲染 | 呈现 |
| --- | --- | --- |
| OpenGL | 原 float SSBO 协议不变，TBB 深度排序，dirty 索引单次上传 | 实例化四边形、从远到近 alpha 混合 |
| CUDA | 行主序 means[N,3] / wxyz[N,4] / scales[N,3] / opacity[N] / SH[N,16,3]；缓存 geometry/binning/image 工作区 | 官方 forward → planar RGB → Y 翻转 RGBA8 → 注册 PBO → GL 纹理 → 全屏三角形 |

`cuda_backend.h` 是纯 POD/指针接口，`.cu` 不引入 Eigen/GLFW/ImGui。`cuda_renderer.cpp` 是唯一 CUDA/GL 桥接层，统一管理 RAII 缓冲、事件、纹理/PBO；注册失败或 GL/CUDA 设备不匹配时自动用 pinned-host staging，日志与 UI 显示路径。分辨率为零时跳过；resize 会先注销互操作资源再重新分配。工作区只增容；分配时保留 128 MiB 空闲，失败回退 GL 并提示降低采样。

官方前向源码固定在 `59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d`，保留 LICENSE，移除 backward 声明、包含和实现。CUB 来自 11.8 toolkit；GLM 是固定版本的头文件依赖。

### 相机桥接

世界坐标不变，`F=diag(1,-1,-1,1)`，`Vcuda=F*Vgl`。CUDA 为 X 右/Y 下/Z 前。`Pcuda` 非零项：`P00=1/tanX`、`P11=1/tanY`、`P22=far/(far-near)`、`P23=-far*near/(far-near)`、`P32=1`；传 `Pcuda*Vcuda`。列主序矩阵直接传入，世界相机位置不变。原点从 CUDA 左上转换到 GL 左下只在转换 kernel 翻转一次。

OpenGL focal 已改为 framebuffer 高度，避免 DPI 缩放导致构图不一致；默认 FoV=60°，近平面=0.2，与官方前向的 Z>0.2 裁剪一致。GLSL SH 维度阈值是 RGB 系数数目 12/27/48。

### 生命周期与计时

析构顺序为 CUDA/GL 渲染资源 → shader/query → ImGui → GLFW window → glfwTerminate，均在有效 GL 上下文中执行。`sort()` 与 viewer 静态指针已内联，支持多编译单元。资源运行时优先 exe 旁 `liteviz/`，然后当前目录，最后 RESOURCE_DIR。

`liteviz_cuda` 使用 CUDA/C++17、sm_86、非分离编译，viewer 的 Windows forced include 仅作用于 C++。OFF 跳过全部 CUDA/GLM 检测。CUDA 不可用自动构建 GL；发现 12.x 则报错，避免在 522.06 上生成不能运行的程序。Eigen 只 populate 头文件，不配置其测试工程。

可复现计时/截图入口见 README 的 `--benchmark`。同步基准的 frame time 包含渲染完成与 swap/poll；GPU 计时的范围详见 README，不等同于纯 raster kernel。

## 2. OpenGL 数据流（布局保持不变）

```mermaid
flowchart LR
    PLY[".ply 文件<br/>标准 3DGS 二进制"] --> DL["GaussianData::load_ply()<br/>tinyply 解析 + exp/sigmoid 激活"]
    DL --> CONV["convertToYUp()<br/>Z-up -> Y-up 坐标与四元数变换"]
    CONV --> FULL["LiteViewer::fullData<br/>全量点云常驻内存"]
    FULL --> DS["downsample_random()<br/>按 sampleRatio 采样"]
    DS --> REND["Renderer 构造<br/>flat() 扁平化 -> SSBO(0)<br/>排序索引 -> SSBO(1)"]
    REND --> VS["draw_splat.vert<br/>EWA 3D->2D 协方差 + SH 着色"]
    VS --> FS["draw_splat.frag<br/>高斯指数衰减 + Alpha 裁剪"]
    FS --> FB["Framebuffer<br/>Alpha Blending + ImGui 叠加"]
```

---

## 3. 模块与文件职责

项目核心代码位于 `app/` 与 `liteviz/`，当前采用**头文件为主（header-only）**结构，OpenGL 仍以 `app/main.cpp` 为主编译单元；CUDA 包装器与 `.cu` 属于独立静态库。

| 文件 | 核心类型 / 函数 | 职责说明 |
| :--- | :--- | :--- |
| [app/main.cpp](../app/main.cpp) | `main()` | 解析命令行 PLY 路径（无参数打印 Usage），调用 `load_ply()` 加载完整数据并启动 `LiteViewer` |
| [liteviz/dataloader.h](../liteviz/dataloader.h) | `GaussianData`, `sort()` | 解析 3DGS `.ply`（xyz/rot/scale/opacity/SH），执行 Z-up→Y-up 变换、随机下采样、数据扁平化以及基于 TBB 的深度排序 |
| [liteviz/viewport.h](../liteviz/viewport.h) | `Viewport`, `CameraMotion` | 球面轨道相机（`_center`, `_radius`, `_yaw`, `_pitch`），计算视图矩阵、透视投影矩阵、焦距 `focal` 与 `tanxy` |
| [liteviz/renderer.h](../liteviz/renderer.h) | `RenderConfig`, `Renderer` | 维护实例化四边形 VAO/VBO、点云 SSBO（binding 0）和索引 SSBO（binding 1），负责渲染、深度排序与 CPU 视锥剔除 |
| [liteviz/viewer.h](../liteviz/viewer.h) | `LiteViewer` | 管理 GLFW 窗口与 OpenGL 上下文、鼠标/滚轮回调、着色器初始化、动态重采样以及 Dear ImGui 控制面板 |
| [liteviz/shader.h](../liteviz/shader.h) | `Shader` | 读取、编译、链接 GLSL 着色器，缓存并设置 Uniform / Attribute（注意：找不到 Uniform 会直接 `exit(1)`） |
| [liteviz/utils.h](../liteviz/utils.h) | `Timer` | 基于 `std::chrono::high_resolution_clock` 的简易计时器 |
| [liteviz/shaders/draw_splat.vert](../liteviz/shaders/draw_splat.vert) | GLSL 430 Vertex Shader | 按 `index[gl_InstanceID]` 读取高斯点，计算 3D/2D 协方差与逆二次型 `conic`，展开屏幕空间 3σ 四边形，计算 0~3 阶 SH 颜色或深度 |
| [liteviz/shaders/draw_splat.frag](../liteviz/shaders/draw_splat.frag) | GLSL 430 Fragment Shader | 按 `power = -0.5 * x^T * conic * x` 计算像素不透明度并丢弃无效片元；`render_mod == 5` 时输出高斯球效果 |

---

## 4. 核心契约：GPU SSBO 内存布局

CPU 端 `GaussianData::flat()`（[dataloader.h](../liteviz/dataloader.h#L34-L45)）与 GPU 端 `draw_splat.vert`（[draw_splat.vert](../liteviz/shaders/draw_splat.vert#L20-L33)）通过**严格一致的 float 步长协议**耦合，修改任意一侧必须同步更新另一侧。

### Binding 0: `_splats`（`std430`, `float splat[]`）

每个高斯点占用 `splat_dim = 11 + max_sh_dim` 个 `float`（SH-3 阶时 `max_sh_dim = 48`，总计 `59` 个 `float` = `236 bytes`/点）：

| 偏移常量 | 起始索引 | 长度（float） | 含义与预处理状态 |
| :--- | :---: | :---: | :--- |
| `P_INDEX` | `0` | `3` | 世界坐标 `(x, y, z)`（已转换为 Y-up） |
| `R_INDEX` | `3` | `4` | 单位四元数 `(w, x, y, z)`（已归一化并随坐标系旋转） |
| `S_INDEX` | `7` | `3` | 缩放 `(sx, sy, sz)`（加载时已施加 `exp()`） |
| `O_INDEX` | `10` | `1` | 不透明度 `alpha`（加载时已施加 `sigmoid`） |
| `C_INDEX` | `11` | `max_sh_dim` | 球谐系数：`[f_dc_0..2, f_rest_r/g/b 交错排列]`（SH-3 为 `3 * 16 = 48`） |

### Binding 1: `_index`（`std430`, `int index[]`）

- 长度为当前参与渲染的图元数 `_index.size()`（受下采样和视锥剔除影响）。
- 绘制调用：`glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, 4, _index.size())`。
- 顶点着色器通过 `int splat_idx = index[gl_InstanceID];` 间接寻址 `_splats`，从而在不搬动庞大点云缓冲的前提下实现深度排序与视锥剔除。

---

## 5. 坐标系与深度排序约定

1. **原始 PLY 坐标系 → 渲染坐标系**：
   - `dataloader.h` 默认以 `CONVERSION_MODE == 1` 将输入点云从 Z-up `(X右, Y前, Z上)` 转换为 OpenGL 右手 Y-up `(X右, Y上, Z前)`：
     - 位置变换：$(x', y', z') = (x, z, -y)$
     - 姿态变换：$q' = q_{\text{convert}} \cdot q$，其中 $q_{\text{convert}}$ 为绕 X 轴旋转 $-\pi/2$ 的四元数。
2. **相机视图空间**：
   - `Viewport::CameraMotion::getViewMatrix()` 构造标准 OpenGL LookAt 矩阵，相机朝向为视图空间 `-Z` 方向。
   - 因此相机前方越远的点，$z_{\text{view}}$ 越负（数值越小）。
3. **透明混合与排序顺序**：
   - OpenGL 混合模式为 `glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)`，需要**从远到近（Back-to-Front）**绘制。
   - `sort()` / `sortOnce()` 投影点到 `viewmat.row(2).head<3>()` 并按升序排列（`depths[i] < depths[j]`），正好实现远点在前、近点在后。

---

## 6. 渲染模式对照表

`RenderConfig::RenderMode` 枚举值通过 `uniform int render_mod` 传入着色器：

| 枚举名 | 整数值 | 实际着色器行为 |
| :--- | :---: | :--- |
| `COLOR_SH_0` | `0` | 仅 0 阶直流项 `SH_C0` |
| `COLOR_SH_1` | `1` | 0~1 阶球谐 |
| `COLOR_SH_2` | `2` | 0~2 阶球谐 |
| `COLOR_SH_3` | `3` | 0~3 阶完整球谐（默认） |
| `DEPTH` | `4` | 反深度灰度图 `1 / max(-z_view, 0.05)` |
| `GAUSS_BALL` | `5` | 片段着色器二值化 `alpha > 0.22 ? 1 : 0` 并乘 `exp(power)` |
| `SURFEL` | `6` | **未在着色器中实现**（当前回退为 SH-3 颜色） |

---

## 7. 构建系统架构

- **SuperBuild 模块**（`cmake/Modules/SuperBuildDepends.cmake`）：通过 `superbuild_option` / `superbuild_depend` / `superbuild_extern` 组织依赖：
  - **FetchContent 依赖**：`eigen`、`tinyply`、`imgui`、`glfw`、`glad`（本地存在源码目录时由 `CMakePresets.json` 的 `FETCHCONTENT_SOURCE_DIR_*` 直接接管，完全离线构建）。
  - **系统/vcpkg 依赖**：`TBB`（通过 `find_package(TBB REQUIRED)` 从 vcpkg 查找）。
- **编译期资源路径**：`CMakeLists.txt` 注入 `RESOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"`，运行时用于定位 `liteviz/shaders/draw_splat.{vert,frag}` 和 `liteviz/assets/JetBrainsMono-Regular.ttf`。
- **预设分层**：
  - `CMakePresets.json`（纳入 Git）：定义离线相对路径基础预设 `offline-deps` 和依赖环境变量的 `vcpkg-env`。
  - `CMakeUserPresets.json`（本地忽略）：保存本机 `CMAKE_TOOLCHAIN_FILE` 路径（`vcpkg-local`），模板见 `CMakeUserPresets.json.example`。

<!-- video-to-3dgs-validation -->
## 8. 实拍视频数据进入渲染器的契约

实测闭环见 [VIDEO_TO_3DGS_VALIDATION.md](VIDEO_TO_3DGS_VALIDATION.md)。工作区外部管线依次为：FFmpeg CPU 解码/清晰帧 → COLMAP CPU 单共享相机 SfM → pinhole 去畸变 → 训练前 Z-up SE(3) 对齐 → 官方 CUDA11.8 SH-3 训练 → 原始标准 PLY 直接交给本查看器。

对齐在 `../datasets/custom_video/sparse/0`（相对于仓库根）进行，原模型保留在 `0_raw`。对世界点应用 `X'=A X+b`，世界到相机外参同时改成 `R'=R Aᵀ`、`t'=t−R'b`；intrinsics 不变，scale=1，det(A)=+1。写出并重新读取二进制后重算全部 track 的投影与基线，验证只改变坐标约定。训练学习的是该 Z-up 世界内的 Gaussian/SH 参数。

查看器保持现有 `CONVERSION_MODE=1`，把 Z-up 位置与四元数转成 Y-up，再由共享相机桥接到两种光栅器。现有加载器没有同步旋转 SH 系数，所以几何朝向正确和 GL/CUDA 图像接近不构成与官方训练器严格方向着色等价的证明；详见 KNOWN_ISSUES。报告分别记录官方留出视图 PSNR/SSIM/LPIPS 与原生两后端 PSNR/MAE。

工具、原视频、帧、数据库与模型位于 `F:/3DGS` 对应外部目录；脚本/日志/哈希在 `repro_work/video_to_3dgs/`，只有报告和轻量图表进入 `docs/video_repro/`。本闭环没有修改查看器 SSBO、着色器、CUDA 桥接、相机或源 PLY。
