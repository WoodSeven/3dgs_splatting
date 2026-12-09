# 系统架构与渲染管线（Architecture）

本文档面向开发者与 AI 助手，系统说明 `liteviz-gs` 的模块职责、数据流、GPU 缓冲内存布局、坐标系约定及构建机制。

---

## 1. 整体数据流

```mermaid
flowchart LR
    PLY[".ply 文件<br/>标准 3DGS 二进制"] --> DL["GaussianData::load_ply()<br/>tinyply 解析 + exp/sigmoid 激活"]
    DL --> CONV["convertToYUp()<br/>Z-up -> Y-up 坐标与四元数变换"]
    CONV --> FULL["LiteViewer::_fullData<br/>全量点云常驻内存"]
    FULL --> DS["downsample_random()<br/>按 _sampleRatio 采样"]
    DS --> REND["Renderer 构造<br/>flat() 扁平化 -> SSBO(0)<br/>排序索引 -> SSBO(1)"]
    REND --> VS["draw_splat.vert<br/>EWA 3D->2D 协方差 + SH 着色"]
    VS --> FS["draw_splat.frag<br/>高斯指数衰减 + Alpha 裁剪"]
    FS --> FB["Framebuffer<br/>Alpha Blending + ImGui 叠加"]
```

---

## 2. 模块与文件职责

项目核心代码位于 `app/` 与 `liteviz/`，当前采用**头文件为主（header-only）**结构，仅 `app/main.cpp` 为单一编译单元。

| 文件 | 核心类型 / 函数 | 职责说明 |
| :--- | :--- | :--- |
| [app/main.cpp](../app/main.cpp) | `main()` | 解析命令行 PLY 路径（缺省回退默认路径），调用 `load_ply()` 加载完整数据并启动 `LiteViewer` |
| [liteviz/dataloader.h](../liteviz/dataloader.h) | `GaussianData`, `sort()` | 解析 3DGS `.ply`（xyz/rot/scale/opacity/SH），执行 Z-up→Y-up 变换、随机下采样、数据扁平化以及基于 TBB 的深度排序 |
| [liteviz/viewport.h](../liteviz/viewport.h) | `Viewport`, `CameraMotion` | 球面轨道相机（`_center`, `_radius`, `_yaw`, `_pitch`），计算视图矩阵、透视投影矩阵、焦距 `focal` 与 `tanxy` |
| [liteviz/renderer.h](../liteviz/renderer.h) | `RenderConfig`, `Renderer` | 维护实例化四边形 VAO/VBO、点云 SSBO（binding 0）和索引 SSBO（binding 1），负责渲染、深度排序与 CPU 视锥剔除 |
| [liteviz/viewer.h](../liteviz/viewer.h) | `LiteViewer` | 管理 GLFW 窗口与 OpenGL 上下文、鼠标/滚轮/拖放回调、着色器初始化、动态重采样以及 Dear ImGui 控制面板 |
| [liteviz/shader.h](../liteviz/shader.h) | `Shader` | 读取、编译、链接 GLSL 着色器，缓存并设置 Uniform / Attribute（注意：找不到 Uniform 会直接 `exit(1)`） |
| [liteviz/utils.h](../liteviz/utils.h) | `Timer` | 基于 `std::chrono::high_resolution_clock` 的简易计时器 |
| [liteviz/shaders/draw_splat.vert](../liteviz/shaders/draw_splat.vert) | GLSL 430 Vertex Shader | 按 `index[gl_InstanceID]` 读取高斯点，计算 3D/2D 协方差与逆二次型 `conic`，展开屏幕空间 3σ 四边形，计算 0~3 阶 SH 颜色或深度 |
| [liteviz/shaders/draw_splat.frag](../liteviz/shaders/draw_splat.frag) | GLSL 430 Fragment Shader | 按 `power = -0.5 * x^T * conic * x` 计算像素不透明度并丢弃无效片元；`render_mod == 5` 时输出高斯球效果 |

---

## 3. 核心契约：GPU SSBO 内存布局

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

## 4. 坐标系与深度排序约定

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

## 5. 渲染模式对照表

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

## 6. 构建系统架构

- **SuperBuild 模块**（`cmake/Modules/SuperBuildDepends.cmake`）：通过 `superbuild_option` / `superbuild_depend` / `superbuild_extern` 组织依赖：
  - **FetchContent 依赖**：`eigen`、`tinyply`、`imgui`、`glfw`、`glad`（本地存在源码目录时由 `CMakePresets.json` 的 `FETCHCONTENT_SOURCE_DIR_*` 直接接管，完全离线构建）。
  - **系统/vcpkg 依赖**：`TBB`（通过 `find_package(TBB REQUIRED)` 从 vcpkg 查找）。
- **编译期资源路径**：`CMakeLists.txt` 注入 `RESOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"`，运行时用于定位 `liteviz/shaders/draw_splat.{vert,frag}` 和 `liteviz/assets/JetBrainsMono-Regular.ttf`。
- **预设分层**：
  - `CMakePresets.json`（纳入 Git）：定义离线相对路径基础预设 `offline-deps` 和依赖环境变量的 `vcpkg-env`。
  - `CMakeUserPresets.json`（本地忽略）：保存本机 `CMAKE_TOOLCHAIN_FILE` 路径（`vcpkg-local`），模板见 `CMakeUserPresets.json.example`。
