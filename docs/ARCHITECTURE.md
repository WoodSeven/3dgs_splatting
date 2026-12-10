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

- 长度为当前参与渲染的图元数 `_index.size()`（受下采样、空间裁剪/滤波和手动视锥剔除交集影响）。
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

<!-- crop-filter-validation -->
## 9. 双后端实时空间裁剪与漂浮物滤波

| 模块 | 新职责 |
| --- | --- |
| `liteviz/filter.h` | header-only SceneFilterConfig、精确比较、CPU 适配谓词、全量中位数与分位数统计 |
| `liteviz/cuda_backend.h` | 无 Eigen 的 CudaFilter POD、CudaFrame.filter、CPU/device 同源保留谓词 |
| `liteviz/renderer.h` | 不变 splat SSBO；全量索引、独立 frustum 集合、过滤后的排序/绘制索引 |
| `liteviz/cuda_interop_kernels.cu` | 用有限相机后方位置生成 masked means，不改原始属性 |
| `liteviz/cuda_renderer.cpp` | 延迟复用 filteredMeans、原始/掩码 means 指针选择 |
| `liteviz/bounds_renderer.h`、`shaders/draw_bounds.{vert,frag}` | 延迟创建线框缓冲与 GLSL430 着色器、严格 GL 状态恢复 |
| `liteviz/viewer.h`、`app/main.cpp` | ImGui/CLI 共享状态、统计默认值、固定相机预设和原生筛选验证 |

`SceneFilterConfig` 使用已经 Z-up→Y-up 转换的位置、exp 激活尺度和 sigmoid 不透明度。保留条件是所有已启用条件的交集：Sphere 平方距离 ≤ r²；Box 各轴绝对距离 ≤ halfExtent；max(scale) ≤ maxSplatScale；opacity ≥ minOpacity。CPU/device 共用 POD 谓词；device 用显式舍入乘加保持边界一致，未改上游编译参数。全部开关默认关闭；完整场景计算 per-axis median、距离 R50/R95、max-scale q99 与绝对最大值，重采样不改变默认范围。Reset 恢复 scene defaults。

GL 的 `_fullIndices`、`_frustumIndices`/`_frustumActive`、`_filterConfig` 相互独立，参数变化或 Cull/Reset Culling 时重建交集索引，再由已有 dirty 上传与 TBB 排序渲染。slider 不会重建 splat SSBO；空索引直接跳过上传/绘制。全关闭且状态仍关闭时保留旧初始排序，避免改变原有同深度点的排列。显示线框的变化不需要重新筛点。

CUDA 的原 means[N,3] 永远不写入；第一次实际过滤才分配 N×3 float filteredMeans（250,592 点约 2.87 MiB），沿用 128 MiB 预算余量检查。属性数组是行主序，**相机 4×4 矩阵仍是列主序**。取 `forward=(view[2],view[6],view[10])`，被拒绝点写 `camera−10*forward`；转换到 3DGS 相机后 z≈−10，小于近平面 0.2，官方 preprocess 返回 radii/tiles=0，后续无对应 tile/sort/fragment 工作。通过点逐坐标原样复制。全关闭直接传 raw means，无额外 kernel/分配；已分配缓存可保留到销毁/重采样。上游 rasterizer 无改动，零点仍通过原 forward 输出背景。

线框在核心场景计时结束后、ImGui 前绘制：Box 12 条边，Sphere 三个正交平面各 64 段；GL_LINES、半透明青色、禁用深度测试且不写深度。程序、VAO、blend 开关/因子/方程、depth 开关/write mask、line width 均恢复。构建已有 copy_directory 会部署新增 shader；不裁剪时不创建线框资源。普通 `--benchmark` 不显示线框，只有显式 `--benchmark-bounds` 或滤波验证中的专门 UI 阶段例外。

共享参数在重采样和后端切换时保留，GL 的手动 frustum 不影响 CUDA 自带逐帧 culling。Visible 统计定义见 README。`--camera` 可复现同视角近景；`--verify-filters` 增加六种条件/零点、SSBO 不变、frustum 组合、Reset、180 帧参数变化+线框+ImGui、状态恢复检查，详见 [CROP_FILTER_VALIDATION.md](CROP_FILTER_VALIDATION.md)。

<!-- scene-switching-validation -->
## 10. 动态 SH 与安全热切换

| 模块 | 职责 |
| --- | --- |
| `scenes.h` | SceneEntry/ViewerOptions、CLI/cfg 同源有限数校验、相对 cfg 路径、临时条目去重 |
| `dataloader.h` | 检查 vertex float32 属性、动态 SH-0..3、源 RGB 块跨度、Unicode path stream、异常输入校验 |
| `viewer.h` | pending 请求、帧间提交、Scene 控件/回调、相机与状态策略 |
| `file_dialog.h` | Win32 UTF-16 GetOpenFileNameW、NOCHANGEDIR、可测试标准 hook |
| `scene_validation.h` | 仅 --verify-switching 启用的九场景原生集成检查 |
| `demo_scenes.example.cfg` | 仅相对占位路径的可移植模板；本机配置在仓库外 |

```mermaid
flowchart TD
    A["排队切换请求"] --> B["CPU 解析与统计"]
    B -->|失败| C["显示错误，保留当前画面"]
    B -->|成功| D["释放旧 GPU，再上传新场景"]
```

拖拽、Scene Combo、Prev/Next、键盘和 Open PLY 共同提交 pending 请求；主循环在 ImGui 帧之外处理。Windows 入口 wmain 将参数转成 UTF-8，cfg 使用 u8path，相对路径锚定 cfg 父目录。临时条目 canonical 去重不合并同 PLY 的 Raw/Cropped 预设。

成功解析 `nextData` 和分位数后才 glFinish，并按 CUDA owner → GL owner 的顺序释放，确认旧 splat buffer 已删除后上传；不让两个场景同时驻留 GPU。新场景重新计算默认滤波并应用条目参数，采样比例未指定则继承；后端、VSync、FoV、Scale 和请求的渲染模式保留。Keep Camera ON 完全不修改相机；OFF 优先条目 camera，否则 median/R95 取景。旧单文件启动仍用旧取景，保证既有 Stitch 基准兼容。

SH 识别先数连续 float32 `f_rest_0..K-1`：K<9 为 SH0，9/24/45 对应 SH1/2/3，再限制 max_sh_degree。截取高阶文件时仍按源阶数的 RGB channel block stride 索引，不能按目标阶数挪动通道。SH 列数为 3/12/27/48，GL 每点步长为 11+SH 列数；CUDA 仍上传 N×16×3 并给缺失带填零，按可用 degree 限制颜色模式。compressed/缺失属性、零点、截断或非有限属性在 CPU 阶段失败，不影响旧 GPU。

原生 GetOpenFileNameW 在帧间运行，UTF-16 32768 字符缓冲、FILEMUSTEXIST/PATHMUSTEXIST/NOCHANGEDIR，取消不改场景。CMake 在 WIN32 链接 comdlg32，纯 GL 不引入 CUDA。详见 [SCENE_SWITCHING_VALIDATION.md](SCENE_SWITCHING_VALIDATION.md)。
