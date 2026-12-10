# LiteViz-GS

基于 C++17、OpenGL 4.3 与可选 CUDA 11.8 的轻量化 **3D Gaussian Splatting (3DGS)** 桌面可视化查看器。
本项目基于开源 [panxkun/liteviz-gs](https://github.com/panxkun/liteviz-gs) 二次开发，完成了 Windows (MSVC + vcpkg) 工程适配，并扩展了坐标系转换、运行时点云随机下采样、轨道相机控制、手动/逐帧深度排序与视锥剔除、双后端空间裁剪和漂浮物滤波等功能。

<div align="center">
<table>
  <tr>
    <td><img src="screenshot/lego-1.png" width="250" alt="lego-1"></td>
    <td><img src="screenshot/lego-2.png" width="250" alt="lego-2"></td>
    <td><img src="screenshot/lego-3.png" width="250" alt="lego-3"></td>
  </tr>
  <tr>
    <td><img src="screenshot/room-1.png" width="250" alt="room-1"></td>
    <td><img src="screenshot/room-2.png" width="250" alt="room-2"></td>
    <td><img src="screenshot/room-3.png" width="250" alt="room-3"></td>
  </tr>
</table>
</div>

---

## 双后端构建与对比

- **OpenGL (Instanced)**：SSBO + 四边形；TBB 从远到近排序；索引变化后每帧至多上传一次。
- **CUDA (Tile-Based)**：官方 2023 前向光栅器；16×16 tile、CUB radix sort、从近到远合成及早停，无 PyTorch。
- ImGui 切换后端保留相机、FoV、Scale、SH 阶数和已应用的采样；CUDA 只提供 SH-0..3，OpenGL 调试模式会明确提示回退为 SH-3。
- CUDA 11.8 / sm_86 用于驱动 522.06；拒绝误选 CUDA 12.x。GLM 优先 vcpkg，否则下载固定 0.9.9.8。

```powershell
cmake --preset vcpkg-local -DLITEVIZ_ENABLE_CUDA=ON
cmake --build --preset vcpkg-local-release

# 独立目录构建纯 OpenGL；覆盖 CUDA 工具集，完全跳过 CUDA 检测和链接
cmake --preset vcpkg-local -B out/opengl-release -T host=x64 -DLITEVIZ_ENABLE_CUDA=OFF
cmake --build out/opengl-release --config Release --target viewer

# 固定相机、全采样、关闭 VSync、开启 GL 深度排序：至少 30 帧/0.5s 预热 + 120 帧/2s 统计
.\build\Release\viewer.exe <scene.ply> --benchmark out/benchmark
# 验证混合显卡的 pinned-host 回退路径
.\build\Release\viewer.exe <scene.ply> --benchmark out/staging --force-staging
```

本机路径仅写入忽略的 `CMakeUserPresets.json`；模板中的 `<PATH_TO_VCPKG>` 和 `<CUDA_11_8_ROOT>` 需替换。`CUDA_PATH` 必须指向 11.8。VS 自定义 CUDA 根目录需要 `extras/visual_studio_integration/MSBuildExtensions`。若仅使用 OpenGL，可移除模板中的 CUDA toolset 和 CUDA cache 项。

构建后 shader/font 复制到可执行文件旁 `liteviz/`；查找顺序为可执行文件目录 → 当前目录 → 编译时资源目录。部署时保留 DLL（含 CUDA 11.8 cudart）及该资源目录。

基准 CSV 同时记录整帧 FPS/毫秒、同步渲染 wall time、GPU 时间与呈现路径。为可比性，每帧用 `glFinish()` 等待完成，整帧包含 swap/poll，不包含 UI；CUDA GPU event 含输入更新、前向、转换和呈现传输，GL query 围住渲染提交（可能包含 CPU 排序造成的 GPU 空闲），不能直接当作纯 kernel 耗时。普通交互 FPS 由 ImGui 统计，wall time 是提交耗时（CUDA 等待事件），不要与同步基准混用。

基准保存无 UI 的 PPM、MAE/PSNR 和功能验收记录；两种光栅算法的截断/早停不同，不承诺逐像素一致。

## 核心特性

- **轻量 OpenGL 4.3 渲染管线**：通过 SSBO（Shader Storage Buffer Object）与实例化四边形绘制（`glDrawArraysInstanced`）执行 EWA 3D→2D 协方差投影与球谐函数（SH 0~3 阶）着色。
- **多种渲染模式**：支持 `COLOR(SH-0)` ~ `COLOR(SH-3)`、`DEPTH`、`GAUSS BALL`（`SURFEL` 目前仅 UI 占位）。
- **运行时随机下采样**：内存中保留完整点云，支持在 ImGui 面板中以 `0.01 ~ 1.00` 比例动态重采样（默认 `0.10`），兼顾大模型流畅预览与细节查看。
- **坐标系自动转换**：加载 PLY 时自动执行 Z-up → Y-up 坐标系及四元数旋转变换（见 `liteviz/dataloader.h` 中的 `CONVERSION_MODE`），并输出 I/O 与解析耗时。
- **轨道相机交互**：支持左键轨道旋转、右键按视角尺度平移、滚轮缩放，初始化自动对准点云质心。
- **深度排序与视锥剔除**：支持逐帧深度排序开关、单次手动排序（`Sort Once`）、单次视锥剔除（`Cull Once`）与重置（`Reset Culling`）；已修复上游版本每帧重建 SSBO 的显存泄漏问题。

---

## 目录结构

```text
liteviz-gs/
├── app/
│   └── main.cpp                 # 程序入口：参数解析（--benchmark/--force-staging）、加载 PLY、启动 LiteViewer
├── liteviz/
│   ├── dataloader.h             # 动态 SH-0..3 PLY、Z-up->Y-up、随机下采样与 TBB 排序
│   ├── viewport.h               # 轨道相机（CameraMotion）、视图/投影矩阵
│   ├── renderer.h               # OpenGL VAO/VBO/SSBO 管理、渲染循环、TBB 排序与视锥剔除
│   ├── scenes.h                 # ViewerOptions、共享校验、UTF-8 歌单与相对路径
│   ├── file_dialog.h            # Win32 Open PLY、UTF-16、NOCHANGEDIR
│   ├── scene_validation.h       # --verify-switching 原生集成验收
│   ├── filter.h                 # 共享 Sphere/AABB/激活尺度/不透明度谓词与场景分位数默认值
│   ├── bounds_renderer.h        # 双后端 GL_LINES 线框与 GL 状态恢复
│   ├── cuda_backend.h           # viewer 与 liteviz_cuda 静态库之间的纯 C++ POD 接口
│   ├── cuda_renderer.{h,cpp}    # 官方 CUDA Tile-based 光栅化器封装、矩阵桥接与 PBO 互操作
│   ├── cuda_interop_kernels.cu  # 平面 [3,H,W] float -> Y 翻转 RGBA8 与有限坐标 masked-means 滤波内核
│   ├── viewer.h                 # GLFW 4.3 窗口、输入回调、Dear ImGui 双后端控制面板与基准 runner
│   ├── shader.h                 # GLSL 编译链接与 Uniform 封装
│   ├── resources.h              # 便携式着色器与字体相对路径解析
│   ├── utils.h                  # Timer 计时工具
│   ├── shaders/
│   │   ├── draw_splat.{vert,frag}  # 3D->2D EWA 协方差投影、SH 着色与高斯片元衰减
│   │   ├── draw_bounds.{vert,frag} # 12 边 Box / 三个大圆 Sphere 的线框着色器
│   │   └── draw_quad.{vert,frag}   # CUDA 渲染输出全屏四边形 Blit 着色器
│   └── assets/
│       └── JetBrainsMono-Regular.ttf
├── third_party/
│   └── diff-gaussian-rasterization/ # 官方前向 CUDA Tile-based 光栅化内核（保留 Inria LICENSE）
├── cmake/                       # CMake 模块与依赖配置（Eigen/GLAD/GLFW/ImGui/tinyply/TBB）
├── docs/
│   ├── ARCHITECTURE.md          # 架构、双后端渲染管线、SSBO 内存布局与坐标系详解
│   ├── KNOWN_ISSUES.md          # 已排查/已修复的代码隐患与后续改进清单
│   ├── CUDA_BACKEND_VALIDATION.md     # CUDA 双后端构建与同视角性能验收报告
│   ├── TRAINING_REPRO_VALIDATION.md   # 官方 3DGS 训练复现、SH 消融与闭环验收报告
│   ├── VIDEO_TO_3DGS_VALIDATION.md   # 自拍视频、SfM/Z-up、训练评测与双后端闭环报告
│   ├── SCENE_SWITCHING_VALIDATION.md # 九场景热切换、动态 SH、回退和显存证据
│   ├── TASK_SCENE_SWITCHING.md   # 动态场景任务书
│   ├── scene_switching_validation/ # 轻量 UI/数值/显存证据
│   ├── CROP_FILTER_VALIDATION.md # 小黄鸡同视角裁剪前后、性能、边界和线框验收
│   ├── TASK_CROP_AND_FILTER.md   # 实时裁剪与漂浮物滤波任务书
│   ├── crop_validation/         # 轻量 PNG/CSV/JSON 验收证据
│   ├── TASK_CUDA_BACKEND.md           # CUDA 双后端工程任务书
│   ├── TASK_TRAINING_REPRO.md         # 官方训练复现工程任务书
│   ├── TASK_VIDEO_TO_3DGS.md          # 自拍视频 COLMAP + 3DGS 重建任务书
│   ├── video_repro/                   # 自拍视频 GT/7k/30k、双后端图与指标 JSON/CSV
│   ├── validation/                    # 双后端对比截图与基准 CSV
│   └── training_repro/                # 官方训练/消融对比图与指标 CSV/JSON
├── screenshot/                  # 效果截图
├── demo_scenes.example.cfg      # 相对占位路径的歌单模板（请复制并填写）
├── CMakeLists.txt               # 主构建脚本（支持 -DLITEVIZ_ENABLE_CUDA=ON/OFF）
├── CMakePresets.json            # 共享构建预设（基于相对路径 + VCPKG_ROOT）
├── CMakeUserPresets.json.example# 本机 vcpkg 与 CUDA 11.8 路径配置模板
├── AGENTS.md                    # AI 编程助手项目规范与上下文指南
└── LICENSE
```

> **本地离线依赖说明**：仓库根目录下若存在 `glad/`、`glfw-src/`、`imgui-src/`、`tinyply/`、`eigen-3.4.0.tar.gz`，离线预设会直接使用这些目录以避免访问 GitHub 超时；这些第三方目录与 `build/`、`CMakeUserPresets.json` 均已被 `.gitignore` 忽略，不提交到 Git。

---

## 构建与运行（Windows）

### 环境要求

- **编译器**：Visual Studio 2019（MSVC，支持 C++17）
- **构建工具**：CMake 3.22+（本机已验证 CMake 3.22.6）
- **外部依赖**：通过 [vcpkg](https://github.com/microsoft/vcpkg) 安装 `tbb`（`vcpkg install tbb:x64-windows`）
- **显卡驱动**：支持 OpenGL 4.3 Core Profile（支持 SSBO `std430`）

### 方式一：使用本机预设（当前开发机直接可用）

若尚未创建本机 `CMakeUserPresets.json`，先从模板复制并填入你的 vcpkg 路径：

```powershell
Copy-Item CMakeUserPresets.json.example CMakeUserPresets.json
# 编辑 CMakeUserPresets.json，将 <PATH_TO_VCPKG> 替换为本机 vcpkg 路径
```

配置与构建：

```powershell
# 配置工程（生成 build/liteviz.sln）
cmake --preset vcpkg-local

# 编译 Debug 或 Release 版本（推荐 Release 以获得更高帧率）
cmake --build --preset vcpkg-local-debug
cmake --build --preset vcpkg-local-release
```

### 方式二：使用环境变量 `VCPKG_ROOT`

设置环境变量 `VCPKG_ROOT` 指向 vcpkg 根目录后，可直接使用共享预设：

```powershell
cmake --preset vcpkg-env
cmake --build --preset vcpkg-env-release
```

### 运行程序

```powershell
# 指定 PLY 文件路径运行
.\build\Release\viewer.exe F:\3DGS\Data\Stitch.ply

# 或使用 Debug 构建
.\build\Debug\viewer.exe F:\3DGS\Data\te.ply

# 不传参数时打印 Usage，不再依赖本机默认数据路径
.\build\Debug\viewer.exe
```

---

## 交互操作说明

### 鼠标控制

| 操作 | 功能 |
| :--- | :--- |
| 左键拖拽 | 绕目标中心轨道旋转（Orbit） |
| 右键拖拽 | 沿相机平面平移（Pan） |
| 滚轮上下滚动 | 调整相机距离（Zoom） |

### ImGui 控制面板

- **Render Mode**：切换 `COLOR(SH-0/1/2/3)`、`DEPTH`、`GAUSS BALL`、`SURFEL`
- **Scale / Reset**：缩放高斯椭球尺寸（`0.01 ~ 3.00`）
- **FoV / Reset**：调整垂直视场角（`10.0° ~ 120.0°`，重置为 `60.0°`）
- **Vertical Synch.**：垂直同步开关
- **Depth Sort / Sort Once**：逐帧深度排序开关 / 单次深度排序
- **Frustum Culling（Cull Once / Reset Culling）**：按当前视角执行一次视锥剔除 / 恢复全量点索引
- **Point Cloud Sampling（Sampling Ratio / Resample）**：调整随机采样比例并重建渲染器缓冲
- **状态统计**：实时显示当前 `Primitive Count`、`FPS`、Render wall / GPU 毫秒

---

## 延伸文档

- [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) — 双后端渲染管线、SSBO 内存协议、坐标系推导与模块说明
- [docs/KNOWN_ISSUES.md](./docs/KNOWN_ISSUES.md) — 已修复与待完善的问题清单
- [docs/CUDA_BACKEND_VALIDATION.md](./docs/CUDA_BACKEND_VALIDATION.md) — CUDA Tile-Based 与 OpenGL 双后端构建及性能验收
- [docs/TRAINING_REPRO_VALIDATION.md](./docs/TRAINING_REPRO_VALIDATION.md) — 官方 3DGS 训练复现、SH 消融与端到端闭环验收
- [docs/TASK_CUDA_BACKEND.md](./docs/TASK_CUDA_BACKEND.md) — CUDA 双后端工程任务书
- [docs/TASK_TRAINING_REPRO.md](./docs/TASK_TRAINING_REPRO.md) — 官方训练复现与消融任务书
- [docs/VIDEO_TO_3DGS_VALIDATION.md](./docs/VIDEO_TO_3DGS_VALIDATION.md) — 自拍视频抽帧、COLMAP/Z-up、训练评测与双后端验收
- [docs/TASK_VIDEO_TO_3DGS.md](./docs/TASK_VIDEO_TO_3DGS.md) — 自拍手机视频 COLMAP + 3DGS 重建任务书
- [AGENTS.md](./AGENTS.md) — AI 协作规范、关键不变量与防踩坑指南

## 致谢与协议

- 上游基础项目：[panxkun/liteviz-gs](https://github.com/panxkun/liteviz-gs)
- 参考实现：[splatview](https://github.com/lukaslaobeyer/splatview)、[GaussianSplattingViewer](https://github.com/limacv/GaussianSplattingViewer)
- 许可证：基础项目见 [LICENSE](./LICENSE)；CUDA 官方代码另受 [Inria LICENSE](./third_party/diff-gaussian-rasterization/LICENSE.md) 约束（非商业研究/评估用途），不是基础项目许可的重新授权。

<!-- video-to-3dgs-validation -->
## 自拍视频课堂 Demo

手机视频 `custom_video`：120 张清晰帧，SfM 105/120（87.50%），训练前 Z-up 刚体对齐，SH-3 30,000 次；正式留出 PSNR 26.1900 dB / SSIM 0.93617 / LPIPS 0.19437。原生 7k/30k 双后端全采样及 UI/回调验收通过。详见 [完整报告与对照图](docs/VIDEO_TO_3DGS_VALIDATION.md)。

```powershell
& F:/3DGS/liteviz-gs/build/Release/viewer.exe F:/3DGS/gaussian-splatting/output/custom_video/point_cloud/iteration_30000/point_cloud.ply
```

视频、COLMAP、训练环境和模型位于本仓库之外；目录分工见 [工作区导航](../README.md)。普通交互默认采样 0.10，可在面板设为 1.00 后 Resample；切换两后端共用相机。帧率、显存和后端 PSNR/MAE 以本次报告中的实测表为准。

整体自动基准会把桌面和背景纳入取景，主体偏小。报告另附完整原始 PLY 的固定主体近景，以及仓库外复用原渲染实现的近景交互验证工具；它与原始 `viewer.exe` 的性能基准分别标注。

<!-- crop-filter-validation -->
## 双后端实时空间裁剪与漂浮物滤波

展开 **Spatial Crop & Floater Filter**，开启 `Enable 3D Crop` 后选 Sphere 或 Box (AABB)。中心使用查看器 Y-up 世界坐标；Sphere 调半径，Box 分别调 Half Extent X/Y/Z（半尺寸）。`Use Camera Target` 把中心移到当前轨道目标，`Focus Camera` 把轨道目标移到裁剪中心。`Show Crop Wireframe` 控制青色线框，默认开启。

`Max Splat Scale` 保留激活尺度 `max(sx,sy,sz) <= 阈值` 的点；`Min Opacity` 保留 sigmoid 激活不透明度 `>= 阈值` 的点。所有开启的条件取交集。默认全部关闭，`Reset Filter` 恢复场景分位数默认值并关闭筛选。面板可滚动，较低位置的尺度/不透明度控件可向下滚动查看。重采样与切换后端保留筛选参数、相机和观察角度，PLY 不变。

`Visible Primitives: kept / sampled` 显示当前采样集合的保留数：OpenGL 含手动 Cull Once 的交集，CUDA 是自动视锥/像素覆盖剔除之前的筛选数量；二者都不是屏幕上实际贡献像素的点数。

| CLI 参数 | 含义 |
| --- | --- |
| `--crop-sphere cx,cy,cz,r` | 启用 Y-up 球形裁剪（半径非负） |
| `--crop-box cx,cy,cz,hx,hy,hz` | 启用 Y-up AABB（非负半尺寸） |
| `--max-scale s` | 启用最大激活尺度阈值，s ≥ 0 |
| `--min-opacity o` | 启用最小激活不透明度，o ∈ [0,1] |
| `--no-bounds` | 隐藏线框，适合纯净演示画面 |
| `--sample-ratio r` | 启动采样比例，r ∈ (0,1]；普通启动默认 0.1，基准默认 1 |
| `--camera tx,ty,tz,distance,yaw,pitch` | 轨道目标、距离与角度（度），固定主体近景 |
| `--benchmark-bounds` | 显式允许基准中出现线框，通常不要用于无叠加像素对比 |
| `--verify-filters` | 配合 `--benchmark` 输出六种筛选/零点、Reset、frustum 和 180 帧原生 UI 验收 |

小黄鸡推荐命令（PowerShell，直接使用正式 Release 程序；左键拖动旋转、右键平移、滚轮缩放，面板可切换 OpenGL / CUDA）：

```powershell
& F:/3DGS/liteviz-gs/build/Release/viewer.exe F:/3DGS/gaussian-splatting/output/custom_video/point_cloud/iteration_30000/point_cloud.ply --sample-ratio 1 --camera "0.3136205739,0.9828469573,-0.6509062612,3.4060295249,-23.0130604844,42.7714652295" --crop-box "-0.1,1.05,-0.1,0.7,1.15,0.7" --max-scale 0.12 --min-opacity 0.08 --no-bounds
```

去掉 `--no-bounds` 可显示线框。`Reset Filter` 恢复背景作同视角前后对比；裁剪以中心为准，会保留部分高斯尾部和底座下方的小片桌面。完整指标与限制见 [CROP_FILTER_VALIDATION.md](docs/CROP_FILTER_VALIDATION.md)，原始复现日志在 `../repro_work/crop_filter/`。

![相同相机：裁剪前后与双后端](docs/crop_validation/before_after.png)

<!-- scene-switching-validation -->
## 运行时场景切换与动态 SH

支持标准未压缩 float32 3DGS PLY 的 SH-0、SH-1、SH-2、SH-3（SH 列数为 3 / 12 / 27 / 48）；文件中的实际阶数自动识别。颜色模式高于可用阶数时按已有阶数显示，并在面板提示；CUDA 固定 16 系数缓冲的缺失带填零。SuperSplat 压缩 PLY 仍会明确报错。

课堂一行启动（不需要位置参数）：

```powershell
& F:/3DGS/liteviz-gs/build/Release/viewer.exe --scenes F:/3DGS/repro_work/demo_scenes.cfg
```

本机歌单包含 Lego 1k → 7k → 30k → SH-0 7k → Chick Raw → Chick Cropped → Bonsai → Stitch → te，均全采样。点击顶端 Scene 下拉框、Prev/Next，或按 `[` / `]`、PageUp/PageDown；ImGui 正在接收键盘输入时快捷键暂停。`Keep Camera on Switch` 默认关闭，开启后完全保留当前轨道相机，优先于目标预设中的 camera，适合训练阶段和裁剪前后比较。

`Open PLY...` 使用 Windows 原生对话框（接受/取消均保持工作目录）；也可把一个或多个 `.ply` / `.PLY` 拖到窗口。多文件拖入会加入全部 PLY 并切换到第一个；同路径的临时场景会复用，预设中的 Raw/Cropped 则保持独立。加载失败显示非致命错误并继续渲染原场景。

多文件 CLI 同样可用：

```powershell
.uild\Releaseiewer.exe <a.ply> <b.ply> <c.ply>
```

复制 [demo_scenes.example.cfg](demo_scenes.example.cfg)，替换 `YOUR_SCENES` 占位路径。UTF-8 cfg 用 `[场景名]` 分节，支持 `#` / `;` 整行注释和 BOM。只有 `path` 必填，路径相对于 cfg 的父目录；其他键为 `sample_ratio`、`camera`、`crop_sphere`、`crop_box`、`max_scale`、`min_opacity`、`no_bounds`，数值与 CLI 使用同一校验器。配置失败报告行号和节名。可组合 cfg 与位置参数，顺序按命令行输入顺序；显式全局 CLI 选项覆盖每个条目的对应字段。

切换按“CPU 完整解析/统计 → 释放旧 CUDA 和 GL → 上传新场景”执行。未指定采样比例的条目沿用当前比例；滤波重新使用新场景默认值再应用该条目选项。相机未保留时优先预设 camera，否则 median/R95 自动取景。后端、VSync、FoV、Scale 和请求的 Render Mode 保留；原单文件基准的取景保持兼容。

追加 `--benchmark <输出目录> --verify-switching` 可跑九场景原生验证；详细指标、纯 GL 检查、显存轮询与截图见 [SCENE_SWITCHING_VALIDATION.md](docs/SCENE_SWITCHING_VALIDATION.md)。
