# LiteViz-GS

基于 C++17 与 OpenGL 4.3 的轻量化 **3D Gaussian Splatting (3DGS)** 桌面可视化查看器。  
本项目基于开源 [panxkun/liteviz-gs](https://github.com/panxkun/liteviz-gs) 二次开发，完成了 Windows (MSVC + vcpkg) 工程适配，并扩展了坐标系转换、运行时点云随机下采样、轨道相机控制、手动/逐帧深度排序与视锥剔除等功能。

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
│   └── main.cpp                 # 程序入口：参数解析、加载 PLY、启动 LiteViewer
├── liteviz/
│   ├── dataloader.h             # PLY 解析、Z-up->Y-up 转换、随机下采样、TBB 排序函数
│   ├── viewport.h               # 轨道相机（CameraMotion）、视图/投影矩阵
│   ├── renderer.h               # OpenGL VAO/VBO/SSBO 管理、渲染循环、排序与视锥剔除
│   ├── viewer.h                 # GLFW 窗口、输入回调、Dear ImGui 控制面板
│   ├── shader.h                 # GLSL 编译链接与 Uniform 封装
│   ├── utils.h                  # Timer 计时工具
│   ├── shaders/
│   │   ├── draw_splat.vert      # 3D->2D 协方差投影与 SH 着色器
│   │   └── draw_splat.frag      # 高斯衰减与 Alpha 计算片段着色器
│   └── assets/
│       └── JetBrainsMono-Regular.ttf
├── cmake/                       # CMake 模块与依赖配置（Eigen/GLAD/GLFW/ImGui/tinyply/TBB）
├── docs/
│   ├── ARCHITECTURE.md          # 架构、渲染管线、SSBO 内存布局与坐标系详解
│   └── KNOWN_ISSUES.md          # 已排查的代码隐患与后续改进清单
├── screenshot/                  # 效果截图
├── CMakeLists.txt               # 主构建脚本
├── CMakePresets.json            # 共享构建预设（基于相对路径 + VCPKG_ROOT）
├── CMakeUserPresets.json.example# 本机 vcpkg 路径配置模板
├── AGENTS.md                    # AI 编程助手项目规范与上下文指南
└── LICENSE
```

> **本地离线依赖说明**：仓库根目录下若存在 `glad/`、`glfw-src/`、`imgui-src/`、`tinyply/`、`eigen-3.4.0.tar.gz`，离线预设会直接使用这些目录以避免访问 GitHub 超时；这些第三方目录与 `build/`、`CMakeUserPresets.json` 均已被 `.gitignore` 忽略，不提交到 Git。

---

## 构建与运行（Windows）

### 环境要求

- **编译器**：Visual Studio 2019（MSVC，支持 C++17）
- **构建工具**：CMake 3.21+（本机已验证 CMake 3.22.6）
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

# 不传参数时，默认尝试加载 main.cpp 中配置的 F:/3DGS/Data/2026_5_26.ply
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
- **状态统计**：实时显示当前 `Primitive Count` 与 `FPS`

---

## 延伸文档

- [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) — 渲染管线、SSBO 内存协议、坐标系推导与模块说明
- [docs/KNOWN_ISSUES.md](./docs/KNOWN_ISSUES.md) — 已知问题、性能瓶颈与推荐改造顺序
- [AGENTS.md](./AGENTS.md) — AI 协作规范、关键不变量与防踩坑指南

## 致谢与协议

- 上游基础项目：[panxkun/liteviz-gs](https://github.com/panxkun/liteviz-gs)
- 参考实现：[splatview](https://github.com/lukaslaobeyer/splatview)、[GaussianSplattingViewer](https://github.com/limacv/GaussianSplattingViewer)
- 许可证：见 [LICENSE](./LICENSE)
