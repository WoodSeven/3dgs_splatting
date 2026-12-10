# 已知问题与技术债清单（Known Issues & Backlog）

本文档记录在代码梳理中发现的明确隐患、性能瓶颈与待完善点。历史现象保留供对照；下面状态表覆盖历史描述，旧行号仅供参考。

## CUDA 后端改造状态（2026-12-09）

- [x] #1：TBB 排序；dirty 索引在 render 统一上传，关闭排序时不反复上传。
- [x] #2：GLAD 失败返回 false。
- [x] #3：WantCaptureMouse 拦截 orbit/pan/zoom，拖拽离开 UI 不沿用旧位置。
- [x] #4：阈值 12/27/48 与动态 SH-0/1/2/3 float32 PLY 加载已完成；源通道跨度、低阶模式提示和 CUDA 零填充已验证。压缩或缺失基础属性文件明确拒绝。
- [x] #5/#6：FoV=60°，字体 17，面板约 380px 自动高度。
- [x] #9：无参数打印 Usage；shader/font 运行时路径回退并复制资源。
- [x] #12：OpenGL 4.3 Core；资源在上下文销毁前清理。
- [x] #13：inline sort / inline static viewer，CUDA 包装器多编译单元链接。
- [x] #14：移除无效 CMAKE_BUILD_TYPE；使用 Release build preset。
- [x] 附加修复：设置 GL uniform 前绑定 shader；切换后重新绑定 SSBO；重采样不再留下 config 悬空引用或重置相机。
- [ ] #7 SURFEL 仍是 SH-3 占位（UI 已标注）；CUDA 仅 SH-0..3。
- [x] #8：拖拽多 PLY、原生 Open PLY、歌单和多位置参数均经帧间安全热切换；失败保留当前场景。
- [ ] #10 模型旋转 API 仍未接入；演示只用共享轨道相机。
- [ ] #11 非默认转换模式仍未修复；请保持 CONVERSION_MODE=1。

两后端的 3σ quad 与官方 tile 半径/早停会产生轻微像素差异；CUDA 注册失败时有 pinned-host staging，性能应按实际呈现路径汇报。4GB 显存下大场景的 tile 展开仍可能超预算，UI 会显示错误并回退 OpenGL。

---

## P0 / 高优先级（正确性与核心性能）

### 1. 每帧重复上传 SSBO 索引 & 排序退化为单线程
- **位置**：[liteviz/renderer.h](../liteviz/renderer.h#L157-L182)、[liteviz/renderer.h](../liteviz/renderer.h#L104-L105)
- **现象**：
  1. 当勾选 `Depth Sort` 时，`render()` 在 `if (_config.depth_sort)` 内调用了一次 `glBufferSubData`，紧接着在 180 行又无条件调用第二次 `glBufferSubData`；即使关闭 `Depth Sort`，每帧也会把全量索引重新上传到 GPU。
  2. `sortOnce()` 与 `render()` 内使用单线程 `std::sort`，而未复用 `dataloader.h` 中已引入的 `tbb::parallel_sort`。
- **建议修复**：维护 `_indexDirty` 标志，仅在排序或视锥剔除修改 `_index` 后上传一次 `glBufferSubData`；排序统一使用 `tbb::parallel_sort`。

### 2. GLAD 初始化失败返回 `-1` 被隐式转为 `true`
- **位置**：[liteviz/viewer.h](../liteviz/viewer.h#L98-L102)
- **现象**：`bool init()` 在 `!gladLoadGLLoader(...)` 分支中写了 `return -1;`，在 C++ 中非零整型转 `bool` 为 `true`，导致调用方误以为初始化成功并继续调用 OpenGL 函数崩溃。
- **建议修复**：改为 `return false;`。

### 3. ImGui 鼠标输入拦截不完整
- **位置**：[liteviz/viewer.h](../liteviz/viewer.h#L223)
- **现象**：当前用 `any_window_active = ImGui::IsAnyItemActive()` 判断是否屏蔽 3D 相机操作。当鼠标仅悬停在面板空白处滚轮缩放或拖拽窗口标题栏时，`IsAnyItemActive()` 可能为 `false`，导致相机同步移动。
- **建议修复**：改用 `ImGui::GetIO().WantCaptureMouse` 控制鼠标/滚轮回调拦截。

### 4. `max_sh_dim` 维度单位与着色器判断不一致，且不支持非 SH-3 / 压缩 PLY
- **位置**：[liteviz/renderer.h](../liteviz/renderer.h#L37)、[liteviz/shaders/draw_splat.vert](../liteviz/shaders/draw_splat.vert#L172-L190)、[liteviz/dataloader.h](../liteviz/dataloader.h#L134-L140)
- **现象**：
  1. CPU 传入的 `max_sh_dim` 为 `sh.cols()`（等于 `3 * (deg+1)^2`，SH-3 时为 `48`），而顶点着色器判断条件写的是 `max_sh_dim >= 4`、`>= 9`、`>= 16`（按单通道系数个数写的）。对于 SH-3 (`48`) 和 SH-0 (`3`) 碰巧成立，但如果加载 SH-1 (`12`) 会错误进入 SH-2 (`>= 9`) 分支导致越界读取。
  2. `load_ply()` 强制请求 `f_rest_0..44`，加载 SH-0 或 SuperSplat 压缩 PLY 会直接抛出异常。
- **建议修复**：着色器判断改为 `max_sh_dim >= 12 / 27 / 48`（或统一传系数阶数），并在 `load_ply()` 中动态检测 PLY header 存在的 `f_rest_*` 属性数量。

---

## P1 / 中优先级（交互体验与功能完整度）

### 5. 默认 FoV 过小且多处默认值不统一
- **位置**：[liteviz/renderer.h](../liteviz/renderer.h#L24)、[liteviz/viewport.h](../liteviz/viewport.h#L137)、[liteviz/viewer.h](../liteviz/viewer.h#L252)
- **现象**：`RenderConfig::fov = 10.0f`（画面极度放大），`Viewport::fov = 90.0f`，ImGui `Reset` 按钮重置为 `60.0f`。首帧渲染后 `configuration()` 会把视口 FoV 覆盖为 `10.0f`。
- **建议修复**：统一默认 FoV 为 `60.0f`。

### 6. ImGui 控制面板尺寸过大
- **位置**：[liteviz/viewer.h](../liteviz/viewer.h#L129)、[liteviz/viewer.h](../liteviz/viewer.h#L227)
- **现象**：字体设为 `24.0f` 且面板固定宽度 `800`（注释写着 450），在 1280×720 窗口中占据超过一半画面。
- **建议修复**：根据 DPI/窗口尺寸合理调整字号（如 `16.0f ~ 18.0f`）与面板宽度（如 `340 ~ 420`）。

### 7. `SURFEL` 渲染模式尚未在着色器实现
- **位置**：[liteviz/renderer.h](../liteviz/renderer.h#L17)、[liteviz/shaders/draw_splat.frag](../liteviz/shaders/draw_splat.frag#L23-L26)
- **现象**：UI 下拉框提供了 `SURFEL`（`render_mod == 6`），但顶点和片段着色器均未对 `render_mod == 6` 分支处理，实际表现等同于 `COLOR_SH_3`。

### 8. 文件拖放回调未实际加载新模型
- **位置**：[liteviz/viewer.h](../liteviz/viewer.h#L190-L201)
- **现象**：`dropCallback` 仅在控制台打印 `"File dropped: ..."`，未触发重新加载 `.ply` 与重置渲染器。

### 9. `app/main.cpp` 保留本机默认绝对路径
- **位置**：[app/main.cpp](../app/main.cpp#L15)
- **现象**：未传命令行参数时默认加载 `"F:/3DGS/Data/2026_5_26.ply"`，换机后不存在会直接报错退出。
- **建议修复**：无参数时打印清晰 Usage，或回退到相对路径 / `GaussianData::naive_data()` 测试场景。

### 10. 模型旋转功能未完全贯通
- **位置**：[liteviz/renderer.h](../liteviz/renderer.h#L118-L132)、[liteviz/renderer.h](../liteviz/renderer.h#L88-L116)、[liteviz/renderer.h](../liteviz/renderer.h#L197-L236)
- **现象**：`Renderer` 与 `draw_splat.vert` 已预留 `u_model_rot` / `u_center`，但未在 UI 或键盘事件中触发，且 `sortOnce()`、`render()` 排序及 `cullOnce()` 均基于未旋转的原始 `xyz` 计算，若后续启用模型旋转会出现排序/剔除错位。

### 11. `CONVERSION_MODE` 模式 2 与模式 3 的旋转变换不匹配
- **位置**：[liteviz/dataloader.h](../liteviz/dataloader.h#L65-L96)
- **现象**：模式 2 交换了 X/Z，模式 3 取消了 Z 取反（变为镜像反射），但两者对四元数 `rot` 仍沿用了模式 1 的 `AngleAxisf(-π/2, UnitX)`，仅模式 1 在数学上严格自洽。

---

## P2 / 低优先级（工程规范与可维护性）

### 12. OpenGL 上下文版本声明与着色器版本不一致 & 退出清理缺失
- **位置**：[liteviz/viewer.h](../liteviz/viewer.h#L80-L81)、[liteviz/viewer.h](../liteviz/viewer.h#L322)
- **现象**：GLFW 请求 OpenGL `3.3 Core`，但着色器声明 `#version 430 core`（依赖驱动返回兼容高版本上下文，建议改为请求 `4.3 Core`）；主循环结束后未释放 `_renderer`、ImGui 上下文与 `glfwTerminate()`。

### 13. 头文件定义非内联全局符号（多翻译单元 ODR 风险）
- **位置**：[liteviz/viewer.h](../liteviz/viewer.h#L325)（`LiteViewer* LiteViewer::viewer = nullptr;`）、[liteviz/dataloader.h](../liteviz/dataloader.h#L262)（非 `inline` 的自由函数 `sort(...)`）
- **现象**：目前全项目只有 `app/main.cpp` 一个 `.cpp`，可以正常链接；一旦拆分为多个 `.cpp` 引入这些头文件会报重复定义链接错误。
- **建议修复**：改为 C++17 `inline static LiteViewer* viewer = nullptr;` 与 `inline std::vector<int> sort(...)`，或拆分为 `.h` + `.cpp`。

### 14. `CMakeLists.txt` 中 `CMAKE_BUILD_TYPE` 对 Visual Studio 无效
- **位置**：[CMakeLists.txt](../CMakeLists.txt#L2)
- **现象**：Visual Studio 是多配置生成器，构建类型由 `--config Debug/Release`（或 Build Preset）决定，而不是 `CMAKE_BUILD_TYPE`。当前默认生成的 `build/Debug/viewer.exe` 处于未优化 Debug 模式，点云排序与解析会显著慢于 Release。

<!-- video-to-3dgs-validation -->
## 实拍视频闭环边界（2026-12-10）

实测与排障依据见 [VIDEO_TO_3DGS_VALIDATION.md](VIDEO_TO_3DGS_VALIDATION.md)。

- COLMAP 3.11.1 no-CUDA 在本机 CPU 匹配时出现 Windows 访问异常（8/1线程均复现）；切换官方 3.10 no-CUDA 后完成。未证明异常根因，不能归因于 CUDA 驱动。默认 SIFT 首次主模型 40/120，增强仿射/域尺度特征和引导匹配后重新验收，原始失败证据保留。
- 补匹配曾注册 116/120，但邻接图像检查发现低纹理歧义/手部遮挡导致少量位姿跳变，最终从模型中剔除 11 个不可靠位姿并重新 BA；全部 120 输入保留，正式模型为 105/120（87.5%）。此前 3240 次试跑归档，最终训练从头开始。高注册率或低重投影误差均不能单独证明相机轨迹真实准确。
- 原视频压缩、运动模糊、失焦和少纹理限制几何/图像细节；SfM 和 3DGS 成功不代表恢复了真实物理网格。1/8 视频帧留出与训练帧邻近，报告指标只对应当前场景/拍摄轨迹。
- 平均相机上方向对齐不是 IMU/重力真值校准；零重投影变化验证的是 SE(3) 几何不变量。
- **SH 坐标转换尚未闭环**：`GaussianData::convertToYUp` 旋转位置和四元数，未同步旋转 `sh`。几何朝向及两后端相同 SH 计算可通过当前验收，但不能声称与官方训练相机在所有方向上的 SH 颜色严格等价。若后续要求跨官方/查看器的像素等价，需同步旋转 SH 系数或逆变换 SH 查询方向，并另做同相机测试。本任务遵守仅新增报告/轻量图表的仓库范围，没有改动渲染代码。
- 整卡显存轮询值是采样最大值，不是连续峰值；PyTorch allocated/reserved 也不含全部驱动上下文。基准 GPU 区间边界不同，不能把两后端 GPU ms 当作同定义的纯 kernel 比较。
- `--benchmark` 用全场景 95% 半径自动取景，包含桌面和不完整背景时主体会偏小；当时没有正式固定相机 CLI；裁剪任务现已新增 `--camera` 轨道相机预设（仍不直接导入 COLMAP 外参）。报告补充的主体近景来自仓库外、只开放访问权限的同渲染实现验证工具，保留原始全部点；原始程序基准和近景工具分别记录。背景漂浮点/空洞仍可见，不能把主体可辨等同于完整房间重建。
- Release 重新构建若在 vcpkg applocal 阶段提示旧 PowerShell 路径失效，可清除本地生成缓存 `Z_VCPKG_PWSH_PATH` / `Z_VCPKG_POWERSHELL_PATH` 后重新 configure/build；不要把主机运行时绝对路径写入共享 CMake。

<!-- crop-filter-validation -->
## 空间裁剪与漂浮物滤波状态（2026-12-10）

- [x] Sphere / AABB、最大激活尺度、最小激活 opacity；OpenGL/CUDA 同源 inclusive 谓词、空集合背景、独立手动 frustum 组合、重采样保留参数、Reset。
- [x] 双后端青色 Box / Sphere 线框、状态恢复、可滚动 ImGui 控件和生产 viewer 固定相机 CLI。CUDA11.8 / 纯 GL Release 均通过，证据见 [CROP_FILTER_VALIDATION.md](CROP_FILTER_VALIDATION.md)。
- 中心裁剪不是体积布尔切割：中心在范围内的高斯仍可能有尾部越界；空间内的桌面点也会保留。它不识别语义，过强 scale/opacity 阈值会删掉真实底座/边缘。
- CUDA 仍按原 N 执行筛选和 preprocess，减少的是被拒绝点的 tile 展开、排序和片元工作；CPU 只在参数变化时重建 GL 索引。不能把过滤后可见数当作 CUDA 缓冲容量或输入 N。
- 全关闭不增加 GPU kernel/分配/属性上传，保留旧初始化排序。CPU 仍有配置打包与分支，无法宣称数学意义的零 CPU 指令；短时整帧计时受频率/桌面调度影响。旧 TBB depth-only 非稳定排序有等深点顺序敏感性，Reset 后与单独预热画面可能有极少 1 级 RGB 差异；不要为消除这些差异擅自更改旧版排序兼容性。
- 先前视频任务记录的 SH 坐标基变换缺口仍存在；更高的 GL/CUDA PSNR 只证明本查看器内两种光栅结果接近，不代表与训练器 SH 方向严格等价。

<!-- scene-switching-validation -->
## 动态 SH / 场景切换状态（2026-12-10）

#4 的标准 SH-0/1/2 加载缺口与 #8 的拖放缺口已解决，历史章节保留供对照，当前状态以顶部列表和 [SCENE_SWITCHING_VALIDATION.md](SCENE_SWITCHING_VALIDATION.md) 为准。

- 已完成九场景双后端及纯 GL Release 切换、非默认设置保留、精确 Keep Camera、失败画面保护、UTF-8 路径、真正的原生文件对话框接受/取消及工作目录保护。
- 加载是同步 CPU 解析/统计，在帧间执行，大文件切换会暂停刷新一段时间；不是后台流式加载。解析失败完全保留旧场景；成功后先释放旧 GPU 再上传，不保留双场景 GPU 回滚副本。CUDA 分配失败沿用现有错误提示与 GL 回退。
- 仍不支持 SuperSplat 压缩 PLY、非 float32 基础属性和缺失必要属性；SH 模式有效阶数受实际文件限制。两种光栅算法仍不保证逐像素一致。
- 默认 JetBrains 字体不覆盖全部 CJK 字形，ImGui 文件名可能显示缺字；UTF-16 对话框、UTF-8 路径读取和窗口标题不受影响，歌单可指定易读名称。
- 原模型旋转/非默认坐标转换/SURFEL 和 SH 坐标基转换问题不在本次修复范围。显存轮询值仅是离散采样最大值，不能替代连续峰值或无限规模场景保证。
