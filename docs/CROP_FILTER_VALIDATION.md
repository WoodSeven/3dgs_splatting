# 双后端实时 3D 裁剪与漂浮物滤波验收

日期：2026-12-10（Asia/Shanghai）。基线：`v0.4-video-to-3dgs` / `39374d0`。按 [TASK_CROP_AND_FILTER.md](TASK_CROP_AND_FILTER.md) Phase 1–5 实现并验证。

## 1. 结果与实现范围

Sphere / AABB、最大激活尺度、最小激活不透明度、3D 青色线框、场景分位数默认值、ImGui/CLI、后端切换与重采样保留参数均已实现。CUDA11.8 与纯 OpenGL Release 构建均退出 0；纯 GL 无 CUDA DLL 导入；两套 exe 旁的新增 bounds shader 均与源码 SHA256 相同。

小黄鸡使用原始 250,592 点 PLY，全采样、1280×720、SH-3、Scale=1、FoV=60°、背景 RGB(51,51,51)、同一个固定相机。推荐组合保留 **27,753 / 250,592（11.07%）**。背景房间和白雾漂浮物明显减少，黄色身体、双眼、粉色鸡冠、绿色底座仍可辨。底座下方还保留一小片桌面，中心筛选不会自动区分物体与桌面；未声称语义抠图或恢复了完整物理模型。全部操作只影响内存，不写 PLY。

![同相机前后与双后端；展示图缩放为 960×540/格](crop_validation/before_after.png)

图中左右为裁剪前/后，上下为 GL/CUDA；定量指标来自未经缩放的原生 1280×720 PPM。

## 2. Phase 1–5 实现核对

| Phase | 落点 | 验收证据 |
| --- | --- | --- |
| 1：OpenGL | `filter.h`、`renderer.h`；不可变 splat SSBO，过滤/独立 frustum 索引交集，dirty 上传，空集合跳过 draw/upload | 原生六种 case、cull/filter/reset、SSBO handle 不变；Stitch 旧版像素回归 |
| 2：CUDA | POD 共享谓词、懒分配 filteredMeans、相机后方有限坐标、原 forward；上游零改动 | 42 CPU/GPU 掩码与边界测试、3 个带 roll/pitch/yaw 的相机；空集合背景；原 means 不变 |
| 3：线框 | `bounds_renderer.h`、`draw_bounds.vert/frag`；Box 12 边 / Sphere 三个 64 段大圆 | 双后端原生 UI 图；画线框前/后的纯场景截图逐字节相同、GL error=0 |
| 4：UI / CLI | 中心、形状、半径/三轴半尺寸、Focus/Use Target、阈值、Reset、Visible；`--camera` 与验证选项 | 设置跨切换/重采样保留；180 帧实时参数更新+线框+ImGui；原有 UI/回调测试 |
| 5：文档 | 两级 README/AGENTS、ARCHITECTURE、KNOWN_ISSUES、旧报告导航、本报告与轻量资产 | 结构和操作同步；源 PLY/大 PPM/工具/构建产物不进入 Git |

坐标都是加载器转换后的 **Y-up 查看器世界**；尺度取 exp 激活值，opacity 取 sigmoid 激活值，边界为 inclusive `<=` / `>=`。CPU 和 GPU 调用同源 POD 谓词；Sphere 的设备乘加显式舍入，防止 FMA 改变边界，未改官方 rasterizer 编译参数。

完整场景只在加载时计算 per-axis median、距离 R50/R95、max-scale q99 与绝对最大值。默认中心=median，半径/三个半尺寸=max(0.1,R50)，scale=max(0.001,q99)，opacity=0.05，全部开关 OFF。半径/半尺寸范围按 0.02R95–1.5R95（极小场景的上限至少 0.1），scale 滑条 0.001–max(2q99,0.5)，opacity 滑条 0–0.95；CLI 允许 opacity 到 1。`Reset Filter` 恢复这些默认值。

## 3. 同视角数值对比

| 配置 | 保留点数 / 250,592 | GL FPS / frame ms | CUDA FPS / frame ms | 后端 PSNR dB | MAE (0–255) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before (all OFF) | 250,592 | 106.25 / 9.412 | 89.84 / 11.131 | 39.5596 | 1.704265 |
| Box + scale + opacity | 27,753 | 492.51 / 2.030 | 287.46 / 3.479 | 51.1467 | 0.100711 |
| Sphere + scale + opacity | 31,384 | 601.21 / 1.663 | 300.33 / 3.330 | 54.9792 | 0.095431 |
| Scale only | 220,108 | 258.67 / 3.866 | 154.93 / 6.455 | 43.8603 | 0.777635 |
| Opacity only | 157,651 | 171.18 / 5.842 | 113.82 / 8.786 | 40.5463 | 1.458562 |

Box 推荐中心 `(-0.1,1.05,-0.1)`、半尺寸 `(0.7,1.15,0.7)`，Scale ≤ 0.12、Opacity ≥ 0.08。Sphere 对比用同一中心、r=1.4 和相同阈值。Scale-only / Opacity-only 各自仅启用相应阈值。

本轮 Box 相比未过滤整帧约 GL **4.64×**、CUDA **3.20×**；这是本机短时测量，受 GPU 频率、桌面调度影响，不作跨机器保证。表内 PSNR/MAE 比较两种查看器后端，**不是训练 GT 质量**；大量背景被移除也会影响总体指标，不能把 PSNR 上升当作主体重建质量提升。

另外，原生验证独立关闭其余条件，检查纯 Sphere / Box / scale / opacity 与组合（仅做截图/掩码验证，不把这些单帧截图伪作 FPS 测量）：

| 原生验证 case | 保留点数 | GL/CUDA PSNR dB | MAE (0–255) |
| --- | ---: | ---: | ---: |
| sphere | 42,061 | 52.8792 | 0.172844 |
| box | 34,409 | 50.8748 | 0.117048 |
| scale | 220,108 | 43.8603 | 0.777635 |
| opacity | 157,651 | 40.5463 | 1.458562 |
| combined | 27,753 | 51.1467 | 0.100711 |
| empty | 0 | ∞（完全一致） | 0.000000 |

这里纯 Sphere 的半径是推荐 Box 半尺寸的范数，即 sqrt(0.7²+1.15²+0.7²)，因此与上表 r=1.4 不同。完整原始 frame/wall/GPU 时间、呈现路径和整卡显存采样见 [benchmark_summary.csv](crop_validation/benchmark_summary.csv)。CUDA 均实际走 PBO interop。Box 运行整卡显存轮询最大值 386 MiB，未过滤 478 MiB；0.5 秒目标间隔轮询不是连续真实峰值，也不是进程独占显存。

## 4. 交互、线框与空集合

实际 GLFW 窗口运行生产渲染和 ImGui 路径，每帧同时改变裁剪尺寸、scale 与 opacity，180 帧/后端。以下整帧含 CPU 索引更新、GPU 同步渲染、线框、ImGui、`glFinish`、swap/poll，VSync OFF：

| 后端 | 帧数 | mean ms | p95 ms | FPS |
| --- | ---: | ---: | ---: | ---: |
| OpenGL | 180 | 10.535 | 13.876 | 94.92 |
| CUDA | 180 | 9.185 | 13.181 | 108.88 |

两者均超过 60 FPS，p95 小于 16.67ms。该阶段通过生产参数应用路径驱动连续更新，不冒称人工鼠标拖动测试。普通基准计时没有 UI/线框，与上表交互耗时区分；普通 core GPU/wall 时间也不含后置线框。

| 线框 | OpenGL | CUDA |
| --- | --- | --- |
| Box | ![OpenGL Box](crop_validation/opengl_box_ui.png) | ![CUDA Box](crop_validation/cuda_box_ui.png) |
| Sphere | ![OpenGL Sphere](crop_validation/opengl_sphere_ui.png) | ![CUDA Sphere](crop_validation/cuda_sphere_ui.png) |

面板可滚动，向下可操作 scale、opacity 和 Reset。Sphere 线框 UI 截图专门演示 r=1.0 的更紧范围，会截掉部分底座；主体质量对比使用上节的推荐 r=1.4 或 Box，不混作相同参数。线框使用独立 GL_LINES，不改 SSBO/相机；保存恢复 program、VAO、blend 开关/函数/方程、depth 开关/write mask、line width。两个后端在画完 Box/Sphere+UI 后重画纯场景，与画之前捕获逐字节一致。

极端 Sphere 放到远处后 kept=0，两后端原生整张截图所有 RGB 通道均为 51；没有 draw/upload 空索引错误、CUDA 错误或崩溃。CUDA 仍进入未修改的官方 forward，全部 radii/tiles 为零，成功输出背景。[空集合图片](crop_validation/empty_background.png)、[原生验收](crop_validation/native_validation.txt)。

GPU helper 在实际 250,592 点和 9 点边界样本上测试：7 种配置 × 3 个任意姿态 × 2 个数据集 = 42 项。包含阈值恰好等于与 nextafter 两侧、负 AABB 面及全隐藏点。CPU/GPU mask 完全一致，保留 means 原样不变，隐藏 means 全部有限且相机 z≈−10，原始 GPU means 读回不变。[逐项记录](crop_validation/gpu_predicate_results.csv)。另有 [7 项 CLI 拒绝测试](crop_validation/cli_validation.json)，覆盖 NaN、错误字段数、负 scale、opacity/采样/相机角度越界和缺失 benchmark。

`Reset Filter` 恢复 250,592 点和所有关闭状态；CUDA 与独立未过滤截图逐像素一致。GL 恢复后有 24 个通道相差至多 1/255，MAE=0.000008681、PSNR=98.7453dB；旧 depth-only 非稳定 TBB 排序对等深点的顺序敏感，保留旧排序以维持基线兼容，未掩盖此差异。

## 5. Release 构建与关闭筛选回归

硬件 RTX 3050 Laptop 4GB，Driver 522.06，CUDA 11.8.89 / sm_86，VS2019 MSVC 14.29，CMake 3.22.6。没有升级 CUDA、驱动、训练环境或修改 upstream rasterizer。

```powershell
cd F:/3DGS/liteviz-gs
cmake --preset vcpkg-local
cmake --build --preset vcpkg-local-release
cmake --preset vcpkg-local -B out/opengl-release -T host=x64 -DLITEVIZ_ENABLE_CUDA=OFF -U Z_VCPKG_PWSH_PATH -U Z_VCPKG_POWERSHELL_PATH
cmake --build out/opengl-release --config Release --target viewer
```

四条命令均退出 0，存在依赖 Eigen 的既有 C4819 编码 warning，零编译/链接错误。源码新增文件保持 ASCII；既有 `renderer.h` 保持 GBK 编码。新 shader 的自动部署沿用已有 CMake copy_directory，无需变更共享 CMake/toolset。纯 OpenGL 的 exe 导入检查无 CUDA DLL，实际推荐场景运行 482.90 FPS，截图与双后端构建中的 OpenGL **逐像素一致**。[导入检查](crop_validation/pure_gl_dependencies.txt)、[纯 GL 原生验收](crop_validation/pure_gl_validation.txt)。

Stitch 原始无滤波命令：

```powershell
& F:/3DGS/liteviz-gs/build/Release/viewer.exe F:/3DGS/Data/Stitch.ply --benchmark F:/3DGS/repro_work/crop_filter/final_stitch
```

| 后端 | 本轮旧版基线 FPS | 本轮新 Release FPS | 新旧无 UI 截图 |
| --- | ---: | ---: | --- |
| OpenGL | 498.40 | 862.36 | 逐像素相同 |
| CUDA | 234.37 | 313.28 | 逐像素相同 |

Stitch 保留全部 36,041 点，两后端 MAE=0.0439775、PSNR=60.5208dB，和既有 v0.2 结果相同；v0.2 与 v0.4 的渲染源码经 Git diff 验证一致。新旧每个后端各自的 RGB 完全一致，全部既有 SH0..3/scale/FoV/resize/零 framebuffer/重采样/ImGui 与回调检查 PASS。

全 OFF 不计算每点筛选，不增加 GPU kernel、splat SSBO 写入/重分配、masked-means 分配或线框资源；CUDA 直接用原 raw means。新增配置打包和条件判断仍是 CPU 指令，因此“零额外 per-frame overhead”仅能落实为零额外 GPU 工作且未测出性能下降，不能证明数学意义的零 CPU 纳秒。上述 FPS 波动不可当作关闭筛选带来的加速承诺。

## 6. 本地演示与复现

PowerShell 一行启动同视角全采样裁剪效果：

```powershell
& F:/3DGS/liteviz-gs/build/Release/viewer.exe F:/3DGS/gaussian-splatting/output/custom_video/point_cloud/iteration_30000/point_cloud.ply --sample-ratio 1 --camera "0.3136205739,0.9828469573,-0.6509062612,3.4060295249,-23.0130604844,42.7714652295" --crop-box "-0.1,1.05,-0.1,0.7,1.15,0.7" --max-scale 0.12 --min-opacity 0.08 --no-bounds
```

去掉 `--no-bounds` 显示线框；左键拖动旋转、右键平移、滚轮缩放。面板切换 OpenGL / CUDA，`Reset Filter` 恢复背景；`Use Camera Target` 和 `Focus Camera` 分别移动裁剪中心/相机轨道目标。纯 GL 可把 exe 换成 `F:/3DGS/liteviz-gs/out/opengl-release/Release/viewer.exe`。

在命令末尾追加 `--benchmark F:/3DGS/repro_work/crop_filter/recheck --verify-filters` 可复现定量与原生 UI 验收；正常基准不显示线框（显式 `--benchmark-bounds` 除外）。用于 Before 时删除三个筛选参数，保持相机、全采样和其余设置不变。

原 PLY SHA256：`2182e19e2f713fc714ccc0f57f3e63051a1f4fbc2ab6905137d817609b6af88f`，与视频阶段记录一致。当前源文件/两个 exe SHA256、具体命令和退出码在 [provenance.json](crop_validation/provenance.json)；检查结果在 [checks.json](crop_validation/checks.json)。原始 build/configure 日志、42 项 GPU helper 源码、旧版可运行备份、未缩放 PPM 和报告脚本保留在 `F:/3DGS/repro_work/crop_filter/`。

## 7. 限制

- 这是中心筛选。高斯椭球/尾部仍可能跨越边界，空间内背景也可能留下；更紧阈值曾使底座出现空洞，未采用为推荐参数。
- GPU 过滤仍需原 N 的 predicate/preprocess，只减少隐藏点的后续 tile/sort/fragment；CPU 修改参数时重建索引，未修改时复用缓存。
- Visible 是筛选数量；GL 另含手动 frustum 交集，CUDA 在自动 view/tile culling 前计数。普通对比未启用手动 Cull Once，故两者一致。
- 视频任务记载的 SH 坐标基转换缺口仍存在。本任务的同视角两后端接近不证明与官方训练相机的全方向 SH 颜色严格等价。
- 原始 PLY/训练产出、媒体、大 PPM、工具、build/out 均不进入查看器 Git；所有新增版本文件仅源码、文档和轻量证据。未修改 `third_party/diff-gaussian-rasterization/`。
