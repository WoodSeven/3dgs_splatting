# 手机视频 → COLMAP → 3DGS → 双后端闭环验收

日期：2026-12-10 19:37 +0800。以下数据来自本机实际运行；输入为用户拍摄的桌面黄色公鸡摆件视频，未下载预训练 PLY。

## 结果与验收

| 验收项 | 实测结果 |
| --- | --- |
| 便携 CPU 工具与原环境 | COLMAP 3.10 no-CUDA、FFmpeg 9.1；原 venv 版本及关键导入文件哈希前后相同 |
| 抽帧 | 1,707 帧中选 120 张，原生 720×1280 |
| 主模型注册 | 105/120 = 87.50%（门槛 ≥85%） |
| Z-up | det(R)=1.000000000000，最大投影变化 1.251e-11 px |
| 训练 | SH-3 / 30,000 次完成，未降分辨率；无 CUDA/OOM 错误 |
| 正式测试 | 14 个留出视图，7k/30k 均有 PSNR、SSIM、LPIPS |
| Release 与原生查看器 | Release 增量构建成功；7k/30k 双后端、全采样、UI/回调及窗口变化检查通过 |
| 仓库卫生 | 查看器仓库仅增加报告与轻量图表、同步文档；原视频、帧、二进制、数据库和 PLY 均在仓库外 |

## Phase 1–2：工具、视频与清晰帧

- 硬件：NVIDIA GeForce RTX 3050 Laptop GPU, 522.06, 4096 MiB；CUDA 11.8 / sm_86。没有升级系统 CUDA、驱动或训练环境。
- Python 3.10.22，torch 2.1.2+cu118，torchvision 0.16.2+cu118，NumPy 1.26.4。`diff_gaussian_rasterization` 和 `simple_knn._C` 前后导入正常。版本、文件 SHA256、源仓库提交见 [all_metrics.json](video_repro/all_metrics.json)。
- 视频：`F:/3DGS/video/ee5306e7a7fb19e8ab0b32b26be430bf.mp4`；3,699,216 bytes；HEVC Main / yuvj420p；编码及显示尺寸均为 720×1280，30 fps，56.90 s，1,707 帧。MP4 无旋转 side data/tag，rotation=0°；FFmpeg 默认 autorotate 保留。
- 视频 SHA256：`3ea2d317e2367dca286f621f971294c885cd11176074e50da3591f6c8bccd635`，任务结束再次校验相同。
- CPU 解码全部帧；划分 120 个等时长桶，每桶 0.474167 s；每桶选择灰度四邻域 Laplacian 方差最大者（reflect 边界、灰度 0–255）。输出无损 `frame_0001.png`…`frame_0120.png`，没有放大或降分辨率。解码/评分/保存耗时 75.03 s。
- 选中帧方差 min / median / mean / max：2.49261 / 6.63973 / 9.10374 / 101.76323。这些数值依赖灰度和核定义，不与其他工具的阈值直接比较。
- 已目视检查源帧 1、40、80、120：方向正确、无损坏，近景/侧后景/俯视/远景均覆盖。视频本身有失焦、运动模糊与较强压缩，挑选最清晰帧不能恢复已经丢失的细节。

![四个时段的抽帧检查](video_repro/extracted_contact_sheet.png)

工具来自 [COLMAP 官方 3.10 release](https://github.com/colmap/colmap/releases/tag/3.10) 的 `colmap-x64-windows-nocuda.zip`（二进制自报 3.10-dev / 0bd66d9），以及 [FFmpeg 指向的 Windows 构建](https://ffmpeg.org/download.html) / [Gyan essentials](https://www.gyan.dev/ffmpeg/builds/)。两个压缩包 SHA256 分别为 `3748de581f73a33f1b338d8063c36dbbbd72c8d6fbb807c2f46f3a0af1c63948`、`b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd`；FFmpeg 下载后与发布方 SHA256 文件核对一致。

## Phase 3：SfM 与 Z-up 刚体对齐

所有特征提取/匹配显式 `use_gpu=0`，COLMAP 本身也不含 CUDA。单个共享 SIMPLE_RADIAL 相机。使用仿射 SIFT + domain-size pooling，`peak_threshold=0.001`、`max_num_features=16384`，8 CPU 线程；先穷举匹配、block10、guided_matching=1。焦距 1200 px 是初始化值，非实测内参，随后由 BA 优化。增强映射首先得到 44/56 帧两个分量；保留双视图轨迹、三角化/过滤角 1°、初始化最少 40 内点/4°、绝对位姿最少 15 内点/0.15 内点率、重试 10 次后合成 98 帧单模型（81.7%），仍未达标。

随后在数据库副本中对 22 个未注册过渡帧涉及的 2,352 个弱匹配对重新计算：SIFT ratio/distance=0.9/0.9、交叉验证保留、guided_matching=1、几何内点率 0.15、最大几何误差 3 px、RANSAC 上限 50,000；从已有 98 帧模型继续 mapper，全局 BA 与点过滤保持执行。完整参数与各次成功/失败退出码在 JSON。没有删除难帧来改变注册率分母，也没有直接插入未经几何求解的相机姿态。

补匹配模型一度达到 116/120。进一步逐帧核对发现 10–16 帧处于低纹理歧义分支（13/14 还有手部遮挡），相邻画面实际接近而估计位姿有异常大跳变；74/75/90/91 为桌纹占主导、位姿不连续的俯视过渡帧。因此通过 COLMAP `image_deleter` 仅从重建模型中剔除这 11 个不可靠位姿，再做全局 BA（最多 200 次，实际收敛 25 次）。**全部 120 张输入和注册率分母保留**，最终是 105/120（87.50%），不是把 105 重新当作分母。原 116 帧模型和原始匹配均保留。脚本 `filter_pose_outliers.py` 及 `pose_quality_filter.json` 记录名单和理由。

该质量检查发生在首次试跑早期；试跑在 3,240 次停止并完整归档为 `output/custom_video_pose_trial`，未用于正式指标。筛选、BA、重新去畸变、重新 Z-up 校验之后，正式 `output/custom_video` 从第 0 次开始训练。报告中的 7k/30k 数据只来自此正式运行。筛选没有消除视频少纹理/遮挡的全部风险，低重投影误差本身也不构成所有相机位姿真实准确的证明。

另按全部保留 3D track 建图核验：相机连通分量大小为 `[105]`，所有稀疏点至少有 2 个有效观测；筛选没有把模型拆成多个互不连接的相机组。完整 track 长度直方图在 JSON 中。

最终主模型：105 注册图像、65,626 个稀疏点、1 个共享相机。各轮分模型的图像/点数及准确路径见 JSON；先按注册数选择最大映射分量，再作上述位姿质量筛选，不以未筛选的 116 帧试验模型作为正式数据。最终数据库为 `datasets/custom_video/database_transitions.db`，畸变重建保留在 `datasets/custom_video/distorted/sparse_quality/`，undistorter 生成 `images/` 与官方兼容 `sparse/0/`，相机为 PINHOLE，尺寸 713×1280，参数 `[1197.3240008474875, 1197.6588179147357, 356.5, 640.0]`。

**排障记录：** 首选 3.11.1 no-CUDA 在 8 线程与 1 线程匹配时都以 Windows 访问异常 3221225477 退出，未发生 CUDA 调用；转用 3.10 后完成。默认 SIFT 的首次映射最大分量只有 40/120（33.3%），因此增加特征与几何引导后重做。失败日志、部分数据库、初始模型均保留；不把探索失败写成最终成功。类似 3.11.1 CPU matcher 崩溃在 [上游 issue #3139](https://github.com/colmap/colmap/issues/3139) 有报告，但没有据此断定本机异常的根因。

对齐脚本：`F:/3DGS/repro_work/video_to_3dgs/align_colmap_zup.py`，官方模型读写辅助保留原许可证。训练之前将未对齐模型完整备份到 `sparse/0_raw/`。对各相机计算 `up=-Rᵀ(0,1,0)` 并求平均，用右手旋转 A 将其归一化方向映射到 +Z；随后把旋转后的点云逐轴中位数平移到原点。仅作 SE(3)，scale=1，不改变基线或内参。

列向量公式：`X'=A X+b`，`R'=R Aᵀ`，`t'=t−R'b`。对写出再读回的二进制模型，按全部有效 track 重算投影，并检验相机中心和基线。

| 几何检查 | 实测 |
| --- | ---: |
| 平均相机 up 一致性（归一化前模长） | 0.745938389 |
| 对齐后的单位平均 up | `[-1.9844767181637867e-17, 3.2602117512690784e-17, 1.0]` |
| det(A) | 1.000000000000000 |
| ‖AᵀA−I‖ | 4.249e-16 |
| 对齐后点云中位数 | `[5.551115123125783e-17, -6.938893903907228e-17, 0.0]` |
| 有效重投影观测数 | 176,496 |
| 平均重投影误差：前 / 后 px | 0.928193226349 / 0.928193226349 |
| RMSE：前 / 后 px | 1.219688559815 / 1.219688559815 |
| 最大投影坐标变化 px | 1.251e-11 |
| 最大相机基线变化（模型单位） | 1.377e-14 |
| 内参完全相同 | True |

该 Z-up 是平均相机上方向约定，未使用 IMU 或地面法向测量；零重投影劣化是几何不变量验证，不代表物理重力方向的独立真值验证。

## Phase 4：训练与正式留出评测

官方训练提交 `2eee0e26d2d5fd00ec462df47752223952f6bf4e`；前向/反向和密度控制保持已有官方实现。复用上一轮 Windows 构建兼容修补、训练遥测以及逐图评测的内存调整，没有新增算法改动。训练使用默认黑背景，**没有 `--white_background`**，SH-3、随机种子 0，`--eval --data_device cpu -r 1`。图像分辨率为 713×1280，保留原生等级，没有 OOM 降采样。

按已注册图像文件名排序，每第 8 张留出，共 91 train / 14 test。SfM/BA 与稀疏点云/颜色初始化使用全部已注册帧，留出仅指测试 RGB 不参加 3DGS 图像训练损失；相邻视频帧高度相关，指标是该视频的留出视角结果，不能当作跨场景泛化成绩。

```powershell
Set-Location F:/3DGS/gaussian-splatting
$env:TORCH_HOME='F:/3DGS/torch-cache'
.venv/Scripts/python.exe train.py -s F:/3DGS/datasets/custom_video -m F:/3DGS/gaussian-splatting/output/custom_video --eval --data_device cpu -r 1 --iterations 30000 --test_iterations 7000 15000 30000 --save_iterations 7000 30000 --checkpoint_iterations 7000 15000 30000
.venv/Scripts/python.exe render.py -m output/custom_video --iteration 7000 --skip_train --data_device cpu
.venv/Scripts/python.exe render.py -m output/custom_video --iteration 30000 --skip_train --data_device cpu
.venv/Scripts/python.exe metrics.py -m output/custom_video
```

主训练函数总耗时 **62m 24.8s**，包含数据加载、在线验证、PLY/恢复 checkpoint 保存；控制器端到端耗时记录在 JSON。7k/30k PLY 均有完整标准 SH-3 属性、全部数值有限；对应 `.pth` 另存供恢复。allocated/reserved 是 PyTorch allocator 的累计峰值，不含全部驱动上下文；训练时整卡约每 2 秒轮询最高 **2396 MiB / 4096 MiB**，采样值不是连续峰值（间隔另含查询命令耗时）。

正式结果来自 PLY 重新加载后的官方 render.py PNG，再由 metrics.py 在所有留出视图上计算；SSIM/PSNR 越高越好，VGG16/v0.1 LPIPS 越低越好。评测保持该固定官方版本的输入范围与指标定义，逐图上传、禁用梯度、缓存同一 VGG 网络以适配 4GB。

| 迭代 | Gaussian 数 | PLY MiB | 到节点累计耗时 | 峰值 allocated / reserved MiB | PSNR dB | SSIM | LPIPS |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 7,000 | 204,320 | 48.33 | 14m 56.5s | 683.1 / 1842.0 | 25.91706 | 0.935794 | 0.207716 |
| 30,000 | 250,592 | 59.27 | 62m 23.4s | 896.9 / 2278.0 | 26.19001 | 0.936167 | 0.194371 |

30k−7k：PSNR +0.27295 dB，SSIM +0.000373，LPIPS -0.013345。

在线浮点渲染验证（不是上述 PNG 正式指标）：

| 迭代 | Gaussian 数 | 在线 PSNR dB | 在线 L1 | 累计耗时 |
| --- | ---: | ---: | ---: | --- |
| 7,000 | 204,320 | 26.10195 | 0.0399069 | 14m 56.5s |
| 15,000 | 250,592 | 24.79135 | 0.0464988 | 33m 4.1s |
| 30,000 | 250,592 | 26.36234 | 0.0394050 | 62m 23.4s |

代表视图在查看指标前按留出序列的 0、1/3、2/3 位置固定，源图像分别为 `frame_0001.png, frame_0044.png, frame_0086.png`。图中只有等比缩放与文字标注，无锐化、配准或画面修补。

![GT、7k、30k 三视角对照](video_repro/custom_video_test_comparison.png)

## Phase 5：原生 Release 双后端验收

查看器提交 `bc53ea09d34043c459d8a3e1c34a05759c10926e`，本任务未修改仓库内 C++/CUDA/GLSL。`cmake --build --preset vcpkg-local-release` 最终通过；首次构建遇到主机升级后遗留的 vcpkg PowerShell 缓存路径，使用 `cmake --preset vcpkg-local -U Z_VCPKG_PWSH_PATH -U Z_VCPKG_POWERSHELL_PATH` 刷新生成配置后通过，未改动共享 CMake/源码。

基准：1280×720，Sampling Ratio=1.0、SH-3、Scale=1、FoV=60°、VSync=OFF、GL Depth Sort=ON。每个 PLY 自动取景一次后冻结相机，两个后端共用该矩阵；不同 PLY 之间会各自取景，不能把跨迭代截图差异全归因于训练。预热至少 30 帧/0.5秒，测量至少 120 帧/2秒。

整帧时间包含同步完成与 swap/poll，不含 UI。Render wall 包含渲染与等待；CUDA GPU event 含前向、转换和呈现传输，GL query 可能计入 CPU 排序造成的等待，两者不是相同边界的纯 kernel 时间。帧率为本次固定视角的实际值，不推断所有场景的优劣。

| PLY 迭代 | 后端 | FPS | 整帧 ms | Render wall ms | GPU 区间 ms | 后端 PSNR dB / MAE(0–255) | 呈现 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 7,000 | OpenGL | 314.12 | 3.1835 | 2.5504 | 0.8467 | 43.8487 / 0.310984 | OpenGL |
| 7,000 | CUDA | 170.77 | 5.8557 | 5.1721 | 4.8628 | 43.8487 / 0.310984 | PBO interop |
| 30,000 | OpenGL | 324.98 | 3.0772 | 2.9968 | 1.0489 | 38.7679 / 0.567194 | OpenGL |
| 30,000 | CUDA | 158.93 | 6.2921 | 5.6252 | 5.2957 | 38.7679 / 0.567194 | PBO interop |

后端一致性由整幅 RGB（含背景）直接比较，另用 Python 独立重算；它与上面的测试集 GT 质量是两个指标。3σ 截断、半径和早停造成的差异没有做后处理。原始 `--benchmark` 按整个场景取景，桌面和背景占据较大范围，主体在整体截图中偏小；背景可见漂浮点、破碎区域和未观测空洞，不能据此宣称完整房间已高质量重建。

![30k OpenGL 与 CUDA 同视角](video_repro/custom_video_30000_backends.png)

为核验主体朝向与可辨识度，另做原生补充近景：`repro_work/video_to_3dgs/closeup.cpp` 直接复用 `viewer.h` 的实现，仅在仓库外副本增加一个 `public:` 访问入口；原始 `liteviz_cuda.lib`（含 CUDA 包装器）和其余渲染源码保持不变。近景相机从 `frame_0001.png` 的 COLMAP 相机位置与主体 ROI 的中位深度生成，使用世界上方向、FoV60，**保留原始 30k PLY 全部 250,592 个点**。近景程序是补充验证工具，上表 FPS/计时仍来自原始 `viewer.exe` 的整体基准。副本逐字节验证除访问声明外完全相同，参数、验证与图像误差记录在 JSON。

补充近景目视确认摆件完整、方向正常、居中且可辨，两个后端无明显几何错位。近景后端 PSNR **39.5596 dB**、MAE **1.704265/255**；颜色/眼睛纹理仍有模糊和重建误差，与官方 GT 的严格方向着色等价范围见下文。原生 Windows 控制接口在本次环境重试后仍报 `Managed execution requires a usable CODEX_CLI_PATH`，所以未把这组补充图称作 OS 鼠标自动操作的原始可执行程序截图。

![30k 完整原始 PLY 的补充近景](video_repro/custom_video_30000_closeup_backends.png)

![7k OpenGL 与 CUDA 同视角](video_repro/custom_video_7000_backends.png)

两个检查点均运行实际 ImGui 面板 120 帧/后端，并通过 SH0–3、Scale 0.5/1.5、FoV35/90、背景、真实窗口 960×540/1280×720、零 framebuffer、0.25→1.0 重采样、生产鼠标捕获回调与相机保持检查，`validation.txt` 全部 PASS。这是原生窗口/UI 渲染和回调行为自动验证，未声称逐项手动点击。

整卡约每 0.5 秒轮询峰值：7k **283 MiB**、30k **312 MiB**，均在 4096 MiB 内；含全采样及 UI/重采样验证过程，非连续硬件峰值。

**SH 等价范围：** 当前加载器把位置和四元数从 Z-up 转到 Y-up，未同时旋转 SH 系数；因此不能把本次后端一致性和训练前的 Z-up 对齐解释成查看器与官方训练相机的“100%物理精确方向着色”等价证明。该边界已同步至 KNOWN_ISSUES，不影响本次几何重投影不变量与同状态双后端对比的定义。

## Phase 6：路径、复现记录与课堂演示

| 路径 | 内容 |
| --- | --- |
| `tools/colmap/3.10-nocuda/` | 最终使用的 CPU SfM 工具；3.11.1 保留供排障 |
| `tools/ffmpeg/portable/ffmpeg-9.1-essentials_build/` | ffmpeg / ffprobe |
| `datasets/custom_video/input/` | 120 张选中原生 PNG |
| `datasets/custom_video/database_transitions.db` | 最终特征/匹配数据库；原 enhanced 数据库保留 |
| `datasets/custom_video/distorted/sparse_quality/` | 最终畸变 SfM 分模型；前几轮分模型保留 |
| `datasets/custom_video/images/` | 去畸变图像 |
| `datasets/custom_video/sparse/0_raw/`、`sparse/0/` | 对齐前备份、Z-up 官方模型 |
| `gaussian-splatting/output/custom_video/` | 日志、遥测、7k/30k PLY、7k/15k/30k 恢复 checkpoint、测试渲染与指标 |
| `gaussian-splatting/output/custom_video_pose_trial/` | 停止于 3,240 次的质量排查试跑，未用于正式指标 |
| `gaussian-splatting/output/viewer/custom_video_7000/`、`custom_video_30000/` | 原生 PPM、CSV、相机、验收和显存采样 |
| `repro_work/video_to_3dgs/` | 全部脚本、工具/环境来源哈希、命令、排障日志和文档备份 |
| `liteviz-gs/docs/video_repro/` | 可纳入 Git 的轻量图表与完整指标 JSON/CSV |

课堂实时 Demo 一行命令：

```powershell
& F:/3DGS/liteviz-gs/build/Release/viewer.exe F:/3DGS/gaussian-splatting/output/custom_video/point_cloud/iteration_30000/point_cloud.ply
```

普通交互默认采样 0.10；演示完整细节时在面板将 Sampling Ratio 设为 1.00 并 Resample，切换 OpenGL/CUDA 保留相机。自动验收命令：

```powershell
& F:/3DGS/liteviz-gs/build/Release/viewer.exe F:/3DGS/gaussian-splatting/output/custom_video/point_cloud/iteration_30000/point_cloud.ply --benchmark F:/3DGS/gaussian-splatting/output/viewer/custom_video_30000
```

补充近景交互 Demo（仓库外验证工具，预设主体相机及全采样，复用同一控制面板/渲染实现）：

```powershell
& F:/3DGS/gaussian-splatting/.venv/Scripts/python.exe F:/3DGS/repro_work/video_to_3dgs/run_closeup.py --interactive
```

结构与验收文档已同步：工作区 README/AGENTS、查看器 README/AGENTS、ARCHITECTURE、KNOWN_ISSUES，以及 CUDA_BACKEND_VALIDATION、TRAINING_REPRO_VALIDATION 的新场景入口。原视频、PLY、原始帧和工具未写入查看器仓库。

最终审计：100 个本地文档/图表链接有效；14 个测试视图的 7k/30k GT 逐像素一致；视频与全部 120 张选中输入哈希不变；原训练环境关键导入及查看器源码不变；正式训练、评测及两个原始查看器基准均正常退出。审计记录保存在 `repro_work/video_to_3dgs/final_audit.json`。

完整数据：[all_metrics.json](video_repro/all_metrics.json)；[training_metrics.csv](video_repro/training_metrics.csv)；[per_view_metrics.csv](video_repro/per_view_metrics.csv)；[viewer_metrics.csv](video_repro/viewer_metrics.csv)；[frame_selection.csv](video_repro/frame_selection.csv)。原始重投影变换与全部运行命令保留于本地 `repro_work/video_to_3dgs/`，不依赖报告里的四舍五入值。

<!-- crop-filter-validation -->
## 后续裁剪功能验收

本文保留该阶段原始数据。正式 viewer 后续新增 `--camera`、Sphere/AABB、scale/opacity 筛选及双后端线框；当前小黄鸡同视角前后对比、Release ON/OFF 与边界检查见 [CROP_FILTER_VALIDATION.md](CROP_FILTER_VALIDATION.md)。
