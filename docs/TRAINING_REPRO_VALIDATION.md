# 官方 3DGS 训练复现、SH 消融与双后端闭环验收

日期：2026-12-09 23:58 +0800。数据均为本机实际训练/渲染/评测结果，未使用下载的预训练 PLY。

SH-3 完成 **30,000** 次优化，800×800 测试 PSNR **35.7733 dB**、SSIM **0.98286**、LPIPS **0.01550**；达到约 34–36 dB 的目标区间（35.7733 dB）。SH-0 完成 7,000 次匹配预算实验。三个自训练 SH-3 PLY 均通过 liteviz-gs 双后端自动验收。

## 环境与来源

- RTX 3050 Laptop GPU，4GB，sm_86；驱动 522.06；CUDA Toolkit **11.8.89**；VS2019/MSVC **19.29.30159**。
- Python **3.10.22**，torch **2.1.2+cu118**，torchvision **0.16.2+cu118**，NumPy **1.26.4**；全部版本与构建参数见 [all_metrics.json](training_repro/all_metrics.json)。虚拟环境：`F:/3DGS/gaussian-splatting/.venv`。
- 固定下列 2023 年官方版本；训练算法/优化器/密度控制未改动。Windows simple-knn 只补 `#include <float.h>`；train.py 只加耗时/点数/显存观测。metrics.py 逐张读图和上传、缓存同一 VGG 模型并禁用梯度，指标公式、权重、输入范围和 200 视图平均方式保留该提交的官方定义。另用官方原 LPIPS 调用对单视图数值核对，缓存版本绝对差为 0，逐张加载的 tensor 与原读图路径相同。补丁及哈希在 `F:/3DGS/repro_work/`。

| 代码 | 提交 SHA |
| --- | --- |
| gaussian-splatting | `2eee0e26d2d5fd00ec462df47752223952f6bf4e` |
| diff-gaussian-rasterization | `59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d` |
| simple-knn | `44f764299fa305faf6ec5ebd99939e0508331503` |
| glm | `5c46b9c07008ae65cb81ab79cd677ecc1934b903` |
| liteviz-gs | `3c67195ac7ca736f614192903943037240595de2` |
| SIBR_viewers | `4ae964a267cd7a844d9766563cf9d0b500131a22` |

递归克隆的 Git shell 辅助程序受本机运行环境限制，所有子模块（含嵌套 GLM 与 SIBR）均已按官方 gitlink SHA 单独完整获取；不参与本次训练/显示的 SIBR 不构建。两个 CUDA 扩展编译、导入、实际 KNN 和 800×800 前向/反向短训练通过；后续正式训练、评测和 viewer 均没有 CUDA/OOM 错误。

数据为 **NeRF Synthetic lego**：100 train / 200 test、800×800 RGBA、原始相机与图像不改写。图像镜像 `rishitdagli/nerf-gs-datasets` 固定 `ba2938ee53ed123b179e1fc1b1adad58ae83c97e`；300 张图片逐一核对远端内容哈希。相机 JSON 来自内容相同的原始镜像，来源、SHA 与全部数据清单哈希在 JSON 中。官方读取器额外生成 `points3d.ply` 作为随机初始化缓存；SH-3 与 SH-0 的 input.ply 哈希相同。随机种子均为官方 safe_state 的 **0**。

上游：[官方代码](https://github.com/graphdeco-inria/gaussian-splatting/tree/2eee0e26d2d5fd00ec462df47752223952f6bf4e)；[数据镜像](https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/tree/ba2938ee53ed123b179e1fc1b1adad58ae83c97e/lego)。保留上游代码及数据许可。

## 训练与正式测试指标

全程 `--eval --white_background --data_device cpu -r 1`，未降低分辨率；其余优化参数保持该提交默认值。SH-3 按官方每 1k 提升一阶的日程激活 SH，保存 1k/7k/30k PLY，另保存恢复用 .pth。SH-3 总耗时 **28m 35s**；SH-0 总耗时 **5m 29s**。主实验超过 10 分钟，因此按任务要求消融运行 7k，与主实验 7k 检查点匹配。

下表 PSNR/SSIM/LPIPS 均为官方 render.py 输出 PNG 后由 metrics.py 对全部 200 测试视图实际计算；LPIPS 使用官方内置 lpipsPyTorch 的 VGG16/v0.1。PSNR/SSIM 越高越好，LPIPS 越低越好。

| 模型 | 迭代 | Gaussian 数 | PLY MiB | 到该节点累计耗时 | 显存峰值 allocated / reserved MiB | PSNR dB | SSIM | LPIPS |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| SH-3 | 1,000 | 19,219 | 4.55 | 1m 11s | 383 / 548 | 24.9209 | 0.87277 | 0.15092 |
| SH-3 | 7,000 | 255,447 | 60.42 | 5m 54s | 623 / 974 | 33.3108 | 0.97516 | 0.02742 |
| SH-3 | 30,000 | 324,468 | 76.74 | 28m 33s | 744 / 1404 | 35.7733 | 0.98286 | 0.01550 |
| SH-0 | 7,000 | 268,764 | 17.43 | 5m 29s | 365 / 652 | 32.3617 | 0.97105 | 0.03137 |

耗时从训练函数开始计，含数据加载、在线验证及此前保存；表中为对应里程碑时刻。显存为 PyTorch CUDA allocator 的累计峰值，不含驱动上下文；4GB 预算下没有触发降采样。原始精度 CSV：[training_metrics.csv](training_repro/training_metrics.csv)，完整逐视图结果：[per_view_metrics.csv](training_repro/per_view_metrics.csv)。

训练中直接用浮点渲染图验证的 PSNR/L1 如下；正式结果使用 PLY 重新载入后的 PNG，两条评测路径分别报告；15k 按任务只记录在线验证，不额外导出 PLY。

| SH-3 迭代 | Gaussian 数 | 在线测试 PSNR dB | 在线测试 L1 |
| --- | ---: | ---: | ---: |
| 1,000 | 19,219 | 24.94920 | 0.019102 |
| 7,000 | 255,447 | 33.39283 | 0.006356 |
| 15,000 | 324,468 | 35.27499 | 0.005217 |
| 30,000 | 324,468 | 35.89884 | 0.004900 |

## SH-0 / SH-3 消融

相同训练/测试划分、800×800、白背景、CPU 图像缓存、随机种子和初始点云；只改变最大 SH 阶数及按任务约定的运行总预算，在相同迭代检查点比较。密度控制规则不变，最终 Gaussian 数会随学习自然变化，不能视为固定点数的纯着色实验。

| 匹配迭代 | PSNR：SH0 / SH3 | SSIM：SH0 / SH3 | LPIPS：SH0 / SH3 | SH3−SH0 PSNR dB |
| --- | ---: | ---: | ---: | ---: |
| 7,000 | 32.3617 / 33.3108 | 0.97105 / 0.97516 | 0.03137 / 0.02742 | +0.9491 |

固定视图中，两组 7k 模型的整体轮廓和积木结构已经接近；放大视图 65，可见 SH-0 在车斗内侧、灰色连杆及连接件的明暗还原上仍有偏差，SH-3 更接近 GT。1k 到 7k 的改善最明显：1k 的凸点、履带和车斗内侧较模糊，7k 恢复大部分结构，30k 继续收敛细节。SH 阶数带来的缩略图差别相对细微，判断应结合全部 200 视图的量化结果；本实验没有单独分割高光区域，不能把全部指标提升都归因于局部高光。

下面三个测试视图在评测前固定为序号 0、65、145。每张上排为 GT / SH3@1k / SH3@7k / SH3@30k，下排为 GT / SH0@7,000 / SH3@7,000，最后一格列出该视图的匹配预算指标。

![固定测试视图 0](training_repro/test_view_000_comparison.png)

![固定测试视图 65](training_repro/test_view_065_comparison.png)

![固定测试视图 145](training_repro/test_view_145_comparison.png)

## liteviz-gs 闭环与性能

直接把三个自训练 SH-3 PLY 交给已有 Release viewer，未修改 viewer 源码或坐标转换。测试为 1280×720、Sampling Ratio=1、SH-3、Scale=1、FoV=60°、VSync=OFF，OpenGL Depth Sort=ON。每个检查点内部冻结同一相机比较两个后端；不同检查点/不同场景会各自执行一次自动取景，完整相机矩阵保存在 JSON。viewer 背景为其默认灰色，区别于正式训练测试的白背景。

至少 30 帧/0.5 秒预热、120 帧/2 秒统计；整帧时间含同步完成与 swap/poll，不含 UI、截图或重采样；wall 是渲染及等待完成的时间。CUDA event 包含前向、转换与传输，GL query 可能包含等待 CPU 排序的时间，不能当作纯 kernel 耗时直接比较。实际呈现路径在 CSV 中；本次均成功使用 PBO interop。

| PLY | 点数 | 后端 | FPS | 整帧 ms | Render wall ms | GPU 区间 ms | 两后端 PSNR dB / MAE(0–255) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| SH3 @ 1000 | 19,219 | OpenGL | 787.0 | 1.271 | 0.821 | 0.534 | 52.203 / 0.15579 |
| SH3 @ 1000 | 19,219 | CUDA | 435.1 | 2.298 | 1.836 | 1.587 | 52.203 / 0.15579 |
| SH3 @ 7000 | 255,447 | OpenGL | 207.2 | 4.826 | 4.014 | 1.438 | 49.026 / 0.15672 |
| SH3 @ 7000 | 255,447 | CUDA | 153.8 | 6.500 | 5.747 | 5.440 | 49.026 / 0.15672 |
| SH3 @ 30000 | 324,468 | OpenGL | 174.9 | 5.716 | 4.944 | 1.699 | 48.980 / 0.15134 |
| SH3 @ 30000 | 324,468 | CUDA | 134.3 | 7.445 | 6.696 | 6.394 | 48.980 / 0.15134 |
| bonsai（额外） | 569,418 | OpenGL | 116.6 | 8.580 | 8.500 | 2.472 | 54.524 / 0.13615 |
| bonsai（额外） | 569,418 | CUDA | 114.0 | 8.771 | 8.697 | 8.302 | 54.524 / 0.13615 |

本机这些视角下 OpenGL 帧率更高：自训练 30k 为 174.9 FPS，CUDA 为 134.3 FPS；额外 bonsai 为 116.6 / 114.0 FPS。较大场景中差距收窄，但不能据此推断所有场景的性能。

这里的两后端 PSNR/MAE 为整幅 RGB（含背景）统计，仅衡量 OpenGL 与 CUDA 输出一致性，**不是**模型对测试集 GT 的重建质量。bonsai 是已有本地点云的额外规模测试，非本次训练数据；跨场景性能还受覆盖率/overdraw 等因素影响。

自训练三个检查点的加载、SH0–3、Scale、FoV、背景、实际窗口 resize、零 framebuffer 分支和 .25→1 重采样均通过；相机保持断言通过。ImGui 实际渲染 120 帧，鼠标拦截以生产回调行为测试验证；没有声称逐项手工点击或 OS 级鼠标注入。截图均为左 OpenGL、右 CUDA，无额外几何配准。

![自训练 1k：双后端](training_repro/lego_sh3_1000_backends.png)

![自训练 7k：双后端](training_repro/lego_sh3_7000_backends.png)

![自训练 30k：双后端](training_repro/lego_sh3_30000_backends.png)

## 课堂演示与复现路径

- 1,000：`F:\3DGS\gaussian-splatting/output/lego_sh3/point_cloud/iteration_1000/point_cloud.ply`
- 7,000：`F:\3DGS\gaussian-splatting/output/lego_sh3/point_cloud/iteration_7000/point_cloud.ply`
- 30,000：`F:\3DGS\gaussian-splatting/output/lego_sh3/point_cloud/iteration_30000/point_cloud.ply`

例：

```powershell
F:/3DGS/liteviz-gs/build/Release/viewer.exe F:/3DGS/gaussian-splatting/output/lego_sh3/point_cloud/iteration_30000/point_cloud.ply
```

全部训练命令、render.py/metrics.py 命令及实际退出码/耗时保存在 [all_metrics.json](training_repro/all_metrics.json)。训练日志与在线观测分别为 `output/lego_sh3/train.log`、`output/lego_sh3/telemetry.jsonl`，消融对应 `output/lego_sh0/`；官方正式指标为各输出目录下的 `results.json` / `per_view.json`。viewer 原始 CSV、PPM、验证文本位于 `output/viewer/lego_sh3_1000`、`lego_sh3_7000`、`lego_sh3_30000`。

## 验收结论与边界

1. CUDA 11.8 / sm_86 的两个训练扩展已编译并实际运行，训练及评测无 CUDA/OOM 错误。
2. SH-3 完成 30k，1k/7k/30k PLY 完整，达到约 34–36 dB 的目标区间（35.7733 dB）。
3. SH-3 三个节点与 SH-0 消融均有真实 200 视图 PSNR、SSIM、LPIPS，数据可逐视图复核。
4. 三个自训练 PLY 均完成双后端闭环，额外 569,418 点 bonsai 规模测试已记录。
5. liteviz-gs 只新增本报告与 docs/training_repro/ 的轻量报告附件；未放入环境、数据集或 PLY，也未改动已有代码与原有任务文件。

这是单场景、单随机种子的本机复现，指标定义固定为上述官方提交；不把单场景结果替代论文多场景均值。完整资源均保留在 F:/3DGS，便于继续训练和课堂 Demo。

<!-- video-to-3dgs-validation -->
## 扩展复现：手机视频实景（2026-12-10）

手机视频 `custom_video`：120 张清晰帧，SfM 105/120（87.50%），训练前 Z-up 刚体对齐，SH-3 30,000 次；正式留出 PSNR 26.1900 dB / SSIM 0.93617 / LPIPS 0.19437。复用同一 CUDA11.8/cu118 环境，新增 CPU SfM、零重投影劣化的 Z-up 刚体对齐、黑背景/CPU图像缓存训练，以及 7k/30k 官方留出评测与原生双后端全采样闭环。数据来源、划分、显存、时间、全部指标和图像详见 [VIDEO_TO_3DGS_VALIDATION.md](VIDEO_TO_3DGS_VALIDATION.md)。
