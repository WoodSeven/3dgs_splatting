# CUDA 双后端实现与 Release 验收记录

日期：2026-12-09。基线提交：4f8765a；本报告对应当前工作区实现。

## 实现范围

- Phase 1：固定官方前向实现到 59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d，保留 Inria LICENSE；不含 backward 或 PyTorch。独立 liteviz_cuda 静态库，GLM 0.9.9.8 / CUDA 自带 CUB，MSVC forced include 不进入 NVCC。
- Phase 2：Eigen 显式行主序上传；SH[N,16,3]；F=diag(1,-1,-1,1) 相机转换；缓存工作区；Y 翻转 RGBA8 PBO 互操作；设备不匹配/注册失败时 pinned-host staging；resize 和显存预算处理；SH0..3、Scale、背景、wall/GPU 计时。
- Phase 3：共享相机/config/采样的运行时后端选择；TBB 排序；索引变化才上传且单帧至多一次；修复 SH 阈值、GLAD 返回值、鼠标捕获、60° FoV、17px 字体/380px 面板、GL4.3、资源路径与退出释放；ODR-safe。重采样先释放旧显存并保持视角和设置。
- Phase 4：README / ARCHITECTURE / KNOWN_ISSUES 已同步；新增可复现基准与功能验收入口。

## 构建证据

Windows、VS2019/MSVC 19.29.30159、CMake 3.22.6、RTX 3050 Laptop GPU 4GB、驱动 522.06。配置日志确认 CUDA **11.8.89**，architectures=**86**；cuobjdump 确认 forward、rasterizer_impl、conversion 三个对象都含 sm_86 cubin。

以下命令已成功（零编译/链接错误）：

```powershell
cmake --preset vcpkg-local
cmake --build --preset vcpkg-local-release
cmake --preset vcpkg-local -B out/opengl-release -T host=x64 -DLITEVIZ_ENABLE_CUDA=OFF
cmake --build out/opengl-release --config Release --target viewer -- /m:1 /nr:false
```

CUDA 可执行文件依赖 cudart64_110.dll；纯 OpenGL 的 dumpbin /dependents 不包含任何 CUDA DLL。两种 Release 均实际运行通过。仍有第三方 Eigen 编码提示与 GLM 默认函数注解提示，未修改第三方库消除这些警告。

本机 11.8 Toolkit 缺少 VS 集成，因此从 NVIDIA 11.8.86 redistributable 校验下载集成文件，在忽略的 out/cuda-toolkit 内补齐构建根目录，未修改系统 CUDA 或驱动；所有本机绝对路径只放在忽略的 CMakeUserPresets.json。VS 编译器 ID 的 Debug PDB 探测在受限环境触发 C1902，首次配置通过临时 _CL_=/Z7、_LINK_=/DEBUG:NONE 完成识别；后续上述正常配置命令通过，最终 Release 编译未使用这些临时环境覆盖。若清理整个 out，需要重新提供完整 CUDA 11.8 根目录。

最终 CUDA viewer.exe SHA-256：`26586e699d30b845454b1ac3e6f1f516558194146fe563af67e177eca2c851d9`。

## 同视角实测

1280×720、Sampling Ratio=1.0、SH-3、Scale=1、FoV=60°、灰背景、VSync=OFF；OpenGL Depth Sort=ON。场景初始质心与 95% 半径用于一次性取景，随后冻结同一相机；完整矩阵在 validation/*-camera.txt。CUDA 正常测试均为 **PBO interop**。

每后端至少预热 30 帧且 0.5 秒，至少统计 120 帧且 2 秒。表中 FPS 是总帧数/总 wall 时间；frame ms 包含同步完成、swap 和 poll，排除 UI/截图/初始化/重采样；每帧 glFinish 以可比地等待 GL 与 CUDA 完成。普通交互 UI 的 FPS 与本表方法不同。

| 场景 | 点数 | 后端 | FPS | 整帧 ms | 渲染 wall ms | GPU 区间 ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Stitch.ply | 36,041 | OpenGL | 931.3 | 1.074 | 0.654 | 0.267 |
| Stitch.ply | 36,041 | CUDA | 477.5 | 2.094 | 1.612 | 1.354 |
| te.ply | 139,410 | OpenGL | 361.5 | 2.767 | 2.039 | 0.759 |
| te.ply | 139,410 | CUDA | 254.5 | 3.929 | 3.356 | 3.076 |

CUDA GPU event 的区间含输入更新、前向、RGBA 转换与呈现传输；OpenGL query 包含渲染提交区间，可能包含 CPU 排序导致的 GPU 等待。两者不是纯 kernel 对比。

在这两个轻量场景和当前取景下，OpenGL 实测更快；不能据此推断大模型、高分辨率或高 overdraw 场景的结果。

强制 pinned-host staging 的 Stitch CUDA：**316.8 FPS / 3.156 ms**，渲染 wall 2.555 ms；所有功能检查通过，CUDA 输出和 PBO 路径 **逐字节一致**。本机正常注册成功，因此没有在真实 Intel/NVIDIA Optimus 不匹配硬件上触发注册失败；强制回退覆盖了 pinned-host 的转换、传输、resize 与释放路径。

## 视觉与功能验收

已检查两场景的原始 framebuffer 截图：同一方向、相同构图，无额外上下翻转或左右镜像，未观察到整体 splat 缺失。误差是整幅 RGB 图像（含背景）的统计，不能当作前景局部画质保证；quad 截断与 tile/早停差异使两后端不是逐像素一致。

下图均为左 OpenGL、右 CUDA：

![Stitch 同视角对比](validation/stitch-comparison.png)

![te 同视角对比](validation/te-comparison.png)

### Stitch.ply

```text
OpenGL: SH0..3, scale 0.5/1.5, background, FoV 35/90, resize 960x540/1280x720, zero framebuffer, resample .25/1, ImGui draw + captured mouse callbacks: PASS
CUDA: SH0..3, scale 0.5/1.5, background, FoV 35/90, resize 960x540/1280x720, zero framebuffer, resample .25/1, ImGui draw + captured mouse callbacks: PASS
Shared view matrix unchanged across switch/resample: PASS
```

RGB MAE (0..255): 0.0439775  
PSNR dB: 60.5208  
Channels with abs error >16: 0%

### te.ply

```text
OpenGL: SH0..3, scale 0.5/1.5, background, FoV 35/90, resize 960x540/1280x720, zero framebuffer, resample .25/1, ImGui draw + captured mouse callbacks: PASS
CUDA: SH0..3, scale 0.5/1.5, background, FoV 35/90, resize 960x540/1280x720, zero framebuffer, resample .25/1, ImGui draw + captured mouse callbacks: PASS
Shared view matrix unchanged across switch/resample: PASS
```

RGB MAE (0..255): 0.0789327  
PSNR dB: 55.7464  
Channels with abs error >16: 0.00455729%

ImGui 在每个后端额外运行 120 个实际 UI 帧并保存 framebuffer；鼠标捕获测试直接调用生产回调，确认滚轮/拖拽不会改变相机矩阵。窗口 resize 使用实际 GLFW 窗口；零 framebuffer 分支用尺寸为零的状态验证。重采样是生产 applySampling 路径，并断言相机矩阵不变。此处未声称逐项手工点击操作或 OS 级鼠标注入。

![CUDA 面板](validation/cuda-ui.png)

## 可移位运行与 Git 检查

将 viewer.exe、tbb12.dll、cudart64_110.dll 及 liteviz/ 资源目录复制到 out/portable，从工程外的工作目录运行；日志显示 shader 来自可执行文件旁的 out/portable/liteviz/shaders，双后端基准与全部功能检查通过。

构建日志位于忽略的 out/configure-final.log、out/build-final.log、out/configure-opengl-final.log、out/build-opengl-final.log。原始测量、相机矩阵和验证文本已复制到 docs/validation；临时 PPM、构建环境和历史构建备份留在忽略的 out 中。git diff --check 通过；无 build、PLY、imgui.ini 或本机预设进入待提交文件。原有未跟踪的 TASK_CUDA_BACKEND.md 未改动，未自动提交。

## 保留的限制

DEPTH/GAUSS BALL/SURFEL 属于 OpenGL 调试模式，CUDA 使用 SH0..3；SURFEL 仍为 SH3 占位。标准加载器仍要求 SH3 属性；压缩 PLY、非默认坐标转换、模型旋转和拖放加载不在本次扩展范围。4GB 显存下超预算场景会提示降采样并回退 OpenGL。官方 CUDA 代码保留独立的非商业研究/评估许可。

<!-- video-to-3dgs-validation -->
## 扩展验收：手机视频实景（2026-12-10）

手机视频经 CPU COLMAP、训练前 Z-up 对齐和官方 30k 训练后，增加了 7k/30k 标准 PLY 的原生 Release 全采样双后端验收。FPS、frame/render/GPU ms、PBO 呈现路径、整卡显存采样、UI/回调检查与同视角 PSNR/MAE 见 [VIDEO_TO_3DGS_VALIDATION.md](VIDEO_TO_3DGS_VALIDATION.md)；完整 CSV/JSON 位于 `video_repro/`。

<!-- crop-filter-validation -->
## 后续裁剪功能验收

本文保留该阶段原始数据。正式 viewer 后续新增 `--camera`、Sphere/AABB、scale/opacity 筛选及双后端线框；当前小黄鸡同视角前后对比、Release ON/OFF 与边界检查见 [CROP_FILTER_VALIDATION.md](CROP_FILTER_VALIDATION.md)。
