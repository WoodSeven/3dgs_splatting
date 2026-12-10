# 动态 SH 与运行时场景切换验收

日期：2026-12-10（Asia/Shanghai）。基线：`88ca820`（已提交的裁剪版本）。按 [TASK_SCENE_SWITCHING.md](TASK_SCENE_SWITCHING.md) Phase 1–4 完成实现、双构建和原生验证。

## 直接打开课堂歌单

```powershell
& F:/3DGS/liteviz-gs/build/Release/viewer.exe --scenes F:/3DGS/repro_work/demo_scenes.cfg
```

顺序为 Lego 1k → 7k → 30k → SH-0 7k → Chick Raw → Chick Cropped → Bonsai → Stitch → te。顶端 Scene 下拉框、Prev/Next 或 `[` / `]`、PageUp/PageDown 切换；Keep Camera 默认 OFF，打开后保留当前视角并优先于 preset camera。`Open PLY...` 和多文件拖入也复用同一帧间切换路径。

## 实现与 Phase 核对

| Phase | 实现 | 验证 |
| --- | --- | --- |
| 1 动态 SH | 连续 float32 f_rest 阈值 9/24/45，SH 维数 3/12/27/48；严格基础属性校验；保留源 RGB 块跨度 | 实际 Lego SH0；SH0–3×4 个 degree cap；SH1/2 原生双后端；SH0/零带 SH3 每后端像素等价 |
| 2 歌单 | `scenes.h`：ViewerOptions、同源数值校验、UTF-8/BOM cfg、相对父目录路径 | 全部键、相对中文路径；13 类非法配置的行号/节名；临时条目 canonical 去重 |
| 3 热切换 | 回调/按钮只排队，CPU 解析统计先成功，再释放旧 CUDA/GL 并上传；保留配置与相机策略；UTF-16 原生对话框 | 同进程九场景×两后端、纯 GL；大场景直切；失败恢复；键盘/拖入；对话框接受/取消和 CWD |
| 4 演示/文档 | 可移植 `demo_scenes.example.cfg`，仓库外 `repro_work/demo_scenes.cfg`，项目结构/操作/问题单同步 | 本报告与轻量资产；本机路径只在外部配置/文档/证据中 |

只支持标准未压缩 float32 基础属性；compressed、缺失属性、零顶点、截断和非有限激活数据会在 CPU 阶段失败。读取高阶文件但限制到低阶时，仍按**源阶数** RGB channel block 寻址；GL splat 步长为 `11+sh_dim`，CUDA 按 `[N,16,3]` 补零并限制有效 degree。请求的 Render Mode 保留，超出可用带时有提示，避免跨场景丢失用户选择。

切换顺序为解析/统计 → glFinish → 旧 CUDA owner reset → 旧 GL owner reset → 确认旧 SSBO 已删除 → 新场景上传，双后端验证进程记录 50 次此顺序。CPU 失败前完全不触碰旧 GPU。新条目无 sample_ratio 时沿用当前值，滤波先恢复新场景自动范围再应用条目；Keep Camera 关闭时采用显式 camera，否则 median/R95 自动取景。后端、非默认 VSync/SH1/FoV=47/Scale=0.7 均验证跨切换保留。

## 九场景双后端结果

同一个正式 `viewer.exe` 进程依次覆盖全部九场景的 OpenGL 和 CUDA。1280×720，全采样，FoV=60、Scale=1；请求 SH3，SH0 自动限制可用带。普通场景按 median/R95 取景，小黄鸡使用 cfg 的固定近景。逐项精确断言两后端 view matrix 相等。

| 场景 | 总点数 / SH 列数 | 保留点数 | GL FPS | CUDA FPS | 后端 PSNR dB | MAE (0–255) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lego 1k (19k) | 19,219 / 48 | 19,219 | 736.63 | 433.57 | 53.1510 | 0.128384 |
| Lego 7k (255k) | 255,447 / 48 | 255,447 | 231.97 | 157.98 | 48.4098 | 0.149989 |
| Lego 30k (324k) | 324,468 / 48 | 324,468 | 170.75 | 132.92 | 49.0907 | 0.133599 |
| Lego SH-0 @ 7k (269k) | 268,764 / 3 | 268,764 | 216.09 | 169.99 | 47.2036 | 0.166468 |
| Chick Raw (251k) | 250,592 / 48 | 250,592 | 123.69 | 95.81 | 39.5596 | 1.704270 |
| Chick Cropped (28k) | 250,592 / 48 | 27,753 | 713.86 | 374.36 | 51.1467 | 0.100711 |
| Bonsai (569k) | 569,418 / 48 | 569,418 | 114.00 | 113.63 | 53.4683 | 0.151793 |
| Stitch (36k) | 36,041 / 48 | 36,041 | 802.88 | 451.11 | 60.8473 | 0.040538 |
| Cactus / te (139k) | 139,410 / 48 | 139,410 | 377.77 | 268.11 | 54.6576 | 0.069959 |

每场景预热 15 帧，再采集至少 60 帧且不少于 0.5 秒；同步渲染完成，包含 swap/poll，不含 UI/加载。UI 截图另运行 120 个真实 ImGui 帧，避免加载暂停污染截图中的滚动 FPS。CPU load+stats 单独列在 [switching.csv](scene_switching_validation/switching.csv)，不含新场景 GPU 上传，因此不是端到端切换延迟。运行时 CPU 解析/统计为同步操作，大文件切换会短暂停止刷新。

SH0 实际 **268,764 点，sh_dim=3，PSNR 47.2036dB，MAE 0.166468**。图像接近但不是逐像素同值；原有 GL quad 和 CUDA tile 的截断/合成差异仍存在，没有为追求零误差修改 rasterizer。另用相同属性的 SH0 与 SH3 零高阶带，分别在 GL、CUDA 内验证原生图像逐像素一致，证明有效带/补零路径正确。

![实际 SH0 同相机双后端](scene_switching_validation/sh0_backends.png)

![原生 Scene 控件与 SH0 有效带提示](scene_switching_validation/scene_sh0_ui.png)

小黄鸡 Raw/Cropped 为同一原始 PLY 的独立预设；裁剪保留 27,753 点，没有把同路径预设去重合并。默认视角与保留用户修改后的视角均验证，Keep ON 的测试先偏移相机，避免仅靠两个相同 preset camera 误判。

![小黄鸡同视角预设切换](scene_switching_validation/chick_presets.png)

## 4 GB 显存与失败恢复

RTX 3050 Laptop 4GB，Driver522.06、CUDA11.8.89/sm86。完成 Bonsai569k → Lego30k324k → Chick251k → Bonsai → Chick → Lego30k 两后端直切；每次实际渲染生成工作区。零 OOM、零 GL/CUDA 渲染错误、没有后端意外回退。

| 原生验证进程 | 结果 | 整卡显存轮询最大值 |
| --- | --- | ---: |
| CUDA+GL Release 九场景及恢复/直切 | exit 0；10 组 PASS | 560 MiB |
| 纯 GL Release 九场景及恢复/直切 | exit 0；5 组 PASS | 218 MiB |

目标轮询等待 100ms，另有 nvidia-smi 开销；它是整卡离散采样最大值，不是连续真实峰值、进程独占值或任意规模模型保证。[原始采样](scene_switching_validation/vram_polling.json)。安全顺序同时由代码所有权、同步和每次上传前的旧 SSBO 删除断言验证；不以低显存读数单独推断从未双驻留。

![Bonsai 原生 CUDA 场景](scene_switching_validation/scene_bonsai_ui.png)

不存在文件、非 PLY、synthetic compressed header 和零点 PLY，均经过生产 dropCallback → pending → 主循环处理，显示非致命错误；active index、fullData 点数、SSBO 名称、filter、精确 view matrix 和重新渲染的全部像素均保持。有效中文大写 `.PLY` 多文件拖入、加入全部文件后切第一个、同 canonical ad-hoc 去重均通过；无采样配置的临时条目沿用 0.25 并清除旧滤波。

![错误提示与仍在渲染的旧场景](scene_switching_validation/failure_recovery_ui.png)

键盘测试直接调用已注册的生产 keyCallback，验证 WantCaptureKeyboard 阻止切换、只响应 PRESS、`]/PageUp` 经同一 pending 路径切换；不是额外替代渲染器。原生文件对话框的实际 GetOpenFileNameW 另用标准 Win32 hook 自动接受中文文件、取消；返回路径和接受/取消后的 CWD 均断言正确，未 mock 返回结果。UI 按钮仅请求对话框，主循环帧间执行；FILEMUSTEXIST/PATHMUSTEXIST/NOCHANGEDIR/UTF-16 缓冲与 WIN32 comdlg32 链接均就绪。

## 双 Release、低阶与兼容回归

```powershell
cd F:/3DGS/liteviz-gs
cmake --preset vcpkg-local
cmake --build --preset vcpkg-local-release
cmake --preset vcpkg-local -B out/opengl-release -T host=x64 -DLITEVIZ_ENABLE_CUDA=OFF -U Z_VCPKG_PWSH_PATH -U Z_VCPKG_POWERSHELL_PATH
cmake --build out/opengl-release --config Release --target viewer
```

四条命令退出 0，零编译/链接错误；保留依赖 Eigen 的既有 C4819 警告。VS2019/MSVC14.29、CMake3.22.6，未更新 CUDA/驱动/训练环境。`.cu`/MSVC forced include 隔离不变，上游 `third_party/diff-gaussian-rasterization/` 无差异。纯 GL exe 导入 COMDLG32，**没有 CUDA DLL 导入**；[导入记录](scene_switching_validation/pure_gl_dependencies.txt)。纯 GL 九场景与双构建内 GL 对比最大通道误差 2/255，详见 checks JSON（旧 TBB 等深顺序可能有微小差异）。

- 45 项 CPU/helper 检查全部 PASS：[loader_config_dialog_checks.csv](scene_switching_validation/loader_config_dialog_checks.csv)。16 组 SH source degree×cap 校验逐系数验证 RGB 跨度；4 组部分 rest 阈值、6 类坏 PLY、2 项有效 cfg、13 类非法 cfg、4 项原生对话框检查。
- SH1、SH2 合成文件分别完成正式双后端 `--benchmark` 和所有既有 SH/scale/FoV/resize/采样/UI 回调检查，PSNR 分别 59.5007 / 59.7413dB，MAE 0.072896 / 0.068962（0–255）。这些小测试用于维度/安全性，不用作真实模型质量指标。
- 旧单文件 Stitch 命令保持旧取景，GL/CUDA 各自与上一裁剪版本 PPM **逐像素一致**，后端 PSNR=60.5208dB、MAE=0.0439775。歌单自动取景的 Stitch 行与此取景不同，数值应分开理解。
- 现有 `--force-staging` 实际走 pinned-host 路径，两个后端截图均与普通 interop 运行逐像素一致。
- 现有 `--camera`、`--sample-ratio`、`--crop-box`、`--max-scale`、`--min-opacity`、`--no-bounds`、`--verify-filters` 组合回归通过；保留数仍为 27,753，六种过滤/空集合/Reset/frustum/线框原生验证 PASS。[旧筛选兼容检查](scene_switching_validation/crop_compatibility.txt)。
- 多位置参数 `Stitch.ply te.ply --benchmark ...`、纯 `--scenes` 无位置参数、中文 cfg 文件名和中文 cfg 内路径均实际运行退出 0。

## 复现与证据位置

```powershell
& F:/3DGS/liteviz-gs/build/Release/viewer.exe --scenes F:/3DGS/repro_work/demo_scenes.cfg --benchmark F:/3DGS/repro_work/scene_switching/recheck --verify-switching
```

验证模式要求上述九场景顺序；普通歌单不限制场景数。纯 GL 可替换 exe 为 `F:/3DGS/liteviz-gs/out/opengl-release/Release/viewer.exe`。cfg 与位置参数可混用，按输入顺序追加；显式全局 CLI preset 覆盖条目对应字段。模板仅含相对占位路径，实际本机 cfg 保存在查看器 Git 外。

- [双后端原生检查](scene_switching_validation/native_validation.txt)、[纯 GL 检查](scene_switching_validation/pure_gl_validation.txt)、[逐项数据](scene_switching_validation/switching.csv)、[checks.json](scene_switching_validation/checks.json)。
- [provenance.json](scene_switching_validation/provenance.json)：源码/二进制/八个输入 PLY 的 SHA256、基线提交、构建状态和完整命令退出码。小黄鸡原 PLY 哈希与上一阶段一致。源数据未写回。
- `F:/3DGS/repro_work/scene_switching/` 保存 configure/build 日志、未经缩放 PPM、显存原始采样、测试件/helper/Win32 hook、脚本与文档备份；本仓库只保存轻量 PNG/CSV/JSON/TXT。没有原 PLY、工具、数据库、build/out 或 imgui.ini 进入 Git。

限制：CPU 加载同步，尚无后台流式导入；默认 ImGui 字体不覆盖完整 CJK，但中文路径 I/O/原生对话框/窗口标题已验证。GPU 上传失败沿用已有 CUDA 错误提示/GL 回退，不用双场景驻留做 GPU 回滚。旧 SURFEL、模型旋转、非默认坐标模式和 SH 坐标基转换缺口仍保留，后端 PSNR 不等于官方训练 GT 指标。
