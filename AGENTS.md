# AGENTS.md — LiteViz-GS Engineering Playbook

This file provides concise, authoritative context for AI coding assistants working on `liteviz-gs`.

## 1. Project Summary

- **What**: Lightweight C++17 desktop viewer for 3D Gaussian Splatting (`.ply`) with **dual live-switchable backends**:
  1. **OpenGL 4.3 Hardware Instanced Backend** (`SSBO` + `glDrawArraysInstanced` + `tbb::parallel_sort`, cross-platform fallback)
  2. **CUDA 11.8 Tile-Based Software Rasterizer Backend** (forward-only official SIGGRAPH 2023 `CudaRasterizer::Rasterizer::forward` + CUDA–OpenGL PBO interop with pinned-host staging fallback)
- **Deep Docs**:
  - Architecture, SSBO layout, CUDA bridge & coordinate math: [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)
  - Audited bugs & tech debt backlog: [docs/KNOWN_ISSUES.md](./docs/KNOWN_ISSUES.md)
  - Dual-backend build & benchmark validation: [docs/CUDA_BACKEND_VALIDATION.md](./docs/CUDA_BACKEND_VALIDATION.md)
  - Official training & closed-loop validation: [docs/TRAINING_REPRO_VALIDATION.md](./docs/TRAINING_REPRO_VALIDATION.md)
  - Phone video reconstruction, SfM/Z-up, training & native validation: [docs/VIDEO_TO_3DGS_VALIDATION.md](./docs/VIDEO_TO_3DGS_VALIDATION.md)
  - Task specifications: [CUDA](./docs/TASK_CUDA_BACKEND.md), [training](./docs/TASK_TRAINING_REPRO.md), [phone video](./docs/TASK_VIDEO_TO_3DGS.md)
  - User & build guide: [README.md](./README.md)

## 2. Repository Map & Search Scope

**Author-owned code (search & edit here):**
- `app/main.cpp` — Entrypoint, CLI argument handling (`--scenes`, multi-file UTF-8 CLI, existing benchmark/filter presets and `--verify-switching`), portable resource root detection, launches `LiteViewer`
- `liteviz/dataloader.h` — `GaussianData`, dynamic standard SH-0..3 `tinyply` loader, Z-up→Y-up conversion, random downsampling, `tbb::parallel_sort`
- `liteviz/viewport.h` — `Viewport` & spherical orbit `CameraMotion`, view/projection matrices
- `liteviz/renderer.h` — `RenderConfig`, OpenGL `Renderer`, VAO/VBO/SSBO lifecycle, TBB depth sorting (`_indexDirty`), CPU frustum culling and cached crop/filter index intersection
- `liteviz/cuda_backend.h` — Plain C++ POD interface between `viewer` and `liteviz_cuda` static library
- `liteviz/cuda_renderer.{h,cpp}` — `CudaRenderer`, row-major upload, OpenGL→3DGS camera bridge (`F = diag(1,-1,-1,1)`), CUDA–GL PBO interop + pinned-host fallback
- `liteviz/cuda_interop_kernels.cu` — Planar `[3, H, W]` float → Y-flipped `uchar4` RGBA8 conversion and finite masked-means filter kernels
- `liteviz/viewer.h` — `LiteViewer`, GLFW 4.3 Core window/callbacks, Dear ImGui dual-backend panel, runtime resampling & benchmark runner
- `liteviz/scenes.h` — ViewerOptions, shared finite numeric validation, scene entries and UTF-8 section-config parser
- `liteviz/file_dialog.h` — Win32 UTF-16 PLY dialog, NOCHANGEDIR, standard hook for deterministic native tests
- `liteviz/scene_validation.h` — Explicit --verify-switching native integration checks
- `demo_scenes.example.cfg` — Relative placeholder playlist, no machine paths
- `liteviz/filter.h` — Shared filter config, CPU/CUDA inclusive predicate adapter, full-scene median/quantile auto-ranging
- `liteviz/bounds_renderer.h` — Lazy state-isolated GL_LINES bounds overlay for both backends
- `liteviz/shaders/draw_bounds.{vert,frag}` — GLSL 430 bounds clip transform and cyan line color
- `liteviz/shader.h` — GLSL compile/link wrapper and uniform cache
- `liteviz/resources.h` — Portable shader/font path resolution (`<exe_dir>/liteviz/...` → `./liteviz/...` → `RESOURCE_DIR`)
- `liteviz/utils.h` — `Timer`
- `liteviz/shaders/draw_splat.{vert,frag}` — GLSL 430 EWA splatting & SH evaluation shaders
- `liteviz/shaders/draw_quad.{vert,frag}` — Fullscreen quad blit shaders for CUDA output texture
- `CMakeLists.txt`, `CMakePresets.json`, `cmake/**`
- `docs/*.md`

**Vendored upstream (read-only unless fixing build compatibility):**
- `third_party/diff-gaussian-rasterization/` — Forward-only official Inria CUDA rasterizer (`forward.cu`, `rasterizer_impl.cu`, LICENSE preserved)

**DO NOT search or edit (ignored / vendored / artifacts):**
- `build/`, `out/` — Generated VS2019 build output, portable packages, and local CUDA/VS integration helpers
- `glad/`, `glfw-src/`, `imgui-src/`, `tinyply/`, `zip/`, `eigen-3.4.0.tar.gz` — Local offline third-party sources/archives
- `../Data/`, `../datasets/`, `../video/`, `../tools/`, `../gaussian-splatting/`, `../_archive/`

## 3. Build & Run Commands (Windows PowerShell)

Visual Studio 2019, CUDA 11.8 (`sm_86`, Driver 522.06 — **do not use CUDA 12.x**), and vcpkg are wired via gitignored `CMakeUserPresets.json` (template in `CMakeUserPresets.json.example`).

```powershell
# Configure with CUDA Tile-based backend (from liteviz-gs/)
cmake --preset vcpkg-local

# Build Release (strongly preferred for performance benchmarks)
cmake --build --preset vcpkg-local-release

# Pure OpenGL fallback build (no CUDA dependency)
cmake --preset vcpkg-local -B out/opengl-release -DLITEVIZ_ENABLE_CUDA=OFF
cmake --build out/opengl-release --config Release --target viewer

# Run interactive viewer or automated dual-backend benchmark
.\build\Release\viewer.exe F:\3DGS\Data\Stitch.ply
.\build\Release\viewer.exe F:\3DGS\Data\Stitch.ply --benchmark out\bench_stitch
```

## 4. Critical Invariants (Must Not Break)

1. **SSBO Float Layout Contract**:
   `GaussianData::flat()` (`liteviz/dataloader.h`) packs each splat as `[xyz(3), rot_wxyz(4), scale_exp(3), opacity_sigmoid(1), sh(max_sh_dim)]`.
   `liteviz/shaders/draw_splat.vert` hardcodes offsets `P_INDEX=0`, `R_INDEX=3`, `S_INDEX=7`, `O_INDEX=10`, `C_INDEX=11` and `splat_dim = 11 + max_sh_dim`. **Never change one side without updating the other.**
2. **CUDA Row-Major & Coordinate Bridge Contract**:
   `GaussianData` matrices are Eigen column-major; `CudaRenderer` must always pack row-major contiguous buffers before `cudaMemcpy`. Camera matrices bridge OpenGL (`+Y` up, `-Z` forward) to 3DGS (`+Y` down, `+Z` forward) via `F = diag(1, -1, -1, 1)` plus `+Z`-forward projection and Y-flip on RGBA8 blit.
3. **Strict Uniform Lookup (`exit(1)` on miss)**:
   `Shader::uniform()` (`liteviz/shader.h`) immediately calls `exit(1)` if `glGetUniformLocation` returns `-1`—including if GLSL optimized out an unused uniform.
4. **Coordinate System & Blend Order**:
   - `load_ply()` converts Z-up PLY → OpenGL right-handed Y-up (`CONVERSION_MODE == 1`: `(x, y, z) -> (x, z, -y)` + `-90°` X-axis quaternion rotation).
   - OpenGL backend sorts ascending by `viewmat.row(2).head<3>().dot(pos)` for back-to-front `GL_SRC_ALPHA / GL_ONE_MINUS_SRC_ALPHA`.
5. **NVCC / MSVC Flag Isolation**:
   Keep `.cu` sources in the dedicated `liteviz_cuda` static library and scope MSVC `/FI"windows.h"` strictly to C++ (`$<$<COMPILE_LANGUAGE:CXX>:/FI"windows.h">`).
6. **Portable Resource Resolution**:
   Shaders and `JetBrainsMono-Regular.ttf` are resolved via `liteviz/resources.h` (`<exe_dir>/liteviz/...` → `./liteviz/...` → `RESOURCE_DIR`). Do not break relative lookup.

## 5. Engineering Guidelines

- **No Hardcoded Machine Paths**: Never put absolute paths (like `F:/3DGS/...`) into tracked source, CMake, or `CMakePresets.json`. Keep machine-specific paths strictly in gitignored `CMakeUserPresets.json`.
- **Keep Pure-OpenGL Build Green**: Any changes to `viewer.h` or `CMakeLists.txt` must compile with both `-DLITEVIZ_ENABLE_CUDA=ON` and `-DLITEVIZ_ENABLE_CUDA=OFF`.
- **Keep Git Clean**: Never commit `build/`, `out/`, `.vs/`, `*.ply`, `imgui.ini`, `CMakeUserPresets.json`, or third-party archives/sources.
- **Keep Docs in Sync**: When adding directories, datasets, render modes, or controls, update `../README.md`, `../AGENTS.md`, `README.md`, `docs/ARCHITECTURE.md`, and `docs/KNOWN_ISSUES.md`.

<!-- video-to-3dgs-validation -->
## 6. Verified Real-Video Workflow

- [VIDEO_TO_3DGS_VALIDATION.md](docs/VIDEO_TO_3DGS_VALIDATION.md) records the completed custom_video pipeline and exact Demo command; `docs/video_repro/` holds only lightweight PNG/CSV/JSON evidence.
- External workspace layout is authoritative in [../AGENTS.md](../AGENTS.md). Input video, CPU COLMAP/FFmpeg tools, raw frames, SfM databases, training models and benchmark PPMs remain outside this repository.
- Scripts and raw alignment proofs: `../repro_work/video_to_3dgs/`; final dataset `../datasets/custom_video/`, including `sparse/0_raw` and Z-up `sparse/0`; train `../gaussian-splatting/output/custom_video`; native results `../gaussian-splatting/output/viewer/custom_video_{7000,30000}`.
- For this real-video dataset preserve black default background, `--eval --data_device cpu -r 1`, CUDA11.8/cu118, single shared camera and pre-training rigid Z-up alignment. Do not rerun alignment over aligned files or upgrade the venv.
- Geometry and dual-backend parity checks are separate from official held-out GT quality. Current Z-up→Y-up loader does not rotate SH coefficients; do not claim physically exact SH basis equivalence with the training renderer.
- The whole-scene benchmark camera includes background and makes the toy small. Supplemental closeup uses the original full PLY and an external `repro_work/video_to_3dgs/closeup.cpp` harness (access-only viewer header copy, same render implementations/static library). Keep its fixed-camera images separate from original viewer.exe benchmark timing. That historical video task did not change viewer sources; the crop/filter task below adds a production `--camera` preset and supersedes the need for a separate closeup harness.

<!-- crop-filter-validation -->
## 7. Spatial Crop & Floater Filter Contract

- [CROP_FILTER_VALIDATION.md](docs/CROP_FILTER_VALIDATION.md) and [TASK_CROP_AND_FILTER.md](docs/TASK_CROP_AND_FILTER.md) document Phase 1–5 and native evidence; lightweight assets are in `docs/crop_validation/`, raw helpers/logs in `../repro_work/crop_filter/`.
- `SceneFilterConfig` is the single viewer state. Use activated scale/opacity and **Y-up** positions. Keep iff all enabled inclusive Sphere/AABB/scale/opacity tests pass. CPU and device use the shared POD predicate in `cuda_backend.h`; explicit rounded multiply/add avoids FMA boundary drift without changing official rasterizer compiler flags.
- Full-data per-axis median, distance R50/R95 and activated-scale q99/absolute max are computed once on load. All flags default OFF; Reset Filter restores those scene defaults. Preserve settings on resample/backend switch.
- Never rewrite GL splat SSBO or CUDA raw means on a slider drag. GL rebuilds only active indices when filter parameters change, composed with an independent Cull Once result. Zero indices skip upload/draw. CUDA allocates reusable filteredMeans lazily, then hides rejected centers at `camera - 10 * forward3dgs`, where forward is column-major view row 2 (`[2,6,10]`); never use NaNs.
- All OFF uses the original sort initialization and raw CUDA pointer, with no new GPU work or bounds allocation. Existing non-stable equal-depth TBB ordering is preserved for compatibility; reset may differ by a few 8-bit channels from a separately warmed render.
- Bounds: 12 Box edges or three 64-segment circles, drawn after core rendering/before ImGui. Restore program/VAO/blend/depth/line state. Existing CMake directory copy deploys the new shaders to both builds. Ordinary benchmark parity excludes bounds; `--benchmark-bounds` opts in.
- `--crop-sphere`, `--crop-box`, `--max-scale`, `--min-opacity`, `--no-bounds`, `--sample-ratio` are additive CLI options. `--camera tx,ty,tz,distance,yaw,pitch` freezes closeups; `--verify-filters` requires `--benchmark` and adds native empty/reset/frustum/180-frame UI+wireframe checks. Keep the old CLI valid.
- Visible Primitives reports GL filter∩manual-frustum indices; CUDA reports predicate-kept points before its automatic view/tile culling. It is not the number of pixel-contributing Gaussians. Center-based crop can retain Gaussian tails and a small table patch; it is not semantic segmentation.

<!-- scene-switching-validation -->
## 8. Runtime Scene Switching Contract

- See [TASK_SCENE_SWITCHING.md](docs/TASK_SCENE_SWITCHING.md) and [SCENE_SWITCHING_VALIDATION.md](docs/SCENE_SWITCHING_VALIDATION.md). Only lightweight evidence enters `docs/scene_switching_validation/`; local nine-scene config is `../repro_work/demo_scenes.cfg`, raw checks/helpers in `../repro_work/scene_switching/`.
- `scenes.h` owns ViewerOptions and numeric rules, reused by CLI and cfg. Windows wmain converts UTF-16 arguments to UTF-8; all filesystem inputs use u8path/path streams. Cfg paths resolve against its parent, not CWD. Preserve distinct same-PLY presets; dedup canonical paths only for ad-hoc entries.
- `load_ply` inspects vertex float32 properties before requests, detects contiguous f_rest thresholds 9/24/45, clamps degree to 0..3, preserves source channel-block stride under degree caps, and rejects missing/invalid base attributes, empty/truncated/non-finite data. Do not regress the original SH-3 buffer layout or coordinate math.
- All callbacks/buttons only queue. Process requests between frames; parse CPU data and statistics before touching current owners. After successful parsing, synchronize, destroy CUDA and GL scene resources before creating either replacement; invalid inputs retain the current scene/camera/filter/SSBO/rendered pixels. No two-scene GPU rollback copies.
- Reapply target defaults/options, retain current sampling when absent, preserve backend/VSync/FoV/Scale/requested mode. Keep Camera overrides explicit preset camera; otherwise use preset camera or median/R95. Keep legacy single-file startup and benchmark framing unchanged. SH modes above actual degree receive a UI hint and effective band cap.
- Dialog runs outside the ImGui frame with FILEMUSTEXIST/PATHMUSTEXIST/NOCHANGEDIR and UTF-16 file buffer; comdlg32 is WIN32-only in both builds. No GL/CUDA work in GLFW drop/key callbacks. Key shortcuts are press-only and honor WantCaptureKeyboard.
- `--verify-switching` with --benchmark expects the nine-scene classroom order; its native checks cover all scenes, direct large transitions, exact saved camera/nondefault settings, callback errors/UTF-8 multi-drop/dedup. The external CPU helper exercises degree caps/parser failures and the actual native picker with a standard Win32 hook, without mocking the dialog result.
