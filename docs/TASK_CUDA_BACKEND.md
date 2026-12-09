# Task Spec: Integrate Official 3DGS CUDA Tile-Based Rasterizer Backend (Route 1)

> **Target Executor**: Codex / AI Coding Agent  
> **Repository**: `liteviz-gs/` (read `liteviz-gs/AGENTS.md`, `docs/ARCHITECTURE.md`, and `docs/KNOWN_ISSUES.md` first)  
> **Goal**: Upgrade `liteviz-gs` into a **dual-backend 3DGS viewer** that supports live runtime switching between:
> 1. **OpenGL 4.3 Hardware Instanced Backend** (existing SSBO + Quad splatting pipeline, cross-platform fallback)
> 2. **CUDA Tile-Based Software Rasterizer Backend** (original SIGGRAPH 2023 3DGS `CudaRasterizer::Rasterizer::forward` with `16×16` Tile Shared Memory, CUB GPU Radix Sort, and Front-to-Back Early Termination, displayed via CUDA–OpenGL interop)
>
> Plus fix high-priority live-demo usability issues so both backends can be benchmarked side-by-side on the exact same camera and `.ply` scene.

---

## 1. Host Environment & Hard Constraints

- **OS / Toolchain**: Windows + Visual Studio 2019 (`Visual Studio 16 2019`, MSVC C++17) + CMake 3.22+ + vcpkg (configured via gitignored `CMakeUserPresets.json`).
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (**4 GB VRAM**, Compute Capability **`sm_86`**).
- **Driver / CUDA Hard Constraint (CRITICAL)**:
  - Installed NVIDIA Driver is **`522.06`**, which supports **at most CUDA 11.8** and **CANNOT run CUDA 12.x binaries**.
  - Local machine has **CUDA 11.8** at `F:\cuda_in` (`CUDA_PATH=F:\cuda_in`, `CUDA_PATH_V11_8=F:\cuda_in`) and also CUDA 12.3 (`CUDA_PATH_V12_3=F:\cuda12.3`).
  - **DO NOT** hardcode `F:\cuda_in` into tracked `CMakeLists.txt` or `CMakePresets.json`. Keep any machine-specific `CMAKE_CUDA_COMPILER` / `CUDAToolkit_ROOT` strictly inside gitignored `CMakeUserPresets.json` (or rely on `ENV{CUDA_PATH}` which already points to CUDA 11.8) and verify at configure time that CUDA 11.8 is selected!
- **Git & Hygiene Rules** (from `AGENTS.md`):
  - Never hardcode absolute paths in tracked files.
  - Never commit `build/`, `.vs/`, `*.ply`, `imgui.ini`, `CMakeUserPresets.json`.
  - Keep pure-OpenGL builds working when `-DLITEVIZ_ENABLE_CUDA=OFF` (or when CUDA is unavailable).

---

## 2. Architecture Overview

```text
                        LiteViewer (GLFW + ImGui + Viewport)
                                       │
                    Backend Toggle: [OpenGL | CUDA Tile-Based]
                     ┌─────────────────┴──────────────────┐
                     ▼                                    ▼
         OpenGL Backend (existing)              CUDA Backend (new)
       liteviz/renderer.h (Renderer)        liteviz/cuda_renderer.h + .cpp
       - SSBO + glDrawArraysInstanced       - Static lib: liteviz_cuda
       - CPU TBB parallel_sort              - Official CudaRasterizer::forward
       - Back-to-Front Alpha Blending       - CUB GPU Radix Sort + 16x16 Tiles
       - Cross-platform fallback            - Front-to-Back Early Termination
                                            - CUDA-OpenGL Interop -> Fullscreen Quad
```

### Key Design Decisions
1. **Separate Static Library for CUDA (`liteviz_cuda`)**:
   - `CMakeLists.txt` currently passes `/FI"windows.h"` to `viewer` (`MSVC`). Passing `/FI"windows.h"` to `nvcc` breaks CUDA compilation.
   - Put all `.cu` files (and thin C++ wrapper `.cpp`) into a separate static library target `liteviz_cuda` so `viewer`'s MSVC-only flags never leak into `nvcc`, and scope `/FI"windows.h"` with `$<$<COMPILE_LANGUAGE:CXX>:/FI"windows.h">`.
2. **No PyTorch Dependency**:
   - Only vendor/use the pure C++/CUDA core from `graphdeco-inria/diff-gaussian-rasterization`:
     - `cuda_rasterizer/config.h`
     - `cuda_rasterizer/auxiliary.h`
     - `cuda_rasterizer/rasterizer.h`
     - `cuda_rasterizer/rasterizer_impl.h`
     - `cuda_rasterizer/rasterizer_impl.cu`
     - `cuda_rasterizer/forward.h`
     - `cuda_rasterizer/forward.cu`
   - **Omit** `backward.h`, `backward.cu`, `rasterize_points.cu`, `ext.cpp`, and all `<torch/extension.h>` includes (forward-only inference).
   - Remove the `backward` call/declaration if needed so `liteviz_cuda` compiles cleanly with zero PyTorch headers.
   - `cuda_rasterizer` depends on header-only **GLM** (`<glm/glm.hpp>`) and **CUB** (bundled inside CUDA 11.8 Toolkit at `include/cub/`). Add GLM via vcpkg (`find_package(glm CONFIG QUIET)`) or lightweight FetchContent fallback (or vendored header-only `glm/`).
3. **Zero ODR Violation**:
   - Do not include `viewer.h` or `dataloader.h` from multiple `.cpp` files without first making `LiteViewer::viewer` (`inline static`) and `sort(...)` (`inline`) ODR-safe (see `AGENTS.md` Invariant #4).
   - Keep `liteviz_cuda`'s public header (`liteviz/cuda_backend.h`) plain C++ / POD types (raw `const float*` pointers, `int` dimensions, `float[16]` matrices) with zero Eigen/GLFW/ImGui dependencies in `.cu` files.

---

## 3. Step-by-Step Implementation Plan

### Phase 1: Vendor Forward-Only `cuda_rasterizer` & Wire CMake
1. Create directory `third_party/diff-gaussian-rasterization/cuda_rasterizer/` (or `liteviz/cuda_rasterizer/`) containing the forward-only files from `graphdeco-inria/diff-gaussian-rasterization` (preserve original LICENSE notice).
   - Ensure `rasterizer_impl.cu` does not reference `BACKWARD::*` (stub or `#ifndef LITEVIZ_FORWARD_ONLY` guard around `Rasterizer::backward`).
2. Update `CMakeLists.txt`:
   - Add option: `option(LITEVIZ_ENABLE_CUDA "Enable official 3DGS CUDA Tile-based rasterizer backend" ON)`
   - When `LITEVIZ_ENABLE_CUDA` is ON:
     - `enable_language(CUDA)` and `find_package(CUDAToolkit REQUIRED)`
     - Default `CMAKE_CUDA_ARCHITECTURES` to `86` (or `75;86`) if unset.
     - Build `liteviz_cuda` static library with `forward.cu`, `rasterizer_impl.cu`, and `liteviz/cuda_interop_kernels.cu` (planar-to-RGBA conversion kernel).
     - Set `CUDA_STANDARD 17`, `CUDA_SEPARABLE_COMPILATION OFF`, `--expt-relaxed-constexpr` if needed for GLM + MSVC/NVCC.
     - Link `viewer` with `liteviz_cuda` and `CUDA::cudart`, and define `LITEVIZ_HAS_CUDA=1`.
   - Scope MSVC `/FI"windows.h"` strictly to C++ (`$<$<COMPILE_LANGUAGE:CXX>:/FI"windows.h">`).
3. Update `CMakePresets.json` & `CMakeUserPresets.json.example` (do not put absolute paths in tracked files):
   - Keep `vcpkg-env` working with CUDA enabled and document optional `-DLITEVIZ_ENABLE_CUDA=OFF`.
   - Ensure local gitignored `CMakeUserPresets.json` uses CUDA 11.8 (`$env{CUDA_PATH}` -> `F:/cuda_in`, NOT `F:/cuda12.3`).

### Phase 2: Implement CUDA Backend (`CudaRenderer`) + CUDA–OpenGL Interop
Create `liteviz/cuda_renderer.h` (and `.cpp` / `.cu` helper):

1. **Upload Gaussian Data (CRITICAL Row-Major Conversion)**:
   - `GaussianData` stores Eigen **column-major** matrices (`xyz(N,3)`, `rot(N,4)`, `scale(N,3)`, `opacity(N,1)`, `sh(N, 3*16)`).
   - **NEVER** pass `data.xyz.data()` directly to `cudaMemcpy`!
   - Pack into contiguous **row-major** buffers before uploading to device memory:
     - `d_means3D`: `[N, 3]` floats
     - `d_rotations`: `[N, 4]` floats (`w, x, y, z` — verify matches `computeCov3D` in `forward.cu`: yes, official 3DGS uses `(r, x, y, z)` = `(w, x, y, z)`)
     - `d_scales`: `[N, 3]` floats (already `exp()`-activated in `load_ply`)
     - `d_opacities`: `[N, 1]` floats (already `sigmoid()`-activated in `load_ply`)
     - `d_shs`: `[N, 16, 3]` floats (row-major `[f_dc_rgb, f_rest_0_rgb, ...]`, matching `GaussianData::sh` row layout)
   - Allocate reusable `std::function<char*(size_t)>` workspace allocators for `geomBuffer`, `binningBuffer`, and `imgBuffer` (cache device buffers and only reallocate when `size > capacity` — **do NOT `cudaMalloc`/`cudaFree` every frame!**).
2. **Coordinate System & Projection Matrix Bridge (CRITICAL Math Alignment)**:
   - `liteviz-gs` `Viewport` uses standard **OpenGL Right-Handed Camera Space** (`+X` right, `+Y` up, `-Z` forward).
   - Official `CudaRasterizer::Rasterizer::forward` expects **COLMAP/3DGS Camera Space** (`+X` right, `+Y` down, `+Z` forward, frustum check `p_view.z <= 0.2f`).
   - Convert cleanly using the pure 180° X-axis rotation $F = \mathrm{diag}(1, -1, -1, 1)$ ($\det(F) = +1$, preserves right-handedness):
     - `view_3dgs = F * viewport.getViewMatrix()`
     - Construct 3DGS `+Z`-forward projection matrix `proj_3dgs` from `viewport.fov`, `aspect = W / H`, `zNear`, `zFar`:
       - `tan_fovy = tan(fov_rad * 0.5f)`, `tan_fovx = tan_fovy * aspect`
       - `proj_3dgs(0, 0) = 1.0f / tan_fovx`
       - `proj_3dgs(1, 1) = 1.0f / tan_fovy`
       - `proj_3dgs(2, 2) = zFar / (zFar - zNear)`
       - `proj_3dgs(2, 3) = -(zFar * zNear) / (zFar - zNear)`
       - `proj_3dgs(3, 2) = 1.0f` (note `+1.0f`, NOT `-1.0f`)
     - `full_proj_3dgs = proj_3dgs * view_3dgs`
   - Eigen matrices are **column-major**, which matches `transformPoint4x4` in `cuda_rasterizer/auxiliary.h` (`matrix[0], matrix[4], matrix[8], matrix[12]`). Pass `view_3dgs.data()` and `full_proj_3dgs.data()` directly.
   - `cam_pos` is world-space `viewport.camera.getPosition()` (unchanged, since world space is identical for both backends!).
   - Pass `tan_fovx` and `tan_fovy` matching `viewport.getTanXY()`.
3. **Output Image Presentation via CUDA–OpenGL Interop**:
   - `CudaRasterizer::Rasterizer::forward` writes `d_out_color` in **planar `[3, H, W]`** float layout (origin top-left).
   - Handle window resize cleanly (reallocate `d_out_color`, PBO/texture when `frameBufferSize` changes; skip rendering when `W == 0 || H == 0`).
   - Run a small CUDA kernel (`planarFloatToRGBA8`) to convert planar `[3, H, W]` float `[0, 1]` -> interleaved `uchar4` RGBA8 into a **CUDA-registered OpenGL PBO (`GL_PIXEL_UNPACK_BUFFER`)**, flipping Y (`y_gl = H - 1 - y_cuda`) so OpenGL bottom-left texture orientation matches upright screen coordinates.
   - Unmap PBO, `glTexSubImage2D` into a `GL_TEXTURE_2D` (zero CPU readback!), and draw a fullscreen triangle/quad with a tiny blit shader (`draw_quad.{vert,frag}`), then let ImGui render on top as usual.
   - **Safety Fallback**: If `cudaGraphicsGLRegisterBuffer` fails on hybrid Optimus laptops (e.g. OpenGL context on Intel iGPU while CUDA runs on RTX 3050), automatically fall back to a pinned-host staging transfer (`cudaMemcpyAsync` -> `glTexSubImage2D`) and log a clear message instead of crashing!
4. **Feature Parity with `RenderConfig`**:
   - Support `COLOR_SH_0`, `COLOR_SH_1`, `COLOR_SH_2`, `COLOR_SH_3` via `sh_degree = 0..3`.
   - Support `scale_modifier` directly via `CudaRasterizer::forward`'s `scale_modifier` parameter.
   - Support background color (`d_bg_color` matching `LiteViewer::clearColor`).
   - For OpenGL-only debug modes (`DEPTH`, `GAUSS_BALL`), either implement or clearly indicate in UI when CUDA mode is active (e.g., show tooltip / keep SH-0..3 active).
   - Expose per-frame **GPU/wall render time (ms)** so ImGui displays both `FPS` and `Render Time (ms)` cleanly for live benchmarking!

### Phase 3: Polish `LiteViewer` & Fix High-Priority Demo Issues (from `docs/KNOWN_ISSUES.md`)
Keep these clean, minimal, and strictly scoped:
1. **Backend Switcher UI in `LiteViewer::configuration()`**:
   - Add radio buttons / combo: `Render Backend: [OpenGL (Instanced) | CUDA (Tile-Based)]` (disabled with note if built without CUDA).
   - Switching backend preserves current camera pose, FoV, Scale, Sampling Ratio, and SH degree — enabling instant A/B visual and FPS comparison!
   - When `Resample` is clicked, rebuild/update whichever backend(s) are active (and respect 4 GB VRAM budget by releasing old buffers cleanly before reallocating).
2. **Fix OpenGL Backend Performance Bottleneck (`KNOWN_ISSUES.md #1`)**:
   - In `liteviz/renderer.h`, replace single-threaded `std::sort` in `sortOnce()` and `render()` with `tbb::parallel_sort`.
   - Add `_indexDirty` flag so `glBufferSubData` is called **at most once** when `_index` actually changes (not twice when sorting and not every frame when `depth_sort == false`).
   - Fix `draw_splat.vert` `max_sh_dim` threshold checks (`>= 12`, `>= 27`, `>= 48` instead of `>= 4`, `>= 9`, `>= 16`; see `KNOWN_ISSUES.md #4`).
3. **Fix Live Demo UX Bugs (`KNOWN_ISSUES.md #2, #3, #5, #6, #12`)**:
   - `viewer.h`: GLAD init failure `return false;` (was `return -1;`).
   - `viewer.h`: Use `ImGui::GetIO().WantCaptureMouse` to block camera orbit/pan/zoom when interacting with UI.
   - `renderer.h` & `viewport.h`: Unify default `fov = 60.0f` (was `10.0f` / `90.0f`).
   - `viewer.h`: Adjust ImGui font size (`17.0f`) and panel width (`~380px`, auto-height) so the panel doesn't cover half the viewport.
   - `viewer.h`: Request OpenGL `4.3 Core` context (`MAJOR=4, MINOR=3`) and properly destroy renderer, ImGui, and `glfwTerminate()` on exit.
   - `viewer.h` & `app/main.cpp`: Resolve shader/font paths with runtime fallback (`<exe_dir>/liteviz/...` -> `./liteviz/...` -> `RESOURCE_DIR`) so the built `Release` folder can be copied portably to another PC.

### Phase 4: Update Documentation
Update `README.md`, `docs/ARCHITECTURE.md`, and `docs/KNOWN_ISSUES.md` in the same PR/commit to document:
- Dual-backend architecture (`OpenGL` vs `CUDA Tile-Based`)
- Build instructions with and without CUDA (`-DLITEVIZ_ENABLE_CUDA=ON/OFF`)
- Resolved issues checked off in `KNOWN_ISSUES.md`

---

## 4. Verification & Acceptance Criteria

Codex MUST run and verify all of the following before marking the task complete:

1. **Configure & Build (Release + CUDA 11.8)**:
   ```powershell
   cmake --preset vcpkg-local
   cmake --build --preset vcpkg-local-release
   ```
   - Zero compilation or linker errors.
   - Verify CMake picked **CUDA 11.8** (NOT 12.3) and `sm_86`.
2. **Pure-OpenGL Fallback Build Check**:
   - Confirm `-DLITEVIZ_ENABLE_CUDA=OFF` configures and compiles cleanly without requiring CUDA.
3. **Runtime Smoke Test & Visual Parity** (use lightweight test PLY `F:\3DGS\Data\Stitch.ply` or `F:\3DGS\Data\te.ply`):
   - Launch `.\build\Release\viewer.exe F:\3DGS\Data\Stitch.ply`.
   - Confirm both `OpenGL (Instanced)` and `CUDA (Tile-Based)` backends render **upright, aligned, identical framing** from the exact same camera angle (no upside-down flip, no horizontal mirror, no missing splats, no crash on window resize or `Resample`).
   - Confirm `SH-0 ~ SH-3`, `Scale`, `FoV`, and `Sampling Ratio = 1.0` work on both backends.
4. **Side-by-Side Benchmark Record**:
   - Record FPS & frame time (ms) at `Sampling Ratio = 1.0` (with `VSync = OFF`, `Depth Sort = ON` for OpenGL) comparing:
     - OpenGL Hardware Instanced (TBB sorted)
     - CUDA Tile-Based (official 3DGS forward rasterizer)
   - Report the measured numbers in the final summary (these will go directly into the course presentation).
5. **Git Hygiene Check**:
   - `git status` shows no untracked build artifacts, `.ply` files, `imgui.ini`, or machine-specific paths in tracked files.
