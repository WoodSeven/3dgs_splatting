# Task Spec: Real-Time 3D Spatial Crop & Floater Filter in `liteviz-gs` (Dual-Backend)

> **Target Executor**: Codex / AI Coding Agent  
> **Repository**: `F:\3DGS\liteviz-gs` (read `F:\3DGS\AGENTS.md`, `liteviz-gs/AGENTS.md`, and `docs/ARCHITECTURE.md` first)  
> **Goal**: Add **real-time interactive 3D Spatial Cropping (Sphere / AABB Box) and Floater Filtering (`Max Splat Scale`, `Min Opacity`)** to `liteviz-gs`, working identically across **both OpenGL (Instanced) and CUDA (Tile-Based)** backends with smooth 60+ FPS slider interaction, wireframe bounds preview, and zero modification to upstream `third_party/diff-gaussian-rasterization/`.
>
> **Primary Use Case**: Interactively isolate the foreground yellow chick figurine in `F:\3DGS\gaussian-splatting\output\custom_video\point_cloud\iteration_30000\point_cloud.ply` by stripping surrounding background splats and translucent white-mist floaters live on stage (without modifying the original `.ply`).

---

## 1. Host Environment & Guardrails

- **Toolchain**: Windows + Visual Studio 2019 (`vcpkg-local` / `vcpkg-local-release`) + **CUDA 11.8** (`sm_86`, Driver `522.06` — never CUDA 12.x).
- **Pure-OpenGL Compatibility**: Must continue compiling and passing cleanly with `-DLITEVIZ_ENABLE_CUDA=OFF`.
- **Zero Upstream Modification**: Do **NOT** modify `third_party/diff-gaussian-rasterization/cuda_rasterizer/*`.
- **Zero Regression When Disabled**: When all crop/filter toggles are OFF, both OpenGL and CUDA backends must produce identical output and zero extra per-frame overhead compared to `v0.4-video-to-3dgs`.
- **Git & Hygiene**: Keep `liteviz-gs/` clean (no `.ply`, `.mp4`, `build/`, `out/`, `imgui.ini`, or hardcoded machine paths in tracked files). Preserve all existing invariants in `liteviz-gs/AGENTS.md` (SSBO layout, `Shader::uniform()` strict lookup, NVCC/MSVC flag isolation, portable resource lookup).

---

## 2. Architecture & Filter Contract

### 2.1 Shared Filter Configuration (`liteviz/filter.h`)
Define a clean, header-only filter config struct (plus helper predicate) used as the single source of truth:

```cpp
enum class CropShape : int {
    Sphere = 0,
    Box = 1,
};

struct SceneFilterConfig {
    bool cropEnabled = false;
    CropShape cropShape = CropShape::Sphere;
    Eigen::Vector3f cropCenter = Eigen::Vector3f::Zero();
    float cropRadius = 1.0f;
    Eigen::Vector3f cropHalfExtents = Eigen::Vector3f::Ones();
    bool showBounds = true;

    bool scaleFilterEnabled = false;
    float maxSplatScale = 1.0f;      // Keep splat iff max(sx, sy, sz) <= maxSplatScale

    bool opacityFilterEnabled = false;
    float minOpacity = 0.0f;         // Keep splat iff opacity >= minOpacity

    bool anyActive() const {
        return cropEnabled || scaleFilterEnabled || opacityFilterEnabled;
    }
    bool operator==(const SceneFilterConfig& o) const;
    bool operator!=(const SceneFilterConfig& o) const;
};
```

**Exact Unified Keep Predicate** (must be mathematically identical in OpenGL and CUDA):
Given splat world position `p = (x, y, z)` (in `GaussianData` Y-up viewer world space), activated scale `s = (sx, sy, sz)`, and activated opacity `a`:
1. If `cropEnabled`:
   - `Sphere`: `(p - cropCenter).squaredNorm() <= cropRadius * cropRadius`
   - `Box` (AABB): `|p.x - cropCenter.x| <= hx && |p.y - cropCenter.y| <= hy && |p.z - cropCenter.z| <= hz`
2. If `scaleFilterEnabled`:
   - `std::max({s.x, s.y, s.z}) <= maxSplatScale`
3. If `opacityFilterEnabled`:
   - `a >= minOpacity`

*(Keep if all enabled conditions hold. Note: if a filter hides every single splat (`keptCount == 0`), both backends must render clean background without crashing or throwing!)*

### 2.2 Plain-C CUDA Bridge (`liteviz/cuda_backend.h`)
Extend `liteviz/cuda_backend.h` with a POD struct (no Eigen/GLFW/ImGui headers):
```cpp
struct CudaFilter {
    int cropEnabled;          // 0 or 1
    int cropShape;            // 0 = Sphere, 1 = Box
    float cropCenter[3];
    float cropRadius;
    float cropHalfExtents[3];
    int scaleFilterEnabled;   // 0 or 1
    float maxSplatScale;
    int opacityFilterEnabled; // 0 or 1
    float minOpacity;
};
```
Attach `CudaFilter filter;` to `CudaFrame` (or pass to `CudaRenderer::render`).

### 2.3 Auto-Ranging Defaults Per Loaded Scene
When a `.ply` is loaded in `LiteViewer` (in `initialize()` / first `applySampling()`):
- Compute robust scene statistics from `fullData` (using median / quantiles, NOT raw min/max which are skewed by distant floaters!):
  - `sceneMedian`: per-axis median `(x, y, z)` (robust center even when background floaters exist)
  - `sceneR95`: 95th percentile distance from `sceneMedian` (and `sceneR50` for tight initial crop radius)
  - `sceneMaxScale99`: 99th percentile of `max(sx, sy, sz)` (plus absolute max scale for slider range)
- Initialize defaults:
  - `cropCenter = sceneMedian`
  - `cropRadius = std::max(0.1f, sceneR50)` (slider range `0.02 * sceneR95` to `1.5 * sceneR95`, step fine enough for small tabletop objects)
  - `cropHalfExtents = Eigen::Vector3f::Constant(std::max(0.1f, sceneR50))` (per-axis sliders X / Y / Z)
  - `maxSplatScale = std::max(1e-3f, sceneMaxScale99)` (slider range `0.001f` to `max(sceneMaxScale99 * 2.0f, 0.5f)`, logarithmic or fine precision)
  - `minOpacity = 0.05f` (slider range `0.0f` to `0.95f`)
  - All `Enabled` flags start **`false`** by default (so default startup and existing `--benchmark` runs are 100% unchanged unless CLI filter flags are passed!).

---

## 3. Dual-Backend Implementation Details

### Phase 1: OpenGL Backend (`liteviz/renderer.h`)
- Keep `_ssbo_splat` immutable (zero SSBO reallocation when dragging sliders!).
- Maintain clear separation between:
  - `_fullIndices`: `[0 .. N-1]`
  - `_cullMask` / `_frustumIndices`: optional result of `Cull Once` (`bool _frustumActive`)
  - `_filterConfig`: cached `SceneFilterConfig`
- Add `size_t setFilter(const SceneFilterConfig& filter)` on `Renderer`:
  - Recomputes active `_index` cleanly whenever `filter != _filterConfig` (or after `cullOnce()` / `resetCulling()`), preserving frustum culling composition (`keep i iff passesFrustum(i) && passesFilter(i)`).
  - Marks `_indexDirty = true` and updates `_config.num_primitives = _index.size()`.
  - If `_index.empty()`, skip `glBufferSubData` and `glDrawArraysInstanced` cleanly (no GL error).
- Benefit: Cropped-out splats are excluded from **both** `tbb::parallel_sort` and `glDrawArraysInstanced`, so FPS increases in real time as the crop tightens!

### Phase 2: CUDA Backend (`liteviz/cuda_interop_kernels.cu` & `liteviz/cuda_renderer.cpp`)
- **Zero modification to `third_party/diff-gaussian-rasterization/`** and **zero NaN values**!
- In `CudaRenderer::Impl`:
  - Keep original `p.means` (`[N, 3]`) immutable.
  - Allocate a reusable `DeviceBuffer filteredMeans` (`[N, 3]`, ~3 MB for 250k points; allocated lazily only when filtering is used, respecting the 4 GB VRAM budget check).
- Add a lightweight CUDA kernel in `liteviz/cuda_interop_kernels.cu`:
  ```cpp
  void applyFilterToMeans(
      int count,
      const float* rawMeans,
      const float* scales,
      const float* opacities,
      const float* view3dgs,     // column-major 4x4 (row 2 = view[2], view[6], view[10])
      const float* cameraWorld,  // 3 floats
      const CudaFilter& filter,
      float* outMeans);
  ```
  - **Math guarantee (100% NaN-free culling via `in_frustum`)**:
    - Let `forward3dgs = (view3dgs[2], view3dgs[6], view3dgs[10])` (unit vector pointing along `+Z` of 3DGS camera).
    - Compute `hiddenPos = cameraWorld - 10.0f * forward3dgs`.
    - For each thread `i < count`:
      - Evaluate the exact same `Sphere / Box / maxSplatScale / minOpacity` predicate on `rawMeans[3*i..+2]`, `scales[3*i..+2]`, `opacities[i]`.
      - If kept: copy `rawMeans` → `outMeans`.
      - If filtered out: write `hiddenPos` → `outMeans`.
    - Why this works cleanly: in `auxiliary.h::in_frustum()`, `transformPoint4x3(hiddenPos, view3dgs).z == -10.0f <= 0.2f` for **every possible camera pose**, so `preprocessCUDA` immediately returns with `radii[i] = 0` and `tiles_touched[i] = 0` — zero tile binning, zero radix sort entries, zero fragment work, and zero NaN UB!
- In `CudaRenderer::render(const CudaFrame& f)`:
  - When `!filterActive`: pass `p.means.floats()` directly into `CudaRasterizer::Rasterizer::forward` (0 extra kernel launches, 0 regression!).
  - When `filterActive`: launch `applyFilterToMeans(...)` into `p.filteredMeans` and pass `p.filteredMeans.floats()` to `CudaRasterizer::Rasterizer::forward`!
  - Note on `activeCount == 0`: if `keptCount == 0` (already known accurately from `LiteViewer` / `Renderer` or handled cleanly), `CudaRasterizer::forward` with all points hidden renders pure background color cleanly (verify zero CUDA errors when `num_rendered == 0`!).

### Phase 3: Wireframe Bounds Overlay (`liteviz/shaders/draw_bounds.{vert,frag}`)
- Add a minimal GLSL 430 line shader (`draw_bounds.vert`, `draw_bounds.frag`) in `liteviz/shaders/` (and ensure `CMakeLists.txt` copies them to `<exe_dir>/liteviz/shaders/` just like `draw_splat` and `draw_quad`!).
- When `filter.cropEnabled && filter.showBounds`:
  - After rendering the scene (OpenGL or CUDA) and before rendering ImGui, draw a clean, semi-transparent cyan/amber wireframe overlay:
    - **Box mode**: 12 edges of the AABB `[cropCenter - halfExtents, cropCenter + halfExtents]`
    - **Sphere mode**: 3 orthogonal great-circle rings (XY, XZ, YZ planes, 64 segments each) centered at `cropCenter` with radius `cropRadius`
  - Keep line rendering completely isolated (restore GL state afterward so neither OpenGL nor CUDA backend is disturbed, and never draw wireframe during headless `--benchmark` parity capture unless explicitly requested!).

### Phase 4: ImGui Controls & CLI Presets (`liteviz/viewer.h`, `app/main.cpp`)
1. **ImGui Panel (`Spatial Crop & Floater Filter` collapsible section)**:
   - Checkbox: `Enable 3D Crop`
   - Radio / Combo: `Sphere` | `Box (AABB)`
   - `Crop Center (X, Y, Z)` (`DragFloat3` with scene-scaled speed)
   - Quick helper buttons:
     - `Use Camera Target` — sets `cropCenter = viewport.camera.getCenter()` (lets user orbit/pan onto the yellow figurine and snap the crop volume onto it in 1 click!)
     - `Focus Camera` — sets `viewport.camera.setRotationCenter(cropCenter)` so orbiting revolves right around the cropped subject!
   - If `Sphere`: `Crop Radius` slider
   - If `Box`: `Half Extents X / Y / Z` sliders (lets user cleanly slice off the table/wall on each axis)
   - Checkbox: `Show Crop Wireframe` (default ON when cropping; uncheck for clean presentation look)
   - Separator: **Floater Filter**
     - Checkbox `Max Splat Scale` + slider (`scaleFilterEnabled`, `maxSplatScale`)
     - Checkbox `Min Opacity` + slider (`opacityFilterEnabled`, `minOpacity`)
   - `Reset Filter` button (restores auto-ranged defaults and disables filters)
   - Live stats line: `Visible Primitives: <kept> / <sampled>` (accurate for **both** OpenGL and CUDA backends!)
2. **Optional CLI Preset Arguments (`app/main.cpp`)** — super handy for 1-click classroom Demo & automated verification:
   - `--crop-sphere cx,cy,cz,r`
   - `--crop-box cx,cy,cz,hx,hy,hz`
   - `--max-scale s`
   - `--min-opacity o`
   - `--no-bounds` (hides wireframe overlay on launch)
   - `--sample-ratio r` (optional, e.g. `1.0` so classroom Demo launches at full detail without manually clicking Resample!)
   - Existing usage `viewer <scene.ply> [--benchmark <dir>] [--force-staging]` remains 100% backward-compatible!
   - When `--benchmark <dir>` is combined with any filter CLI flags, keep those filter settings active during the benchmark so we can quantitatively verify **OpenGL vs CUDA parity & FPS speedup under cropping**!

### Phase 5: Documentation Sync
Update in the same change:
- `liteviz-gs/README.md` (document Spatial Crop, Floater Filter UI controls, and new CLI flags)
- `liteviz-gs/docs/ARCHITECTURE.md` (document `filter.h`, CUDA masked-means filter kernel, wireframe overlay, and shader assets)
- `liteviz-gs/docs/CROP_FILTER_VALIDATION.md` + lightweight visual proof PNGs under `liteviz-gs/docs/crop_validation/`
- `liteviz-gs/AGENTS.md` (add `liteviz/filter.h` and `liteviz/shaders/draw_bounds.{vert,frag}` to repo map)

---

## 4. Verification & Acceptance Criteria

Codex MUST build and verify all of the following:

1. **Dual Build Verification**:
   - `cmake --preset vcpkg-local` + `cmake --build --preset vcpkg-local-release` (CUDA 11.8, `sm_86`, zero errors).
   - Pure-OpenGL build (`-DLITEVIZ_ENABLE_CUDA=OFF`) compiles cleanly with zero errors and zero CUDA DLL dependencies.
   - Verify `draw_bounds.{vert,frag}` are copied into portable output directory alongside `viewer.exe`.
2. **Zero-Regression Check (Unfiltered)**:
   - Run existing `--benchmark` on `F:\3DGS\Data\Stitch.ply` with no filter flags → confirm all checks PASS and FPS/PSNR parity matches `v0.2-cuda-backend`.
3. **Real-World Yellow Chick Figurine Crop & De-Fog Validation**:
   - Target PLY: `F:\3DGS\gaussian-splatting\output\custom_video\point_cloud\iteration_30000\point_cloud.ply` (250,592 Gaussians).
   - Determine a clean crop box/sphere + floater filter preset around the yellow chick figurine (using the existing `custom_video` closeup camera / figurine ROI from `repro_work/video_to_3dgs/` as reference — without modifying the `.ply`!).
   - Run automated dual-backend comparison **Before Filter vs After Filter** from the **exact same camera pose** on both OpenGL and CUDA backends:
     - Confirm background clutter & white-mist floaters around the figurine are cleanly stripped while the yellow figurine remains intact;
     - Confirm **OpenGL vs CUDA parity** under Sphere crop, Box crop, `Max Splat Scale`, and `Min Opacity` (record kept primitive count, OpenGL/CUDA FPS before vs after filtering, and backend PSNR/MAE);
     - Confirm **edge case**: extreme filter leaving `0` visible primitives renders clean background with **zero crash / zero GL or CUDA error** on both backends;
     - Confirm wireframe overlay renders cleanly in interactive UI capture without breaking ImGui or backend switching.
   - Save lightweight before/after + OpenGL/CUDA comparison PNGs to `liteviz-gs/docs/crop_validation/` and record the exact 1-line classroom Demo launch command (with recommended `--crop-box` / `--max-scale` / `--sample-ratio 1.0` preset!) in `docs/CROP_FILTER_VALIDATION.md`.
4. **Git Hygiene Check**:
   - `git diff --check` clean; no `.ply`, `build/`, `out/`, `imgui.ini`, or hardcoded machine paths in tracked files.
