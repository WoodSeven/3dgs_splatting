# Task Spec: Runtime `.ply` Hot-Switching, Drag-and-Drop, File Picker & Demo Presets in `liteviz-gs`

> **Target Executor**: Codex / AI Coding Agent  
> **Repository**: `F:\3DGS\liteviz-gs` (read `F:\3DGS\AGENTS.md`, `liteviz-gs/AGENTS.md`, `docs/ARCHITECTURE.md`, and `docs/CROP_FILTER_VALIDATION.md` first)  
> **Goal**: Allow switching between different `.ply` scenes **at runtime without closing/restarting `viewer.exe`**, across **both OpenGL and CUDA backends**, via:
> 1. **Drag-and-drop** any `.ply` file directly onto the `viewer.exe` window (`glfwSetDropCallback`);
> 2. **Native Windows `Open PLY...` file dialog** (`GetOpenFileNameW` with `OFN_NOCHANGEDIR`);
> 3. **Demo Scene Preset List (`--scenes <file.cfg>`) + ImGui Dropdown & Prev/Next buttons** (plus multi-file CLI launch `viewer.exe a.ply b.ply ...`), so classroom demos can step through `Lego 1k → 7k → 30k → Lego SH-0 → Chick Raw → Chick Cropped → Bonsai → Stitch` in 1 click per scene;
> 4. **Dynamic SH degree support in `GaussianData::load_ply()`** (SH-0 / SH-1 / SH-2 / SH-3), unlocking `lego_sh0` ablation `.ply` files seamlessly on both OpenGL and CUDA!

---

## 1. Host Environment & Hard Guardrails

- **Toolchain**: Windows + Visual Studio 2019 (`vcpkg-local` / `vcpkg-local-release`) + **CUDA 11.8** (`sm_86`, Driver `522.06` — never CUDA 12.x).
- **Pure-OpenGL Build**: Must remain green under `-DLITEVIZ_ENABLE_CUDA=OFF` with zero CUDA DLL imports.
- **Zero Upstream Modification**: Do **NOT** touch `third_party/diff-gaussian-rasterization/`.
- **4 GB VRAM Safety (CRITICAL)**:
  - When hot-switching from Scene A to Scene B:
    1. Parse Scene B on CPU **first** into a local `GaussianData nextData`. If parsing fails (missing file, non-PLY, SuperSplat compressed PLY, zero vertices), display a non-fatal error message in ImGui and **keep Scene A completely intact and rendering**!
    2. Only after CPU parsing succeeds, **release Scene A's GPU buffers FIRST** (`cudaRenderer.reset(); renderer.reset();`) BEFORE uploading Scene B to OpenGL SSBO and CUDA device memory! Never hold two large scenes (e.g., `bonsai` 569k + `lego_30k` 324k) in 4 GB VRAM simultaneously!
- **No Hardcoded Machine Paths in Tracked Files**:
  - Never put `F:/3DGS/...` inside C++ sources, CMake, or tracked `.cfg` templates.
  - Put a tracked placeholder template at `liteviz-gs/demo_scenes.example.cfg`, and put the user's ready-to-use local classroom playlist outside Git at `F:\3DGS\repro_work\demo_scenes.cfg`!
- **Backward Compatibility**: All existing CLI flags (`<scene.ply>`, `--benchmark`, `--force-staging`, `--crop-sphere`, `--crop-box`, `--max-scale`, `--min-opacity`, `--no-bounds`, `--sample-ratio`, `--camera`, `--benchmark-bounds`, `--verify-filters`) must work identically.

---

## 2. Design Specification

### Phase 1: Dynamic SH Degree Support in `GaussianData::load_ply` (`liteviz/dataloader.h`)
- Currently `load_ply()` unconditionally requests `f_rest_0..44` (failing on SH-0 `.ply` like `output/lego_sh0/point_cloud/iteration_7000/point_cloud.ply`).
- Inspect the parsed `PlyFile` `"vertex"` element properties before requesting `f_rest_*`:
  - Count contiguous available `f_rest_0 .. f_rest_(K-1)` float properties.
  - Detect effective degree `deg` (`0` if `K < 9`, `1` if `K >= 9`, `2` if `K >= 24`, `3` if `K >= 45`, capped by `max_sh_degree`).
  - Only request the available `3 * ((deg+1)^2 - 1)` rest properties (`sh` columns = `3 * (deg+1)^2`: `3`, `12`, `27`, or `48`).
  - Keep strict validation for required base attributes (`x, y, z, opacity, rot_0..3, scale_0..2, f_dc_0..2`) so SuperSplat compressed PLY files still fail cleanly with a clear error message.
- Verify both backends handle SH-0 (`sh_dim() == 3`):
  - OpenGL `draw_splat.vert` already guards `max_sh_dim >= 12 / 27 / 48` and `splat_dim = 11 + max_sh_dim`.
  - CUDA `CudaRenderer` already pads `p.sh` to `[N, 16, 3]` with zeros and sets `p.maxDegree = 0` when `sh_dim() == 3`.
  - Check `RenderConfig::max_sh_dim` and UI `Render Mode` clamp/hint cleanly when an SH-0 scene is loaded.

### Phase 2: Scene Preset Config & Data Model (`liteviz/scenes.h`)
Create a clean, header-only scene preset parser `liteviz/scenes.h` supporting a simple, human-editable INI/section format (no heavy external JSON dependency needed):

```ini
# Comment lines start with # or ;
[Lego 1k (19k)]
path = ../gaussian-splatting/output/lego_sh3/point_cloud/iteration_1000/point_cloud.ply
sample_ratio = 1.0

[Chick Cropped (28k)]
path = ../gaussian-splatting/output/custom_video/point_cloud/iteration_30000/point_cloud.ply
sample_ratio = 1.0
camera = 0.3136205739,0.9828469573,-0.6509062612,3.4060295249,-23.0130604844,42.7714652295
crop_box = -0.1,1.05,-0.1,0.7,1.15,0.7
max_scale = 0.12
min_opacity = 0.08
no_bounds = true
```

Supported per-scene keys (all optional except `path`):
- `path`: absolute path or path resolved relative to the `.cfg` file's parent directory (UTF-8 safe via `std::filesystem::u8path` / `std::wstring` on Windows!).
- `sample_ratio`: float in `(0, 1]`
- `camera`: `tx,ty,tz,distance,yaw,pitch`
- `crop_sphere`: `cx,cy,cz,r`
- `crop_box`: `cx,cy,cz,hx,hy,hz`
- `max_scale`: float `>= 0`
- `min_opacity`: float in `[0, 1]`
- `no_bounds`: `true` / `false` (sets initial `showBounds = false`)

Reuse the exact same numeric validation rules as `app/main.cpp` (reject NaN/Inf, wrong arity, out-of-range values with clear line/section error messages).

### Phase 3: Runtime Hot-Switch Engine in `LiteViewer` (`liteviz/viewer.h`, `app/main.cpp`)
1. **Unified Scene Entry List (`std::vector<SceneEntry> scenes`, `int activeSceneIndex`)**:
   - Populated from:
     - `--scenes <file.cfg>` (can launch `viewer.exe --scenes <cfg>` with NO positional `<scene.ply>`, automatically loading scene 0!), AND/OR
     - One or more positional `<scene.ply>` arguments on CLI (`viewer.exe a.ply b.ply c.ply` — all existing single-file commands remain 100% identical!).
   - Whenever the user drops a `.ply` onto the window or picks one via `Open PLY...`:
     - If already in `scenes` (same canonical path and ad-hoc entry), jump to it; otherwise append as a new entry and switch to it.
2. **Deferred Safe Switch (`requestSceneSwitch(...)` / `performSceneLoad(...)`)**:
   - Never run heavy file I/O or GL/CUDA reallocation inside a GLFW callback or mid-ImGui-frame!
   - Callbacks and buttons only set a pending request (`pendingSceneIndex` or `pendingScenePath`); the main loop processes it cleanly between frames (right next to `pendingResample`).
   - Load steps:
     1. Time CPU load (`loadMs`); call `GaussianData::load_ply(path, 3)`. Verify `nextData.size() > 0`.
     2. On exception: set `sceneError = e.what()`, log to `std::cerr`, **do NOT disturb current scene**.
     3. On success:
        - Save current camera pose if `keepCameraOnSwitch` is checked;
        - Release old GPU buffers FIRST (`cudaRenderer.reset(); renderer.reset();`);
        - Swap `fullData = std::move(nextData)`;
        - Recompute scene statistics (`sceneMedian`, `R50`, `R95`, `maxScale99`);
        - Apply target entry's `ViewerOptions` (filter / sample ratio / bounds; if entry has no explicit `sample_ratio`, keep current `sampleRatio`; if entry has no explicit filter, reset filter to new scene's auto-ranged defaults with filters OFF);
        - Camera framing:
          - If `keepCameraOnSwitch` is **ON**: keep previous camera pose untouched (ideal for comparing `Lego 1k → 7k → 30k` or `Chick Raw ↔ Chick Cropped` from the exact same viewpoint!);
          - Else if preset specifies explicit `camera`: apply preset camera;
          - Else: auto-frame camera to the new scene (`center = sceneMedian`, `distance = max(0.5f, R95 * 2.5f)` or scene-appropriate default).
        - Rebuild OpenGL `Renderer` (and `CudaRenderer` if `backend == 1`, preserving active backend, VSync, and Render Mode!).
        - Update window title (`LiteViz-GS - <sceneName>`).
3. **Drag-and-Drop (`glfwSetDropCallback`)**:
   - Register `dropCallback` in `LiteViewer::init()`.
   - Accept dropped file path(s) (handle UTF-8 paths properly on Windows via `std::filesystem::u8path` -> `wstring` / UTF-8): queue the first valid `.ply` for reload (if multiple `.ply` files are dropped at once, add all `.ply` files to the scene list and switch to the first one!).
   - If a non-`.ply` file is dropped, show a clean error in `sceneError` without crashing.
4. **Native Windows File Picker (`Open PLY...`)**:
   - Add `comdlg32` to `target_link_libraries(viewer ...)` on `WIN32` in `CMakeLists.txt`.
   - Implement a small helper (`openPlyFileDialog(GLFWwindow*)`) using `#include <commdlg.h>` + `GetOpenFileNameW`:
     - Filter: `3DGS PLY Files (*.ply)\0*.ply\0All Files (*.*)\0*.*\0`
     - Flags: `OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR` (**CRITICAL**: `OFN_NOCHANGEDIR` prevents mutating CWD!).
     - Owner HWND from `glfwGetWin32Window(window)` (or `nullptr` to avoid extra GLFW native macro conflicts — `nullptr` or `GetActiveWindow()` is super clean and avoids header friction).
5. **ImGui `Scene` Section & Keyboard Shortcuts**:
   - Place a compact **`Scene`** block at the top of the `Configuration` panel:
     - Scene selector Combo dropdown (shows current scene name; lists all loaded/preset scenes)
     - `< Prev` / `Next >` buttons (disabled if `scenes.size() <= 1`) + `Open PLY...` button
     - Checkbox: `Keep Camera on Switch` (default OFF)
     - Status line: `<filename> (<N> pts, loaded in <X> ms)` + subtle hint `Tip: Drag & drop .ply or press [ / ]`
     - Non-fatal red/yellow wrapped `sceneError` banner if last load failed (clears on next successful load).
   - Keyboard shortcuts via `glfwSetKeyCallback` (only when `!ImGui::GetIO().WantCaptureKeyboard` and `action == GLFW_PRESS`):
     - `[` (or `GLFW_KEY_LEFT_BRACKET` / `GLFW_KEY_PAGE_UP`): switch to previous scene
     - `]` (or `GLFW_KEY_RIGHT_BRACKET` / `GLFW_KEY_PAGE_DOWN`): switch to next scene

### Phase 4: Local Classroom Playlist & Tracked Template + Docs Sync
1. Create tracked template `F:\3DGS\liteviz-gs\demo_scenes.example.cfg` (relative placeholder paths only — no `F:/3DGS/...`).
2. Create ready-to-use local classroom playlist outside Git at `F:\3DGS\repro_work\demo_scenes.cfg` containing:
   1. `Lego 1k (19k)` → `output/lego_sh3/point_cloud/iteration_1000/point_cloud.ply` (`sample_ratio = 1.0`)
   2. `Lego 7k (255k)` → `output/lego_sh3/point_cloud/iteration_7000/point_cloud.ply` (`sample_ratio = 1.0`)
   3. `Lego 30k (324k)` → `output/lego_sh3/point_cloud/iteration_30000/point_cloud.ply` (`sample_ratio = 1.0`)
   4. `Lego SH-0 @ 7k (269k)` → `output/lego_sh0/point_cloud/iteration_7000/point_cloud.ply` (`sample_ratio = 1.0`)
   5. `Chick Raw (251k)` → `output/custom_video/point_cloud/iteration_30000/point_cloud.ply` (`sample_ratio = 1.0`, same closeup camera, no crop)
   6. `Chick Cropped (28k)` → `output/custom_video/point_cloud/iteration_30000/point_cloud.ply` (`sample_ratio = 1.0`, same closeup camera, `crop_box = -0.1,1.05,-0.1,0.7,1.15,0.7`, `max_scale = 0.12`, `min_opacity = 0.08`, `no_bounds = true`)
   7. `Bonsai (569k)` → `Data/bonsai.ply` (`sample_ratio = 1.0`)
   8. `Stitch (36k)` → `Data/Stitch.ply` (`sample_ratio = 1.0`)
   9. `Cactus / te (139k)` → `Data/te.ply` (`sample_ratio = 1.0`)
3. Sync docs (`liteviz-gs/README.md`, `liteviz-gs/AGENTS.md`, `liteviz-gs/docs/ARCHITECTURE.md`, `liteviz-gs/docs/KNOWN_ISSUES.md` — mark `#4` SH-0 and `#8` drag-and-drop as resolved!, and `F:\3DGS\README.md`).
4. Write concise validation report `liteviz-gs/docs/SCENE_SWITCHING_VALIDATION.md` + lightweight UI screenshots in `liteviz-gs/docs/scene_switching_validation/`.

---

## 3. Verification & Acceptance Criteria

Codex MUST build and verify all of the following:

1. **Dual Build Verification**:
   - `cmake --preset vcpkg-local` + `cmake --build --preset vcpkg-local-release` (CUDA 11.8, `sm_86`, zero errors).
   - Pure-OpenGL Release build (`-DLITEVIZ_ENABLE_CUDA=OFF`) compiles cleanly with zero errors and zero CUDA DLL imports.
2. **Automated Runtime Hot-Switching Verification** (add a clean CLI verification flag e.g. `--verify-switching` alongside `--benchmark <dir>` or dedicated test harness):
   - Launch with `--scenes F:\3DGS\repro_work\demo_scenes.cfg` and exercise switching across **all 9 scenes** (`Lego 1k` → `7k` → `30k` → `Lego SH-0` → `Chick Raw` → `Chick Cropped` → `Bonsai 569k` → `Stitch` → `te`) on **both OpenGL and CUDA backends** without restarting the process!
   - Confirm:
     - **Zero OOM / zero CUDA or GL errors** even when switching directly between `Bonsai (569k)` ↔ `Lego 30k (324k)` ↔ `Chick (251k)` on 4 GB VRAM (record polled VRAM peak);
     - **`Lego SH-0 @ 7k`** loads cleanly (`sh_dim == 3`) and renders identically across OpenGL and CUDA (`PSNR / MAE` recorded);
     - **`Keep Camera on Switch`** preserves exact view matrix when switching `Lego 1k → 7k → 30k` and `Chick Raw → Chick Cropped`;
     - **Failure recovery**: dropping/requesting a nonexistent file, a non-`.ply` file, and a SuperSplat compressed PLY (if present in `Data/` or synthetic invalid header) displays a clean error message and leaves the active scene rendering unharmed;
     - **Drag-and-drop callback** (`dropCallback`) and keyboard shortcuts (`[` / `]`) invoke the production switch path cleanly (and respect `WantCaptureKeyboard`);
     - **Backward compatibility**: existing single-file `--benchmark` on `Stitch.ply` remains pixel-identical to previous releases.
3. **Classroom One-Line Launch Command**:
   - Record the exact single command in `docs/SCENE_SWITCHING_VALIDATION.md`:
     ```powershell
     & F:/3DGS/liteviz-gs/build/Release/viewer.exe --scenes F:/3DGS/repro_work/demo_scenes.cfg
     ```
4. **Git Hygiene Check**:
   - `git diff --check` clean; zero `.ply`, `build/`, `out/`, `imgui.ini`, or hardcoded `F:/3DGS/...` paths in tracked source/CMake/template files.
