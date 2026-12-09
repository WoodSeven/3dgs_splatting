# AGENTS.md — LiteViz-GS Engineering Playbook

This file provides concise, authoritative context for AI coding assistants working on `liteviz-gs`.

## 1. Project Summary

- **What**: Lightweight C++17 + OpenGL 4.3 desktop viewer for 3D Gaussian Splatting (`.ply`), customized from `panxkun/liteviz-gs` for Windows (MSVC + vcpkg).
- **Scale**: Entire authored codebase is **9 files (~1,690 LOC)** under `app/` and `liteviz/`.
- **Deep Docs**:
  - Architecture, SSBO layout, coordinate math: [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)
  - Audited bugs & tech debt backlog: [docs/KNOWN_ISSUES.md](./docs/KNOWN_ISSUES.md)
  - User & build guide: [README.md](./README.md)

## 2. Repository Map & Search Scope

**Author-owned code (search & edit here):**
- `app/main.cpp` — Entrypoint, CLI argument handling, loads PLY, launches `LiteViewer`
- `liteviz/dataloader.h` — `GaussianData`, `tinyply` loader, Z-up→Y-up conversion, random downsampling, `tbb::parallel_sort`
- `liteviz/viewport.h` — `Viewport` & spherical orbit `CameraMotion`, view/projection matrices
- `liteviz/renderer.h` — `RenderConfig`, `Renderer`, VAO/VBO/SSBO lifecycle, depth sorting, CPU frustum culling
- `liteviz/viewer.h` — `LiteViewer`, GLFW window/callbacks, Dear ImGui control panel, runtime resampling
- `liteviz/shader.h` — GLSL compile/link wrapper and uniform cache
- `liteviz/utils.h` — `Timer`
- `liteviz/shaders/draw_splat.{vert,frag}` — GLSL 430 EWA splatting & SH evaluation shaders
- `CMakeLists.txt`, `CMakePresets.json`, `cmake/**`

**DO NOT search or edit (ignored / vendored / artifacts):**
- `build/` — Generated VS2019 build output (~810 MB)
- `glad/`, `glfw-src/`, `imgui-src/`, `tinyply/`, `zip/`, `eigen-3.4.0.tar.gz` — Local offline third-party sources/archives
- `../Data/` — Binary `.ply` datasets (~4.4 GB)
- `../_archive/` — Historical backups and reference clones

## 3. Build & Run Commands (Windows PowerShell)

Visual Studio 2019 and vcpkg are installed on this machine and wired via `CMakeUserPresets.json` (gitignored; template in `CMakeUserPresets.json.example`).

```powershell
# Configure (from liteviz-gs/)
cmake --preset vcpkg-local

# Build Debug or Release (Release strongly preferred for performance benchmarks)
cmake --build --preset vcpkg-local-debug
cmake --build --preset vcpkg-local-release

# Run with a lightweight sample PLY
.\build\Release\viewer.exe F:\3DGS\Data\Stitch.ply
```

> **Note**: Because Visual Studio is a multi-config generator, always specify a build preset or `--config Release|Debug`. If running from a sandboxed shell, CMake/MSBuild may require access to the local VS/vcpkg installation outside the workspace.

## 4. Critical Invariants (Must Not Break)

1. **SSBO Float Layout Contract**:
   `GaussianData::flat()` (`liteviz/dataloader.h`) packs each splat as `[xyz(3), rot_wxyz(4), scale_exp(3), opacity_sigmoid(1), sh(max_sh_dim)]`.
   `liteviz/shaders/draw_splat.vert` hardcodes offsets `P_INDEX=0`, `R_INDEX=3`, `S_INDEX=7`, `O_INDEX=10`, `C_INDEX=11` and `splat_dim = 11 + max_sh_dim`. **Never change one side without updating the other.**
2. **Strict Uniform Lookup (`exit(1)` on miss)**:
   `Shader::uniform()` (`liteviz/shader.h`) immediately calls `exit(1)` if `glGetUniformLocation` returns `-1`—including if GLSL optimized out an unused uniform. Whenever adding/removing/renaming a uniform in `renderer.h` or shaders, verify both sides match and the uniform is actively used in GLSL.
3. **Coordinate System & Blend Order**:
   - `load_ply()` converts Z-up PLY → OpenGL right-handed Y-up (`CONVERSION_MODE == 1`: `(x, y, z) -> (x, z, -y)` + `-90°` X-axis quaternion rotation).
   - Camera looks along `-Z` in view space. `GL_SRC_ALPHA / GL_ONE_MINUS_SRC_ALPHA` requires **back-to-front** order, which corresponds to **ascending** `viewmat.row(2).head<3>().dot(pos)` (most negative first).
4. **Header-Only Single-TU Caveat**:
   `viewer.h` defines `LiteViewer* LiteViewer::viewer = nullptr;` and `dataloader.h` defines non-`inline` `sort(...)`. If splitting the codebase into multiple `.cpp` files, make these `inline` or move definitions into `.cpp` files first to avoid ODR linker errors.
5. **Compile-Time `RESOURCE_DIR`**:
   Shaders and `JetBrainsMono-Regular.ttf` are loaded via `RESOURCE_DIR` (`CMakeLists.txt`). Do not rename or move `liteviz/shaders/` or `liteviz/assets/` without updating `viewer.h`.

## 5. Engineering Guidelines

- **No Hardcoded Machine Paths**: Never put absolute paths (like `F:/3DGS/...`) into tracked source, CMake, or `CMakePresets.json`. Keep machine-specific paths strictly in gitignored `CMakeUserPresets.json`.
- **MSVC + C++17 Compatibility**: Preserve `NOMINMAX`, `WIN32_LEAN_AND_MEAN`, `_USE_MATH_DEFINES`, and `/FI"windows.h"` in `CMakeLists.txt` when touching Windows/GLU headers.
- **Check Backlog Before Refactoring**: Review `docs/KNOWN_ISSUES.md` before fixing rendering/UI bugs—many quirks (double SSBO upload, default FoV=10°, `SURFEL` stub, `max_sh_dim` check, `init()` returning `-1`) are already diagnosed with exact line references.
- **Keep Git Clean**: Never commit `build/`, `.vs/`, `*.ply`, `imgui.ini`, `CMakeUserPresets.json`, or third-party archives/sources.
- **Keep Docs in Sync**: When modifying SSBO layout, render modes, controls, or build steps, update `docs/ARCHITECTURE.md` / `README.md` / `docs/KNOWN_ISSUES.md` in the same change.
