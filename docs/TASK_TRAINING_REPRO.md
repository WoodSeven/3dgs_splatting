# Task Spec: Official 3DGS Training & Optimization Reproduction + End-to-End Closed Loop

> **Target Executor**: Codex / AI Coding Agent  
> **Workspace Root**: `F:\3DGS` (keep `F:\3DGS\liteviz-gs` Git repository clean — place the training repository in sibling folder `F:\3DGS\gaussian-splatting`)  
> **Goal**: Reproduce the **Training / Optimization stage** of the original SIGGRAPH 2023 3D Gaussian Splatting paper (*Kerbl et al., ACM TOG 2023*) on this machine, produce quantitative metrics & ablation results, and close the end-to-end loop by loading our self-trained `.ply` checkpoints directly into `F:\3DGS\liteviz-gs\build\Release\viewer.exe` (both OpenGL & CUDA backends).

---

## 1. Host Environment & Hard Constraints

- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (**4 GB VRAM**, Compute Capability **`sm_86`**).
- **Driver / CUDA Hard Constraint (CRITICAL)**:
  - NVIDIA Driver is **`522.06`**, which supports **at most CUDA 11.8** and **CANNOT execute CUDA 12.x binaries**.
  - Local CUDA 11.8 Toolkit is at `F:\cuda_in` (`nvcc 11.8.89`).
  - **MUST** install PyTorch **`cu118`** wheels (recommended: Python 3.10 + `torch==2.1.2+cu118` or `2.2.2+cu118` + `torchvision` matching `cu118`, which work reliably with VS2019 MSVC `19.29` and CUDA 11.8). Do **NOT** install `cu121`/`cu124` or PyTorch >= 2.5 (which drops VS2019 / CUDA 11.8 compatibility).
- **Toolchain**:
  - Visual Studio 2019 (`vcvars64.bat`) is installed.
  - `uv` (`C:\Users\idea\.local\bin\uv.exe`) and `git` (`F:\git\Git\cmd\git.exe`) are installed.
  - Put the Python virtual environment at `F:\3DGS\gaussian-splatting\.venv` (on `F:` drive to avoid filling `C:`).
- **4 GB VRAM Anti-OOM Rules**:
  - Always pass `--data_device cpu` to `train.py` so training images stay in host RAM rather than VRAM.
  - Target scene: **NeRF Synthetic `lego`** (`800×800`, 100 train / 200 test views, ~150k–350k final Gaussians, natively **Z-up** so it renders upright in `liteviz-gs` with zero coordinate tweaks).
  - If `800×800` approaches 4 GB VRAM during training, fall back to `-r 2` (`400×400`) and record the exact resolution used.
  - Always pass `--white_background` to **both** `train.py` and `render.py` (matches official paper Table 1 protocol for Blender / NeRF Synthetic).
- **Git Hygiene**:
  - Never put `gaussian-splatting/`, `.venv/`, large datasets, or `.ply` checkpoints inside `F:\3DGS\liteviz-gs/`.
  - Only write the compact summary report, metrics CSV/JSON, and selected lightweight comparison PNGs to `F:\3DGS\liteviz-gs\docs\training_repro\`.

---

## 2. Step-by-Step Execution Plan

### Phase 1: Clone Official Repository & Build CUDA 11.8 Training Environment
1. Clone `https://github.com/graphdeco-inria/gaussian-splatting.git` with `--recursive` into `F:\3DGS\gaussian-splatting`.
   - Record the exact checked-out commit hashes of `gaussian-splatting`, `submodules/diff-gaussian-rasterization`, and `submodules/simple-knn`.
2. Create an isolated Python 3.10 environment via `uv`:
   - `uv venv --python 3.10 F:\3DGS\gaussian-splatting\.venv` (install Python 3.10 via `uv python install 3.10` if not present).
   - Install PyTorch `cu118` + dependencies:
     - `torch==2.1.2+cu118`, `torchvision==0.16.2+cu118` (from `https://download.pytorch.org/whl/cu118`)
     - `plyfile`, `tqdm`, `lpips`, `numpy<2`, `pillow`, `scipy`, `ninja`, `setuptools`, `wheel`
   - Verify: `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"` returns `True` and `NVIDIA GeForce RTX 3050 Laptop GPU`.
3. Compile the two official CUDA extensions inside a VS2019 x64 environment (`vcvars64.bat`) with:
   - `CUDA_HOME=F:\cuda_in`
   - `CUDA_PATH=F:\cuda_in`
   - `TORCH_CUDA_ARCH_LIST=8.6`
   - `DISTUTILS_USE_SDK=1`
   - **Known Windows/MSVC fix**: If `submodules/simple-knn/simple_knn.cu` fails with `identifier "FLT_MAX" is undefined`, add `#include <float.h>` (or `<cfloat>`) at the top of `simple_knn.cu`.
   - Build & install both with `--no-build-isolation`:
     - `submodules/diff-gaussian-rasterization`
     - `submodules/simple-knn`
   - Smoke-test imports: `python -c "import diff_gaussian_rasterization, simple_knn; print('CUDA extensions OK')"`.

### Phase 2: Prepare NeRF Synthetic `lego` Dataset
1. Download the standard **NeRF Synthetic `lego`** scene to `F:\3DGS\datasets\nerf_synthetic\lego\`:
   - Must contain `transforms_train.json`, `transforms_test.json`, `train/*.png`, `test/*.png` (standard Blender RGBA layout expected by `scene/dataset_readers.py::readNerfSyntheticInfo`).
   - Prefer downloading just the `lego` scene (or official archive from a reliable mirror if Google Drive is rate-limited) and verify image counts (`train`: 100, `test`: 200).
   - Do **NOT** modify dataset files.

### Phase 3: Run Full 3DGS Training + Intermediate Checkpoints + Evaluation
1. **Main Full Run (`SH-3`, 30,000 iterations)**:
   - Output dir: `F:\3DGS\gaussian-splatting\output\lego_sh3`
   - Command template:
     ```powershell
     python train.py `
       -s F:\3DGS\datasets\nerf_synthetic\lego `
       -m F:\3DGS\gaussian-splatting\output\lego_sh3 `
       --eval `
       --white_background `
       --data_device cpu `
       --iterations 30000 `
       --test_iterations 1000 7000 15000 30000 `
       --save_iterations 1000 7000 30000
     ```
   - Capture full stdout/stderr training log to `F:\3DGS\gaussian-splatting\output\lego_sh3\train.log` (including total training wall time, peak VRAM via `nvidia-smi` or `torch.cuda.max_memory_allocated()`, and per-milestone Gaussian counts & test PSNR/L1 at 1k / 7k / 15k / 30k!).
   - Verify generated checkpoints exist:
     - `output/lego_sh3/point_cloud/iteration_1000/point_cloud.ply`
     - `output/lego_sh3/point_cloud/iteration_7000/point_cloud.ply`
     - `output/lego_sh3/point_cloud/iteration_30000/point_cloud.ply`
2. **Quantitative Evaluation (`render.py` + `metrics.py`)**:
   - Run `render.py -m output/lego_sh3 --iteration 1000 --white_background --skip_train`
   - Run `render.py -m output/lego_sh3 --iteration 7000 --white_background --skip_train`
   - Run `render.py -m output/lego_sh3 --iteration 30000 --white_background --skip_train`
   - Run `metrics.py -m output/lego_sh3` to obtain exact official **PSNR, SSIM, and LPIPS** at iterations `1000`, `7000`, and `30000` (saved to `results.json`).

### Phase 4: Lightweight Ablation Experiment (`SH-0` vs `SH-3`)
Run a clean, fast ablation comparing **view-independent diffuse color (`--sh_degree 0`) vs full 3rd-order Spherical Harmonics (`--sh_degree 3`)** on the exact same `lego` split:
1. Train `output/lego_sh0` with `--sh_degree 0 --eval --white_background --data_device cpu --iterations 7000 --test_iterations 1000 7000 --save_iterations 7000` (or `30000` if training time of the 30k run was <= 10 min — match the exact iteration budget so `lego_sh0` vs `lego_sh3` is an apples-to-apples comparison at 7k and/or 30k!).
2. Run `render.py` (with `--white_background --skip_train`) and `metrics.py` on `output/lego_sh0`.
3. Record a side-by-side table of **PSNR / SSIM / LPIPS / Gaussian Count / Training Time / `.ply` File Size** for:
   - `lego_sh3` @ 1,000 / 7,000 / 30,000 iter
   - `lego_sh0` @ 7,000 (and 30,000 if run)
4. Save 2–3 representative test-view comparison PNGs (Ground Truth vs 1k vs 7k vs 30k, and SH-0 vs SH-3) into `F:\3DGS\liteviz-gs\docs\training_repro\`.

### Phase 5: Close the End-to-End Loop in `liteviz-gs` (Dual-Backend Verification)
Load our **self-trained** `lego_sh3` checkpoints directly into `F:\3DGS\liteviz-gs\build\Release\viewer.exe`:
1. Run the existing automated benchmark/verification entrypoint on all 3 evolution checkpoints:
   - `iteration_1000/point_cloud.ply`
   - `iteration_7000/point_cloud.ply`
   - `iteration_30000/point_cloud.ply`
   ```powershell
   F:\3DGS\liteviz-gs\build\Release\viewer.exe <path_to_ply> --benchmark <out_dir>
   ```
   *(Note: only `SH-3` checkpoints have all 45 `f_rest_*` properties required by `GaussianData::load_ply(..., 3)`; do not break `liteviz-gs` code unless needed.)*
2. Verify that our self-trained `lego` `.ply` files:
   - Load cleanly into `liteviz-gs` with **zero errors**;
   - Render **upright and visually aligned** on both **OpenGL (Instanced)** and **CUDA (Tile-Based)** backends;
   - Produce OpenGL vs CUDA FPS, frame time, and visual parity PSNR/MAE metrics across the growing Gaussian counts (`1k` -> `7k` -> `30k` iter)!
3. Bonus (if time allows and a larger `.ply` with >= 400k–1M points exists in `F:\3DGS\Data\` without scanning recursively — e.g. check only top-level `.ply` sizes if needed, or use `iteration_30000` if large enough): record one additional high-primitive-count OpenGL vs CUDA benchmark row to capture the performance scaling trend.

### Phase 6: Write Concise Reproduction Report
Create `F:\3DGS\liteviz-gs\docs\TRAINING_REPRO_VALIDATION.md` containing:
1. Exact environment & commit hashes (`gaussian-splatting`, CUDA 11.8, PyTorch `cu118`, GPU/VRAM, dataset info).
2. Training evolution table (`1,000` / `7,000` / `30,000` iter): Gaussian count, `.ply` size, training time, peak VRAM, **PSNR / SSIM / LPIPS**.
3. Ablation table: **`SH-0` vs `SH-3`** (quantitative metrics + brief qualitative observation on specular/view-dependent regions).
4. End-to-end `liteviz-gs` verification table: loading our self-trained `1k / 7k / 30k` `.ply` files in `viewer.exe` — OpenGL vs CUDA FPS, frame ms, and visual parity PSNR/MAE, with embedded comparison images from `docs/training_repro/`.
5. Exact paths to the saved `.ply` files so they are ready for live classroom Demo!

---

## 3. Acceptance Criteria

1. `diff-gaussian-rasterization` and `simple-knn` compile and run cleanly on CUDA 11.8 + RTX 3050 (`sm_86`) with zero runtime CUDA errors or OOM crashes.
2. `output/lego_sh3` completes 30,000 iterations with test PSNR on par with official 3DGS NeRF Synthetic `lego` (~34–36 dB at full 800×800 resolution) and generates valid `iteration_1000`, `iteration_7000`, and `iteration_30000` `.ply` files.
3. `metrics.py` produces real `PSNR`, `SSIM`, and `LPIPS` numbers for both `lego_sh3` and the `lego_sh0` ablation.
4. All 3 self-trained `lego_sh3` `.ply` checkpoints load and pass dual-backend `--benchmark` verification in `F:\3DGS\liteviz-gs\build\Release\viewer.exe`.
5. `F:\3DGS\liteviz-gs` remains Git-clean (only `docs/TRAINING_REPRO_VALIDATION.md` and lightweight images/CSVs under `docs/training_repro/` added; no `.venv`, no dataset, no `.ply` files inside `liteviz-gs/`).
