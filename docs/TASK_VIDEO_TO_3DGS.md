# Task Spec: Real-World Phone Video to 3D Gaussian Splatting Reconstruction & Closed-Loop Verification

> **Target Executor**: Codex / AI Coding Agent  
> **Workspace Root**: `F:\3DGS`  
> **Input Video**: `F:\3DGS\video\ee5306e7a7fb19e8ab0b32b26be430bf.mp4` (`~3.53 MB`, `56.90 s`, `1,707` frames @ ~`30 fps`)  
> **Goal**: Build a complete, reproducible **Phone Video → Sharp Frame Extraction → COLMAP SfM & Z-up Alignment → Official 3DGS Training (RTX 3050 4GB) → `liteviz-gs` Dual-Backend Rendering** pipeline, verify reconstruction quality quantitatively & visually, and keep all workspace project-structure docs synced.

---

## 1. Host Environment & Hard Constraints

- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (**4 GB VRAM**, `sm_86`).
- **Driver / CUDA Hard Constraint (CRITICAL)**:
  - NVIDIA Driver is **`522.06`**, supporting **at most CUDA 11.8** (`F:\cuda_in`).
  - **CRITICAL COLMAP WARNING**: Recent official Windows `COLMAP-x64-windows-cuda.zip` releases (3.9+/3.10+) are compiled against **CUDA 12.x** and will **FAIL** with `cudaErrorInsufficientDriver` on Driver `522.06`!
  - Therefore, download and use the **portable CPU build (`COLMAP-*-windows-no-cuda.zip`)** under `F:\3DGS\tools\colmap\` and invoke COLMAP with `--no_gpu` (or `--FeatureExtraction.use_gpu 0 --FeatureMatching.use_gpu 0`). For ~100 frames at 720p, CPU SIFT + matching + bundle adjustment completes reliably in a few minutes with zero driver errors.
- **Existing Training Environment**:
  - Reuse the already-verified venv at `F:\3DGS\gaussian-splatting\.venv` (`Python 3.10.22`, `torch 2.1.2+cu118`, `diff-gaussian-rasterization`, `simple-knn`).
  - **DO NOT** reinstall PyTorch or upgrade CUDA/NumPy inside `.venv`. If a lightweight video-reading package (e.g. `imageio-ffmpeg` or `opencv-python-headless` compatible with `numpy<2`) is needed, or a portable `ffmpeg.exe` under `F:\3DGS\tools\ffmpeg\`, keep it isolated and verify `torch`/`diff_gaussian_rasterization`/`simple_knn` still import cleanly afterward.
- **Git & Directory Hygiene**:
  - Put portable binaries in `F:\3DGS\tools\` (e.g., `F:\3DGS\tools\colmap\`, `F:\3DGS\tools\ffmpeg\`).
  - Put extracted frames & COLMAP outputs in `F:\3DGS\datasets\custom_video\`.
  - Put 3DGS training outputs in `F:\3DGS\gaussian-splatting\output\custom_video\`.
  - Put helper scripts / logs / provenance in `F:\3DGS\repro_work\video_to_3dgs\`.
  - Keep `F:\3DGS\liteviz-gs\` Git-clean: only write the concise validation report `docs/VIDEO_TO_3DGS_VALIDATION.md`, lightweight summary figures/CSVs under `docs/video_repro/`, and synced structure docs (no `.mp4`, no `.ply`, no raw frames, no COLMAP binaries inside `liteviz-gs/`).

---

## 2. Step-by-Step Execution Plan

### Phase 1: Inspect Video & Prepare Portable Tools (`F:\3DGS\tools\`)
1. Download portable **Windows no-CUDA COLMAP** into `F:\3DGS\tools\colmap\` (verify `colmap.bat` or `bin/colmap.exe -h` runs cleanly).
2. Obtain either portable `ffmpeg.exe` + `ffprobe.exe` into `F:\3DGS\tools\ffmpeg\` OR install `opencv-python-headless` (pinned to preserve `numpy<2`) / `imageio-ffmpeg` for decoding `F:\3DGS\video\ee5306e7a7fb19e8ab0b32b26be430bf.mp4`.
3. Probe the input video and record exact metadata: codec, display width × height (**respecting MP4 rotation matrix!**), FPS, total duration (`~56.90 s`), and total frame count (`~1,707`).

### Phase 2: Sharp Frame Extraction (`F:\3DGS\datasets\custom_video\input\`)
1. From the ~56.9 s video, select **~100–120 evenly distributed, sharp frames**:
   - Recommended strategy: divide the video into ~100–120 equal time buckets (~0.5 s per bucket) and pick the **sharpest frame (highest Laplacian variance)** within each bucket, respecting MP4 rotation metadata so every extracted frame is upright!
   - If native resolution exceeds 1280px on the long edge, resize proportionally to long edge <= 1280px (keep 720p native if already <= 1280px).
   - Save upright frames as clean sequential JPG/PNG (`frame_0001.jpg`, ...) in `F:\3DGS\datasets\custom_video\input\`.
   - Record frame count, resolution, and blur-score stats; visually sanity-check 3–4 extracted frames (start / middle / end) to confirm they are upright and uncorrupted.

### Phase 3: COLMAP SfM Reconstruction + Z-Up Orientation Alignment
1. Run COLMAP SfM on `F:\3DGS\datasets\custom_video`:
   - Camera model: `OPENCV` (or `SIMPLE_RADIAL`) with **single shared camera** (`--ImageReader.single_camera 1`) since all frames come from one phone lens.
   - Feature extraction (`--SiftExtraction.use_gpu 0` / `--FeatureExtraction.use_gpu 0`).
   - Matching: use **sequential matcher with loop detection** OR **exhaustive matcher** (for ~100–120 frames, exhaustive matching on CPU takes only ~1–2 min and handles 360° loop closure cleanly!).
   - Mapping (`colmap mapper`) → produces `distorted/sparse/0` (verify registration rate: target **>= 85%** of frames registered in the main component; if multiple sub-models exist, pick the largest connected component and document the exact registered/total ratio).
   - Image undistortion (`colmap image_undistorter`) → produces pinhole `images/` + `sparse/0/` compatible with official `gaussian-splatting`.
2. **CRITICAL — Align COLMAP World Frame to Z-Up BEFORE Training**:
   - Standard COLMAP worlds follow camera 0's `Y-down, Z-forward` frame, which makes the resulting `.ply` appear tilted or upside-down inside `liteviz-gs` (`CONVERSION_MODE == 1` expects **Z-up**).
   - Before running `train.py`, apply a rigid SE(3) / similarity alignment to the undistorted COLMAP `sparse/0` (`images.bin` / `points3D.bin`, or via `colmap model_orientation_aligner` + rigid transform script saved in `F:\3DGS\repro_work\video_to_3dgs\align_colmap_zup.py`):
     - Compute the average camera-up direction across all registered cameras (`-R^T * [0, 1, 0]^T` in COLMAP world space) and rotate the world frame so average camera-up aligns with **`+Z`**, keeping right-handedness ($\det(R) = +1$).
     - Translate the sparse point cloud median/centroid to the origin `(0, 0, 0)` (optional scale normalization only if extreme; rigid SE(3) preserves metric camera intrinsics/baselines cleanly).
     - Verify reprojection error remains identical (within floating-point precision) after the rigid transform, and save a backup of the raw unaligned `sparse/0_raw`!
   - Why before training? Because learning `SH 0~3` directly in the Z-up world frame ensures 100% physically exact view-dependent shading AND makes `liteviz-gs` display the real-world object **upright and centered** out of the box!

### Phase 4: Official 3DGS Training & Evaluation (4 GB VRAM Safe)
1. Train on `F:\3DGS\datasets\custom_video` using `F:\3DGS\gaussian-splatting\.venv`:
   - Output directory: `F:\3DGS\gaussian-splatting\output\custom_video`
   - **IMPORTANT**: Do **NOT** pass `--white_background` (real-world video has real opaque backgrounds, not transparent Blender alpha).
   - Always pass `--eval --data_device cpu` (4 GB VRAM protection). Use `-r 1` if resolution <= 1280×720 and peak VRAM stays safely under 3.5 GB; fall back to `-r 2` only if OOM occurs, and record exact training resolution.
   - Save intermediate & final checkpoints: `--iterations 30000 --test_iterations 7000 15000 30000 --save_iterations 7000 30000`.
   - Log wall time, Gaussian counts, and peak VRAM (`allocated / reserved`) to `output/custom_video/train.log`.
2. Run official `render.py` (`--skip_train`, iterations `7000` and `30000`) and `metrics.py` on the held-out 1/8 test views to measure real **PSNR, SSIM, and LPIPS**.
3. Save a crisp multi-view visual comparison figure (Ground Truth vs 7k vs 30k on 3 representative held-out test views) to `F:\3DGS\liteviz-gs\docs\video_repro\custom_video_test_comparison.png`.

### Phase 5: Closed-Loop Dual-Backend Verification in `liteviz-gs`
1. Run `F:\3DGS\liteviz-gs\build\Release\viewer.exe` in automated `--benchmark` mode on our real-world video reconstruction (`iteration_7000` and `iteration_30000`):
   ```powershell
   F:\3DGS\liteviz-gs\build\Release\viewer.exe F:\3DGS\gaussian-splatting\output\custom_video\point_cloud\iteration_30000\point_cloud.ply --benchmark F:\3DGS\gaussian-splatting\output\viewer\custom_video_30000
   ```
2. Visually inspect the rendered OpenGL vs CUDA comparison screenshot (`docs/video_repro/custom_video_30000_backends.png`) to confirm:
   - Scene renders **upright, centered, and recognizable**;
   - Both OpenGL (Instanced) and CUDA (Tile-Based) match cleanly (record FPS, frame ms, GPU ms, and backend parity PSNR/MAE).
3. Also verify interactive UI / `Sampling Ratio = 1.0` stays well within 4 GB VRAM.

### Phase 6: Write Validation Report & Sync Project Structure Docs (REQUIRED)
1. Create `F:\3DGS\liteviz-gs\docs\VIDEO_TO_3DGS_VALIDATION.md` documenting:
   - Source video specs, sharp frame extraction stats, COLMAP registration rate & Z-up alignment verification;
   - 3DGS training metrics (`7,000` vs `30,000` iter): Gaussian count, `.ply` size, training time, peak VRAM, held-out test **PSNR / SSIM / LPIPS**;
   - `liteviz-gs` dual-backend benchmark table & embedded visual comparison images from `docs/video_repro/`;
   - Exact one-liner PowerShell command to launch the live classroom Demo.
2. **Sync project-structure documentation files** if any new folders, tools, or docs were added:
   - `F:\3DGS\README.md` (add `custom_video` entry & link to `VIDEO_TO_3DGS_VALIDATION.md`)
   - `F:\3DGS\AGENTS.md` (ensure `tools/`, `datasets/custom_video/`, `repro_work/video_to_3dgs/` are accurately listed under Layout & Hygiene)
   - `F:\3DGS\liteviz-gs\README.md` & `F:\3DGS\liteviz-gs\AGENTS.md` (add link to `docs/VIDEO_TO_3DGS_VALIDATION.md` and keep docs list completely synced)

---

## 3. Acceptance Criteria

1. Portable no-CUDA COLMAP + frame extractor work cleanly on this machine without touching system CUDA/driver or breaking `gaussian-splatting/.venv`.
2. COLMAP registers >= 85% of extracted frames into a single undistorted `sparse/0` model and aligns cleanly to **Z-up** (verified zero reprojection degradation).
3. `output/custom_video` completes 30,000 iterations on RTX 3050 4GB with zero CUDA/OOM errors and produces valid `iteration_7000` and `iteration_30000` `.ply` files + held-out test `PSNR / SSIM / LPIPS`.
4. `iteration_30000/point_cloud.ply` loads cleanly in `liteviz-gs\build\Release\viewer.exe`, renders upright & recognizable on **both OpenGL and CUDA backends**, and passes `--benchmark` parity & FPS validation.
5. All workspace & repository structure docs (`F:\3DGS\README.md`, `F:\3DGS\AGENTS.md`, `F:\3DGS\liteviz-gs\README.md`, `F:\3DGS\liteviz-gs\AGENTS.md`) are updated and accurate; `liteviz-gs` Git repo contains zero `.mp4`, `.ply`, raw frames, or binary tools.
