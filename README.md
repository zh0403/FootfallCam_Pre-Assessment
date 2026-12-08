# Overhead Staff Identification & Coordinate Tracking

A cross-platform, three-stage computer vision pipeline for identifying retail staff wearing monochrome "piano-key" name tags from 90-degree top-down overhead CCTV footage and outputting continuous frame-by-frame `(x, y)` coordinates, presence intervals, annotated video, and diagnostic visualizations.

Designed for zero-configuration generalization to unseen top-down camera installations on **Windows (NVIDIA CUDA / CPU)** and **macOS Apple Silicon (MPS / CoreML / CPU)**.

---

## Architecture Overview

```text
Input Top-Down Video (.mp4)
            │
            ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 1 — Overhead Person Detection & Tracking (src/tracker.py)         │
│  • YOLO11s COCO person-only detection (FP16 on CUDA, FP32 on MPS/CPU)   │
│  • Batched 4-Way Rotational TTA (0°, 90°, 180°, 270°) + inverse-box NMS │
│  • ByteTrack MOT with dynamic FPS + aspect-preserving 256×256 ROI crop  │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ TrackObservation + 256×256 Letterbox ROI
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 2 — Staff Name-Tag Verifier (src/tag_verifier.py)                 │
│  • Distilled YOLO11n single-class ONNX model (models/tag_verifier.onnx) │
│  • Adaptive stride (stride=2 until first track hit, then stride=1)      │
│  • Dual-view LAB-CLAHE + gamma darkening fallback for bright/white tops │
│  • Camera-agnostic geometric sanity guard (size, aspect, torso inset)   │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Per-Frame TagDetection (prob + frame box)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 3 — Temporal Evidence Fusion & Output Export (src/temporal_fusion)│
│  • Stride-safe sliding-window Bayesian log-odds (45-frame window)       │
│  • Full-track back-propagation + internal short-gap interpolation       │
│  • Cross-track nadir stitching (<= 18 frames, speed-gated)              │
│  • Exports CSV, JSON, annotated MP4, 300-DPI charts, and PNG keyframes  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Key Engineering Innovations

1. **4-Way Rotational TTA for 90° Top-Down Symmetry**: Standard COCO person detectors exhibit strong upright orientation bias and often drop people walking upside-down in the lower half of an overhead frame. Stage 1 runs a single batched 4-orientation forward pass (`0°`, `90° CW`, `180°`, `270° CW`) with FP16 half-precision on CUDA, maps boxes analytically back to native frame coordinates, and fuses duplicates via class-agnostic NMS.
2. **Synthetic + Gemini VLM Teacher → Distilled `YOLO11n` ONNX Student**: Stage 2 combines procedural zero-leakage overhead piano-key synthesis (`src/synthetic.py`) with Gemini Vision VLM teacher auto-annotation (`scripts/03_vlm_autolabel.py`) to distill a lightweight `256×256` `YOLO11n` tag detector into a portable, pure ONNX Runtime model (`models/tag_verifier.onnx`).
3. **Dual-View Light-Shirt CLAHE Contrast-Inversion Recovery**: Under bright overhead lighting, white badge backgrounds blend into white/light shirts and wash out the dark piano-key teeth. When the raw RGB view misses on a high-luminance central torso crop (75th-percentile CIE LAB `L >= 140`), Stage 2 automatically triggers a LAB-CLAHE + gentle gamma-darkening fallback pass (`gamma=1.35`) under the exact same geometric sanity guard—boosting light-shirt recall with zero retraining.
4. **Camera-Agnostic Geometric Sanity Guard**: Every Stage 2 candidate box must satisfy scale-relative ROI size bounds (`4%–25%`), aspect-ratio bounds (`0.45–2.30`), and strict containment within an inset person torso box (`5%` margin), eliminating desk clutter, floor tiles, and boundary slivers across any camera mounting height or resolution.
5. **Sliding-Window Log-Odds + Adaptive Stride + Nadir Stitching**: Stage 3 evaluates each track over a 45-frame sliding window so sparse false glitches on long stationary customer tracks never accumulate, while brief walking staff passes confirm reliably. Unevaluated strided frames do not inject false negative decay, and a speed-gated cross-track nadir stitcher bridges brief `<= 18`-frame detection dropouts directly beneath the 90° camera optical axis.

---

## Environment Setup

### Windows (PowerShell — CUDA GPU or CPU)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Note:** On NVIDIA CUDA workstations, install a CUDA-enabled PyTorch wheel and `onnxruntime-gpu` if not already present. The pipeline automatically selects `cuda` → `mps` → `cpu` for Stage 1 and `CUDAExecutionProvider` → `CoreMLExecutionProvider` → `CPUExecutionProvider` for Stage 2.

### macOS Apple Silicon (MPS / CoreML / CPU)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Live Interview Demo Command

Run the complete end-to-end 3-stage pipeline on any unseen 90-degree top-down test video with a single command:

```bash
python scripts/run_pipeline.py --video <path_to_test_video.mp4> --out-dir outputs/demo
```

### Useful Runtime Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--video` | *(required)* | Path to input overhead `.mp4` video |
| `--out-dir` | `outputs/final` | Destination directory for all outputs |
| `--log-odds-threshold` | `4.0` | Stage 3 sliding-window peak log-odds threshold for confirming staff tracks |
| `--min-peak-prob` | `0.60` | Minimum peak Stage 2 tag confidence required to confirm a staff track |
| `--min-travel-px` | `40.0` | Minimum centroid bounding-span displacement in pixels (`0` for stationary-staff camera setups) |
| `--tag-stride` | `2` | Adaptive Stage 2 stride before a track's first tag hit (switches to `1` after hit) |
| `--max-stitch-gap` | `18` | Maximum frame gap for cross-track nadir stitching (`0` disables) |
| `--no-light-clahe` | `False` | Disable dual-view LAB-CLAHE light-shirt fallback |
| `--no-tta` | `False` | Disable 4-way rotational TTA (faster single-view Stage 1) |
| `--no-video` | `False` | Skip Pass 2 annotated MP4 rendering for fast headless runs |

> **Stationary-Staff Camera Override:** By default, `--min-travel-px 40.0` filters out static edge-of-frame ghost detections and seated background tracks in corridor/aisle cameras. When evaluating unseen videos where store staff remain stationary (e.g., behind a checkout counter or service desk), disable the displacement gate via `--min-travel-px 0`:
>
> ```bash
> python scripts/run_pipeline.py --video <path_to_counter_video.mp4> --out-dir outputs/demo --min-travel-px 0
> ```

---

## Offline Training, VLM Auto-Annotation & Verification

```bash
# 1. Stage 1 diagnostic tracking & ROI crop export
python scripts/01_diagnose_tracking.py --video <path_to_video.mp4> --out-dir outputs/diagnostics

# 2. Procedural synthetic piano-key dataset generation
python scripts/02_generate_synthetic_tags.py --out-dir outputs/datasets/synthetic_tags

# 3. Optional Gemini Vision VLM teacher auto-annotation (requires GEMINI_API_KEY in .env)
python scripts/03_vlm_autolabel.py --crops-dir outputs/diagnostics/crops --ref-tag data/raw/tag_ref.png

# 4. Train Stage 2 YOLO11n student & export verified ONNX weights
python scripts/04_train_tag_detector.py --data outputs/datasets/synthetic_tags/data.yaml --export-path models/tag_verifier.onnx

# 5. Static lint & full unit test verification gate
ruff check src scripts tests && pytest -q
```

---

## Output Artifact Reference

Running `scripts/run_pipeline.py` writes the following deliverables to `--out-dir`:

| Artifact | Description |
| :--- | :--- |
| `staff_frames.csv` | Frame-by-frame table (`frame_idx`, `timestamp_sec`, `staff_present`, `track_id`, `x`, `y`, `tag_prob`, `interpolated`) |
| `staff_summary.json` | Machine-readable run metadata, confirmed `staff_tracks`, stitched `staff_frame_intervals`, runtime FPS, and per-frame staff detections |
| `annotated_output.mp4` | Rendered top-down video with HUD overlay, grey non-staff boxes, green confirmed staff boxes, cyan tag boxes, and fading trajectory trails |
| `staff_presence_timeline.png` | 300-DPI chart comparing raw Stage 2 tag confidence against Stage 3 temporally fused staff intervals and bridged frames |
| `staff_trajectory_2d.png` | 300-DPI 2D overhead corridor trajectory overlaid on a temporal-median background frame |
| `keyframes/` | Up to 4 representative annotated PNGs (`keyframe_upper_staff.png`, `keyframe_lower_staff.png`, `keyframe_light_shirt.png`, `keyframe_nadir_bridged.png`) |
