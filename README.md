# Video Reframer — Intelligent Multi-Ratio Video Reframing

> Automatically convert landscape videos into vertical, portrait, and square formats while keeping important subjects in frame and preserving synchronized audio.

## Overview

**Video Reframer** is a Python-based intelligent video reframing system inspired by Multi-Ratio Video Resizing (MRVR) concepts.

It takes a landscape **16:9 video with audio** and creates reframed versions in:

- **9:16** — vertical format
- **4:5** — portrait format
- **1:1** — square format

Instead of applying a fixed center crop, the system analyzes video shots, detects faces, people, and salient objects, and calculates crop positions intended to keep important subjects visible. It also supports audio-visual active-speaker detection in Advanced mode and applies shot-aware smoothing to make camera movement more natural.

## Key Features

- **Multiple output aspect ratios:** 9:16, 4:5, and 1:1.
- **Shot boundary detection:** Uses PySceneDetect's `ContentDetector`, with an HSV histogram fallback.
- **Face and object detection:** Combines MediaPipe BlazeFace, YOLOv8n, and an OpenCV Haar cascade fallback.
- **Distant-face refinement:** Searches for faces inside upper-body regions of detected person boxes.
- **Active-speaker detection:** Combines audio energy with visual mouth movement.
- **Subject tracking:** Links detections across frames using IoU and normalized centroid distance with Hungarian assignment.
- **Saliency-based cropping:** Prioritizes active speakers, faces, people, and salient objects.
- **Multi-subject framing:** Attempts to keep multiple subjects in the crop when they fit.
- **Smooth crop movement:** Supports deadband hysteresis, EMA, 1D Kalman filtering, and Savitzky–Golay filtering.
- **Shot-aware smoothing:** Keeps crop smoothing within shot boundaries so that camera movement does not continue across hard cuts.
- **Synchronized audio rendering:** Uses FFmpeg to encode video and mux the original audio.
- **Comparison and evaluation:** Can generate center-crop comparisons and benchmark reframing quality.

## System Architecture

The project follows a seven-stage processing pipeline:

```text
Input video (16:9 + audio)
          |
          v
1. Shot Boundary Detection
          |
          v
2. Multi-Modal Subject Detection
          |
          v
3. Audio-Visual Active Speaker Detection
          |
          v
4. Per-Shot Subject Tracking
          |
          v
5. Saliency & Intelligent Crop Solver
          |
          v
6. Shot-Aware Temporal Smoothing
          |
          v
7. Synchronized Rendering & Benchmarking
          |
          v
Reframed videos (9:16 / 4:5 / 1:1)
```

### 1. Shot Boundary Detection

The video is divided into contiguous shot intervals represented by `[start_frame, end_frame)`.

- Primary method: PySceneDetect `ContentDetector`.
- Fallback method: HSV histogram differences.

### 2. Multi-Modal Subject Detection

Detection is performed at a configurable frame interval (`detect_stride`).

- MediaPipe FaceDetector (BlazeFace) detects faces.
- YOLOv8n detects objects from COCO classes.
- `SALIENT_COCO_WEIGHTS` assigns importance weights to selected object classes.
- Face detection is also applied inside upper-body regions of YOLO person detections to help find distant faces.
- OpenCV Haar cascade is available as a face-detection fallback.

### 3. Audio-Visual Active Speaker Detection

This stage estimates whether a detected face belongs to the person currently speaking.

- FFmpeg extracts PCM audio.
- Per-frame RMS audio energy provides an audio activity signal.
- MediaPipe FaceLandmarker provides facial landmarks.
- Mouth Aspect Ratio (MAR) and rolling lip-motion variance describe mouth movement.
- Audio and visual signals are fused using hysteresis.

### 4. Per-Shot Subject Tracking

Detections are associated across frames using a cost matrix based on:

- Intersection over Union (IoU).
- Normalized centroid distance.
- Hungarian assignment via `scipy.optimize.linear_sum_assignment`.

The tracker tolerates brief missed detections using `track_max_missed` and resets at shot boundaries.

### 5. Saliency & Intelligent Crop Solver

Subjects are scored and prioritized in this order:

1. Active speaker
2. Face
3. Person
4. Salient object

The crop solver attempts to include multiple subjects when they fit within `multi_subject_margin`. Otherwise, it targets the highest-scoring subject, applying vertical `headroom_bias` and boundary clamping.

### 6. Shot-Aware Temporal Smoothing

Crop positions are smoothed separately inside each shot. Supported techniques include:

- Deadband hysteresis
- Exponential Moving Average (EMA)
- 1D Kalman filtering
- Bidirectional Savitzky–Golay filtering

A per-frame pan-velocity clamp limits sudden crop movement. Smoothing does not carry camera movement across hard cuts.

### 7. Synchronized Rendering & Benchmarking

FFmpeg receives cropped frames through a pipe and encodes the output using `libx264` and `yuv420p`. The original audio is muxed using AAC.

The project can also create side-by-side comparison videos with debug bounding-box overlays and evaluate the AI reframing method against a baseline center crop.

## Execution Modes

| Mode | Description |
|---|---|
| `mvp` | Faster execution using EMA smoothing. Does not use subject tracking or active-speaker detection. |
| `advanced` | Full pipeline with subject tracking, audio-visual active-speaker fusion, and Savitzky–Golay smoothing. |

## Technology Stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| Video processing | OpenCV, FFmpeg, `ffmpeg-python` |
| Shot detection | PySceneDetect |
| Face detection and landmarks | MediaPipe |
| Object detection | Ultralytics YOLOv8n |
| Fallback face detection | OpenCV Haar cascade |
| Numerical processing | NumPy |
| Tracking and optimization | SciPy, Hungarian algorithm |
| Smoothing | SciPy signal processing |
| Web interface | Streamlit |
| Command-line interface | `argparse` |
| Testing | `pytest` |

## Project Structure

```text
video-reframe-project/
│
├── reframer/
│   ├── config.py              # Configuration, dataclasses, enums and weights
│   ├── shot_detector.py       # Shot and scene-cut detection
│   ├── detectors.py           # Face, person and object detection
│   ├── speaker_detector.py    # Audio-visual active-speaker detection
│   ├── tracker.py             # Per-shot subject tracking
│   ├── saliency.py             # Subject scoring and crop calculation
│   ├── smoothing.py            # Crop trajectory smoothing
│   ├── renderer.py             # Video rendering and comparison output
│   ├── benchmark.py            # Reframing evaluation and metrics
│   └── pipeline.py             # Main pipeline orchestration
│
├── scripts/
│   ├── download_models.py      # Downloads required MediaPipe model files
│   └── generate_synthetic_tests.py
│                               # Generates a synthetic multi-shot test video
│
├── tests/                      # Pytest test suite
├── learning/                   # Educational lessons and glossary
│   ├── GLOSSARY.md
│   └── edu_app.py
│
├── models/                     # Downloaded model files (created as needed)
├── main.py                     # Command-line entry point
├── app.py                      # Streamlit dashboard
├── ARCHITECTURE.md
└── README.md
```

## Getting Started

### Prerequisites

Install or make available:

- Python
- FFmpeg
- The Python packages used by the project
- Model files required by the detection components

> The exact Python version and dependency pins should be taken from the project's dependency files, if present.

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd video-reframe-project
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

**Windows**
```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

If the repository contains a dependency file, install from that file. For example:

```bash
pip install -r requirements.txt
```

If no dependency file is present yet, create one from the project's actual environment before publishing the repository. This README intentionally does not guess package versions.

### 4. Download model files

```bash
python scripts/download_models.py
```

The model setup described by the project includes:

- `blaze_face_short_range.tflite`
- `face_landmarker.task`
- `yolov8n.pt`

The download script is documented as downloading the MediaPipe model files. Confirm how `yolov8n.pt` is obtained in the current project setup.

### 5. Check the command-line options

```bash
python main.py --help
```

The CLI exposes options including:

- `--ratios`
- `--mode`
- `--smoothing`
- `--stride`
- `--no-yolo`
- `--no-comparison`

Use the help output for the exact positional arguments and accepted values supported by your current version.

### 6. Launch the Streamlit application

```bash
streamlit run app.py
```

The dashboard supports video upload, preview, side-by-side playback, and benchmark metrics.

## Generate a Synthetic Test Video

The project includes a script for generating a synthetic multi-shot 16:9 MP4 with audio:

```bash
python scripts/generate_synthetic_tests.py
```

The documented output location is:

```text
outputs/demo_inputs/multi_shot_demo.mp4
```

Use this video to exercise the pipeline without starting with your own footage.

## Testing

Run the test suite from the project root:

```bash
pytest
```

The test suite covers the main project areas, including:

- Shot detection
- Face, object, and speaker detection
- Subject tracking
- Saliency and crop smoothing
- Pipeline integration and benchmarking

## Benchmarking

The benchmark module evaluates AI reframing against a baseline center-crop method.

| Metric | What it evaluates |
|---|---|
| Face Retention Rate | Whether detected faces remain sufficiently inside the crop, using IoA ≥ 0.5 as the stated threshold |
| Subject Visibility Score | How well important subjects remain visible |
| Intra-shot Jerk / Smoothness | How smoothly the crop moves within a shot |
| Effective FPS | Processing throughput |

Comparison videos can include debug bounding-box overlays to help inspect detection and crop behavior.

## Learning the Codebase

The `learning/` directory contains educational modules covering the project, from the overview through benchmarking and testing. It also includes:

- `learning/GLOSSARY.md` — explanations of the technical terminology used in the project.
- `learning/edu_app.py` — educational application.

For understanding the implementation, a useful reading order is:

1. `reframer/config.py`
2. `reframer/shot_detector.py`
3. `reframer/detectors.py`
4. `reframer/speaker_detector.py`
5. `reframer/tracker.py`
6. `reframer/saliency.py`
7. `reframer/smoothing.py`
8. `reframer/renderer.py`
9. `reframer/benchmark.py`
10. `reframer/pipeline.py`
11. `main.py` and `app.py`



