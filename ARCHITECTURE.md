# Intelligent Multi-Ratio Video Reframer — Architecture & Implementation Plan

> **Disclaimer:** This system is an independent open-source implementation **inspired by** concepts from Netflix's Multi-Ratio Video Resizing (MRVR) research. It does not reproduce Netflix's proprietary internal models, studio metadata pipelines, or production infrastructure.

---

## 1. High-Level Architecture

The system converts landscape source videos (e.g., 16:9) into vertical (`9:16`), portrait (`4:5`), and square (`1:1`) outputs by partitioning video into editorial shots, detecting and tracking key subjects (faces, active speakers, people, salient objects), computing an optimal per-frame crop window, applying shot-aware temporal smoothing, and rendering synchronized video + audio via FFmpeg.

```
Source Video (16:9 + Audio)
   │
   ├──► [1. Shot Detection] (PySceneDetect ContentDetector + Cut Histogram Fallback)
   │         └─► Shot Boundaries [start_frame, end_frame)
   │
   ├──► [2. Multi-Modal Subject Detection] (Frame-strided + keyframe interpolation)
   │         ├─► MediaPipe FaceDetector (BlazeFace) / OpenCV Haar Fallback
   │         └─► YOLOv8n (PyTorch / Ultralytics) -> Person & Salient Object Boxes
   │
   ├──► [3. Active Speaker Detection] (Visual + Audio Fusion)
   │         ├─► MediaPipe FaceLandmarker -> Mouth Aspect Ratio (MAR) & lip variance
   │         └─► FFmpeg Audio PCM -> Per-frame RMS / Voice Activity Detection (VAD)
   │
   ├──► [4. Per-Shot Subject Tracking] (Hungarian IoU + Centroid Assignment)
   │         └─► Persistent Track IDs, smoothed positions, velocities (reset on cuts)
   │
   ├──► [5. Intelligent Crop Solver] (Saliency + Framing Rules)
   │         ├─► Priority scoring: Active Speaker > Faces > Persons > Salient Objects
   │         ├─► Multi-subject containment when close; dominant-lock when far apart
   │         └─► Headroom / upper-third bias & valid boundary clamping
   │
   ├──► [6. Shot-Aware Temporal Smoothing]
   │         ├─► Hard-cut snapping at shot boundaries (zero cross-cut pan)
   │         └─► Deadband hysteresis + Bidirectional Savitzky-Golay / Kalman + velocity clamp
   │
   └──► [7. Synchronized Renderer & Benchmark]
             ├─► FFmpeg H.264 video pipe + original AAC audio muxing
             ├─► Annotated debug preview & side-by-side comparison video
             └─► Quantitative Benchmark vs. Center Crop (Face Retention, Visibility, Smoothness, Time)
```

---

## 2. Module Responsibilities

| Module | Responsibility | Key Libraries |
|---|---|---|
| `reframer/config.py` | Target aspect ratios (`9:16`, `4:5`, `1:1`), scoring weights, smoothing/tracking hyperparameters, `ReframeMode` (`mvp` vs `advanced`). | `dataclasses` |
| `reframer/shot_detector.py` | Detects scene cuts (`ContentDetector` via PySceneDetect, plus a deterministic pixel/HSV histogram fallback for headless/synthetic edge cases). Guarantees contiguous non-overlapping `[start, end)` shot intervals. | `scenedetect`, `cv2` |
| `reframer/detectors.py` | Runs MediaPipe `FaceDetector` (with OpenCV Haar fallback) and Ultralytics `YOLOv8n` (`torch`) to extract normalized/pixel bounding boxes with class labels and confidence scores. Supports configurable stride for speed. | `mediapipe`, `ultralytics`, `torch`, `cv2` |
| `reframer/speaker_detector.py` | Extracts audio via `ffmpeg` to compute per-frame normalized RMS speech activity; runs MediaPipe `FaceLandmarker` on face crops/frames to compute Mouth Aspect Ratio (MAR) and rolling lip motion variance; fuses both signals with speaker hysteresis. | `mediapipe`, `ffmpeg`, `numpy` |
| `reframer/tracker.py` | Associates detections frame-to-frame inside each shot using `scipy.optimize.linear_sum_assignment` on IoU + normalized distance cost. Handles brief occlusions (`max_missed_frames`) and resets cleanly at shot cuts. | `scipy`, `numpy` |
| `reframer/saliency.py` | Computes exact crop dimensions `(crop_w, crop_h)` for the target ratio, ranks tracked subjects, attempts multi-subject framing if subjects fit comfortably inside the crop, otherwise locks on the highest-scoring subject with headroom bias. | `numpy` |
| `reframer/smoothing.py` | Suppresses micro-jitter via deadband hysteresis, applies zero-phase bidirectional Savitzky-Golay (or Kalman/EMA in streaming/MVP mode) per shot, and clamps maximum pan velocity. Never smooths across a shot cut. | `scipy.signal`, `numpy` |
| `reframer/renderer.py` | Streams cropped frames into `ffmpeg` (`libx264`, `yuv420p`) while copying/encoding the original audio stream (`-map 1:a? -c:a aac -shortest`). Also generates side-by-side comparison videos and annotated debug overlays. | `ffmpeg`, `cv2`, `subprocess` |
| `reframer/pipeline.py` | Orchestrates the full pipeline (`MVP` fast mode and `Advanced` full-AI mode), records per-frame telemetry (`CropPlan`), and invokes progress callbacks for CLI/UI. | All `reframer.*` |
| `reframer/benchmark.py` | Evaluates AI Reframing against baseline Center Cropping across: (1) Face Retention Rate, (2) Subject Visibility Score, (3) Crop Smoothness (pan velocity & jerk), and (4) Processing Time & Effective FPS. | `numpy` |
| `app.py` | Streamlit web application: upload MP4/MOV/MKV, select target aspect ratios & mode, run reframing, inspect timeline/annotated preview, compare Center vs. AI side-by-side, inspect benchmark charts, and download outputs. | `streamlit` |

---

## 3. Progressive Implementation Plan

1. **Phase 1 — Working MVP**:
   - Config, shot detection, face + YOLO person/object detection, basic intelligent crop solver, EMA per-shot smoothing, FFmpeg audio-synchronized rendering, and unit tests.
2. **Phase 2 — Advanced Features**:
   - Audio-visual active speaker detection (FaceLandmarker MAR + audio RMS fusion), Hungarian IoU+centroid multi-subject tracker, multi-subject vs. dominant-subject framing heuristics, bidirectional Savitzky-Golay + deadband + velocity-clamped smoother, and unit tests.
3. **Phase 3 — UI, Comparison & Benchmarking**:
   - Quantitative benchmark module comparing AI Reframed vs. Center Crop, synthetic multi-shot test video generator (with moving faces, off-center subjects, speaking mouth motion, and audio), Streamlit dashboard (`app.py`), CLI (`main.py`), and end-to-end validation.
