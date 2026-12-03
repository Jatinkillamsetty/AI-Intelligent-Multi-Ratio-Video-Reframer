"""Download and verify pretrained MediaPipe and YOLO models for video reframing."""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

MODEL_URLS = {
    "blaze_face_short_range.tflite": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
}


def download_models(models_dir: Path = MODELS_DIR) -> dict[str, Path]:
    """Download required MediaPipe task/tflite models if not already present."""
    models_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    for filename, url in MODEL_URLS.items():
        dest = models_dir / filename
        if dest.exists() and dest.stat().st_size > 1024:
            print(f"[ok] {filename} already exists ({dest.stat().st_size:,} bytes)")
            paths[filename] = dest
            continue

        print(f"[download] Fetching {filename}...")
        tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp_dest, "wb") as out:
            shutil.copyfileobj(resp, out)
        tmp_dest.replace(dest)
        print(f"[ok] Saved {filename} ({dest.stat().st_size:,} bytes)")
        paths[filename] = dest

    yolo_path = models_dir / "yolov8n.pt"
    if yolo_path.exists():
        print(f"[ok] yolov8n.pt already exists ({yolo_path.stat().st_size:,} bytes)")
    else:
        print("[info] yolov8n.pt not found locally; Ultralytics will auto-download on first run.")
    paths["yolov8n.pt"] = yolo_path
    return paths


if __name__ == "__main__":
    download_models()
