"""Configuration and shared data models for the video reframer."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class ReframeMode(str, Enum):
    """Pipeline execution mode."""

    MVP = "mvp"
    ADVANCED = "advanced"


class SmoothingMethod(str, Enum):
    """Temporal smoothing algorithms."""

    EMA = "ema"
    KALMAN = "kalman"
    SAVGOL = "savgol"


ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "9:16": (9, 16),
    "4:5": (4, 5),
    "1:1": (1, 1),
}

SALIENT_COCO_WEIGHTS: dict[str, float] = {
    "person": 1.0,
    "sports ball": 0.95,
    "dog": 0.9,
    "cat": 0.9,
    "horse": 0.85,
    "bicycle": 0.75,
    "motorcycle": 0.75,
    "car": 0.7,
    "skateboard": 0.75,
    "surfboard": 0.75,
    "tennis racket": 0.75,
    "laptop": 0.65,
    "cell phone": 0.65,
    "guitar": 0.8,
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


@dataclass
class Detection:
    """Single subject detection in pixel coordinates."""

    bbox: tuple[float, float, float, float]
    label: str
    category: str
    confidence: float
    speaker_score: float = 0.0
    is_active_speaker: bool = False
    track_id: Optional[int] = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class Shot:
    """Contiguous video shot interval [start_frame, end_frame)."""

    index: int
    start_frame: int
    end_frame: int

    @property
    def length(self) -> int:
        return max(0, self.end_frame - self.start_frame)


@dataclass
class CropBox:
    """Target crop rectangle in source pixel coordinates."""

    frame_idx: int
    x: int
    y: int
    w: int
    h: int
    cx: float
    cy: float
    shot_idx: int
    reason: str = ""


@dataclass
class ReframeConfig:
    """Hyperparameters controlling detection, framing, smoothing, and rendering."""

    aspect_ratio: str = "9:16"
    mode: ReframeMode = ReframeMode.ADVANCED
    models_dir: Path = DEFAULT_MODELS_DIR

    detect_stride: int = 2
    face_confidence: float = 0.35
    yolo_confidence: float = 0.35
    enable_yolo: bool = True
    enable_active_speaker: bool = True

    shot_threshold: float = 27.0
    min_shot_frames: int = 12

    track_iou_weight: float = 0.65
    track_max_missed: int = 8

    face_priority: float = 3.0
    person_priority: float = 1.6
    object_priority: float = 1.0
    speaker_boost: float = 2.5
    headroom_bias: float = 0.08
    multi_subject_margin: float = 0.85

    smoothing_method: SmoothingMethod = SmoothingMethod.SAVGOL
    ema_alpha: float = 0.18
    deadband_ratio: float = 0.025
    max_pan_speed_ratio: float = 0.035
    savgol_window_sec: float = 1.1

    output_height: Optional[int] = None
    crf: int = 20
    preset: str = "fast"

    class_weights: dict[str, float] = field(default_factory=lambda: dict(SALIENT_COCO_WEIGHTS))

    def ratio_tuple(self) -> tuple[int, int]:
        if self.aspect_ratio not in ASPECT_RATIOS:
            raise ValueError(
                f"Unsupported aspect ratio '{self.aspect_ratio}'. "
                f"Choose from {list(ASPECT_RATIOS.keys())}."
            )
        return ASPECT_RATIOS[self.aspect_ratio]
