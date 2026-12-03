"""Shot boundary detection using PySceneDetect with histogram fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from scenedetect import SceneManager, open_video
from scenedetect.detectors import ContentDetector

from reframer.config import Shot


def _normalize_shots(raw_cuts: list[int], total_frames: int, min_shot_frames: int) -> list[Shot]:
    """Convert sorted cut frame indices into contiguous Shot objects."""
    if total_frames <= 0:
        return []

    filtered_cuts: list[int] = [0]
    for cut in sorted(set(raw_cuts)):
        if 0 < cut < total_frames:
            if cut - filtered_cuts[-1] >= min_shot_frames and (total_frames - cut) >= min_shot_frames:
                filtered_cuts.append(cut)

    shots: list[Shot] = []
    for idx, start in enumerate(filtered_cuts):
        end = filtered_cuts[idx + 1] if idx + 1 < len(filtered_cuts) else total_frames
        if end > start:
            shots.append(Shot(index=len(shots), start_frame=start, end_frame=end))
    return shots


def detect_shots_histogram(
    video_path: str | Path,
    total_frames: Optional[int] = None,
    diff_threshold: float = 0.45,
    min_shot_frames: int = 12,
) -> list[Shot]:
    """Deterministic HSV-histogram / mean-delta fallback cut detector."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video for shot detection: {video_path}")

    prev_hist = None
    cuts: list[int] = []
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            small = cv2.resize(frame, (160, 90))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)

            if prev_hist is not None:
                bhatt = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                if bhatt >= diff_threshold:
                    cuts.append(frame_idx)
            prev_hist = hist
            frame_idx += 1
    finally:
        cap.release()

    count = total_frames if (total_frames and total_frames > 0) else frame_idx
    return _normalize_shots(cuts, count, min_shot_frames)


def detect_shots(
    video_path: str | Path,
    total_frames: Optional[int] = None,
    threshold: float = 27.0,
    min_shot_frames: int = 12,
) -> list[Shot]:
    """Detect shot boundaries using PySceneDetect ContentDetector.

    Falls back to HSV histogram comparison if PySceneDetect encounters a stream
    without reliable frame counts or fails to parse.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    if total_frames is None or total_frames <= 0:
        cap = cv2.VideoCapture(str(path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

    try:
        video = open_video(str(path))
        scene_manager = SceneManager()
        scene_manager.add_detector(
            ContentDetector(threshold=threshold, min_scene_len=max(1, min_shot_frames))
        )
        scene_manager.detect_scenes(video=video, show_progress=False)
        scene_list = scene_manager.get_scene_list()

        if not scene_list:
            return _normalize_shots([], max(1, total_frames), min_shot_frames)

        cuts = [int(start.frame_num) for start, _ in scene_list]
        last_end = int(scene_list[-1][1].frame_num)
        effective_total = max(total_frames, last_end)
        return _normalize_shots(cuts, effective_total, min_shot_frames)
    except Exception:
        return detect_shots_histogram(
            path, total_frames=total_frames, min_shot_frames=min_shot_frames
        )


def build_frame_to_shot_map(shots: list[Shot], total_frames: int) -> np.ndarray:
    """Return an int32 array mapping frame_idx -> shot.index."""
    mapping = np.zeros(max(1, total_frames), dtype=np.int32)
    for shot in shots:
        start = max(0, shot.start_frame)
        end = min(total_frames, shot.end_frame)
        if end > start:
            mapping[start:end] = shot.index
    return mapping
