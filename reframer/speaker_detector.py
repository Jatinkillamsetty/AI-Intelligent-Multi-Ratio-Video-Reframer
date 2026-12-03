"""Audio-visual active speaker detection using MediaPipe FaceLandmarker and FFmpeg."""

from __future__ import annotations

import subprocess
import tempfile
import wave
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from reframer.config import DEFAULT_MODELS_DIR, Detection

UPPER_INNER_LIP = 13
LOWER_INNER_LIP = 14
LEFT_MOUTH_CORNER = 78
RIGHT_MOUTH_CORNER = 308


def extract_frame_audio_energy(
    video_path: str | Path,
    fps: float,
    total_frames: int,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Compute per-frame normalized audio RMS energy [0, 1] using FFmpeg.

    Returns an array of zeros if the source video has no audio track.
    """
    if total_frames <= 0 or fps <= 0:
        return np.zeros(max(1, total_frames), dtype=np.float32)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "wav",
            tmp_wav.name,
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0 or not Path(tmp_wav.name).exists():
            return np.zeros(total_frames, dtype=np.float32)

        try:
            with wave.open(tmp_wav.name, "rb") as wf:
                n_frames = wf.getnframes()
                if n_frames == 0:
                    return np.zeros(total_frames, dtype=np.float32)
                raw = wf.readframes(n_frames)
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception:
            return np.zeros(total_frames, dtype=np.float32)

    if samples.size == 0:
        return np.zeros(total_frames, dtype=np.float32)

    samples_per_frame = sample_rate / fps
    energies = np.zeros(total_frames, dtype=np.float32)
    for i in range(total_frames):
        s_idx = int(i * samples_per_frame)
        e_idx = int((i + 1) * samples_per_frame)
        if s_idx >= samples.size:
            break
        chunk = samples[s_idx : max(s_idx + 1, min(e_idx, samples.size))]
        energies[i] = float(np.sqrt(np.mean(chunk * chunk)))

    peak = float(np.percentile(energies, 95)) if np.any(energies > 0) else 0.0
    if peak > 1e-6:
        energies = np.clip(energies / peak, 0.0, 1.0)
    return energies


def compute_mouth_aspect_ratio(landmarks: list) -> float:
    """Compute inner-lip Mouth Aspect Ratio (MAR) from MediaPipe face landmarks."""
    if len(landmarks) <= RIGHT_MOUTH_CORNER:
        return 0.0
    up = landmarks[UPPER_INNER_LIP]
    lo = landmarks[LOWER_INNER_LIP]
    le = landmarks[LEFT_MOUTH_CORNER]
    ri = landmarks[RIGHT_MOUTH_CORNER]

    vert = float(np.hypot(up.x - lo.x, up.y - lo.y))
    horiz = float(np.hypot(le.x - ri.x, le.y - ri.y))
    return vert / (horiz + 1e-6)


class ActiveSpeakerDetector:
    """Scores face detections for active speech by fusing lip motion and audio energy."""

    def __init__(
        self,
        models_dir: Path = DEFAULT_MODELS_DIR,
        history_len: int = 8,
        min_speaker_score: float = 0.22,
    ) -> None:
        self.history_len = history_len
        self.min_speaker_score = min_speaker_score
        self._landmarker: Optional[vision.FaceLandmarker] = None
        self._mar_history: dict[int, deque[float]] = defaultdict(
            lambda: deque(maxlen=history_len)
        )
        self._last_active_key: Optional[int] = None
        self._active_hold_frames: int = 0

        model_path = Path(models_dir) / "face_landmarker.task"
        if model_path.exists():
            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                num_faces=1,
                min_face_detection_confidence=0.35,
                min_face_presence_confidence=0.35,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def reset(self) -> None:
        """Reset temporal lip-motion buffers (call at shot cuts)."""
        self._mar_history.clear()
        self._last_active_key = None
        self._active_hold_frames = 0

    def _extract_face_mar(self, frame_bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> Optional[float]:
        if self._landmarker is None:
            return None
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        if bw < 12 or bh < 12:
            return None

        pad_x = bw * 0.35
        pad_y = bh * 0.35
        rx1 = max(0, int(x1 - pad_x))
        ry1 = max(0, int(y1 - pad_y))
        rx2 = min(w, int(x2 + pad_x))
        ry2 = min(h, int(y2 + pad_y))
        if rx2 <= rx1 or ry2 <= ry1:
            return None

        roi = frame_bgr[ry1:ry2, rx1:rx2]
        rgb = np.ascontiguousarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_img)
        if not res.face_landmarks:
            return None
        return compute_mouth_aspect_ratio(res.face_landmarks[0])

    def score_detections(
        self,
        frame_bgr: np.ndarray,
        detections: list[Detection],
        audio_energy: float = 1.0,
        has_audio: bool = True,
    ) -> list[Detection]:
        """Update `speaker_score` and `is_active_speaker` on face detections in-place."""
        face_dets = [d for d in detections if d.category == "face"]
        if not face_dets:
            return detections

        best_key: Optional[int] = None
        best_score = 0.0
        scored_faces: list[tuple[int, Detection, float]] = []

        for idx, det in enumerate(face_dets):
            key = det.track_id if det.track_id is not None else (10_000 + idx)
            mar = self._extract_face_mar(frame_bgr, det.bbox)
            if mar is None:
                det.speaker_score = 0.0
                det.is_active_speaker = False
                continue

            hist = self._mar_history[key]
            hist.append(mar)
            if len(hist) >= 2:
                arr = np.asarray(hist, dtype=np.float32)
                lip_var = float(np.std(arr))
                lip_delta = float(np.mean(np.abs(np.diff(arr))))
                open_bias = float(np.clip(np.mean(arr) - 0.06, 0.0, 0.4))
                visual_score = float(np.clip(lip_var * 8.0 + lip_delta * 7.0 + open_bias * 1.2, 0.0, 1.0))
            else:
                visual_score = float(np.clip((mar - 0.08) * 1.5, 0.0, 0.4))

            if has_audio:
                audio_gate = 0.25 + 0.75 * float(np.clip(audio_energy, 0.0, 1.0))
                score = visual_score * audio_gate
            else:
                score = visual_score

            det.speaker_score = float(score)
            det.is_active_speaker = False
            scored_faces.append((key, det, score))
            if score > best_score:
                best_score = score
                best_key = key

        if best_key is not None and best_score >= self.min_speaker_score:
            if (
                self._last_active_key is not None
                and self._last_active_key != best_key
                and self._active_hold_frames > 0
            ):
                prev_match = [item for item in scored_faces if item[0] == self._last_active_key]
                if prev_match and prev_match[0][2] >= best_score * 0.78:
                    best_key = self._last_active_key
                    self._active_hold_frames -= 1
                else:
                    self._last_active_key = best_key
                    self._active_hold_frames = 5
            else:
                self._last_active_key = best_key
                self._active_hold_frames = 5

            for key, det, _ in scored_faces:
                if key == best_key:
                    det.is_active_speaker = True
                    break

        return detections

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
