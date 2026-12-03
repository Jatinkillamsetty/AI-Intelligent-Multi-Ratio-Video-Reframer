"""Tests for face/object detection and audio-visual active speaker detection."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import ultralytics

from reframer.config import Detection, ReframeConfig
from reframer.detectors import SubjectDetector
from reframer.speaker_detector import (
    ActiveSpeakerDetector,
    compute_mouth_aspect_ratio,
    extract_frame_audio_energy,
)

DEMO_VIDEO = Path(__file__).resolve().parent.parent / "outputs" / "demo_inputs" / "multi_shot_demo.mp4"


def test_subject_detector_finds_faces_and_persons():
    assets = Path(ultralytics.__file__).parent / "assets"
    img = cv2.imread(str(assets / "bus.jpg"))
    assert img is not None

    cfg = ReframeConfig()
    det = SubjectDetector(cfg)
    try:
        results = det.detect(img)
    finally:
        det.close()

    categories = {d.category for d in results}
    assert "person" in categories
    assert "face" in categories


def test_mouth_aspect_ratio_and_audio_energy():
    lm = [SimpleNamespace(x=0.5, y=0.5) for _ in range(320)]
    lm[13] = SimpleNamespace(x=0.5, y=0.45)
    lm[14] = SimpleNamespace(x=0.5, y=0.55)
    lm[78] = SimpleNamespace(x=0.4, y=0.5)
    lm[308] = SimpleNamespace(x=0.6, y=0.5)
    mar = compute_mouth_aspect_ratio(lm)
    assert abs(mar - 0.5) < 1e-4

    energy = extract_frame_audio_energy(DEMO_VIDEO, fps=25.0, total_frames=150)
    assert energy.shape == (150,)
    assert float(np.mean(energy[55:95])) > float(np.mean(energy[5:45])) * 1.5


def test_active_speaker_detector_scores_lip_motion():
    sp = ActiveSpeakerDetector(min_speaker_score=0.15)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    det_a = Detection(bbox=(50, 50, 170, 190), label="face", category="face", confidence=0.9, track_id=1)
    det_b = Detection(bbox=(400, 50, 520, 190), label="face", category="face", confidence=0.9, track_id=2)

    mars_a = [0.05, 0.25, 0.06, 0.28, 0.05]
    mars_b = [0.05, 0.05, 0.05, 0.05, 0.05]

    for step in range(5):
        sp._extract_face_mar = lambda _f, bbox, s=step: mars_a[s] if bbox[0] < 200 else mars_b[s]
        sp.score_detections(frame, [det_a, det_b], audio_energy=0.85, has_audio=True)

    assert det_a.is_active_speaker is True
    assert det_b.is_active_speaker is False
    assert det_a.speaker_score > det_b.speaker_score
    sp.close()
