"""Tests for intelligent crop positioning and shot-aware temporal smoothing."""

import numpy as np

from reframer.config import Detection, ReframeConfig, ReframeMode, Shot, SmoothingMethod
from reframer.saliency import build_crop_box, compute_crop_size, solve_target_crop_center
from reframer.smoothing import smooth_crop_trajectory


def test_crop_sizes_are_even_and_correct_ratio():
    for ratio_key, ratio_tup in [("9:16", (9, 16)), ("4:5", (4, 5)), ("1:1", (1, 1))]:
        cw, ch = compute_crop_size(1280, 720, ratio_tup)
        assert cw % 2 == 0 and ch % 2 == 0
        assert cw <= 1280 and ch <= 720
        assert abs((cw / ch) - (ratio_tup[0] / ratio_tup[1])) < 0.01


def test_active_speaker_beats_silent_face():
    cfg = ReframeConfig(mode=ReframeMode.ADVANCED)
    cw, ch = compute_crop_size(1280, 720, (9, 16))

    silent_left = Detection(
        bbox=(150, 150, 290, 310),
        label="face",
        category="face",
        confidence=0.95,
        speaker_score=0.0,
        is_active_speaker=False,
    )
    speaker_right = Detection(
        bbox=(950, 150, 1080, 300),
        label="face",
        category="face",
        confidence=0.88,
        speaker_score=0.85,
        is_active_speaker=True,
    )

    cx, cy, reason = solve_target_crop_center([silent_left, speaker_right], 1280, 720, cw, ch, cfg)
    assert cx > 850
    assert reason.startswith("speaker:")


def test_multi_subject_framing_when_close():
    cfg = ReframeConfig(mode=ReframeMode.ADVANCED, aspect_ratio="1:1")
    cw, ch = compute_crop_size(1280, 720, (1, 1))

    f_a = Detection(bbox=(420, 180, 520, 280), label="face", category="face", confidence=0.9)
    f_b = Detection(bbox=(680, 180, 780, 280), label="face", category="face", confidence=0.9)
    cx, _, reason = solve_target_crop_center([f_a, f_b], 1280, 720, cw, ch, cfg)
    assert reason == "group:2"
    assert 550 <= cx <= 650


def test_smoothing_reduces_jitter_and_snaps_across_shots():
    shots = [Shot(index=0, start_frame=0, end_frame=30), Shot(index=1, start_frame=30, end_frame=60)]
    cw, ch = compute_crop_size(1280, 720, (9, 16))
    rng = np.random.default_rng(42)

    raw = []
    for i in range(60):
        if i < 30:
            cx = 260.0 + float(rng.normal(0, 18.0))
            shot_idx = 0
        else:
            cx = 1020.0 + float(rng.normal(0, 18.0))
            shot_idx = 1
        raw.append(build_crop_box(i, shot_idx, cx, 360.0, cw, ch, 1280, 720))

    for method in (SmoothingMethod.EMA, SmoothingMethod.KALMAN, SmoothingMethod.SAVGOL):
        cfg = ReframeConfig(smoothing_method=method, deadband_ratio=0.02)
        smoothed = smooth_crop_trajectory(raw, shots, 1280, 720, fps=25.0, config=cfg)

        raw_diffs = np.abs(np.diff([c.cx for c in raw[:30]]))
        sm_diffs = np.abs(np.diff([c.cx for c in smoothed[:30]]))
        assert float(np.mean(sm_diffs)) < float(np.mean(raw_diffs))

        assert smoothed[29].cx < 450
        assert smoothed[30].cx > 850
