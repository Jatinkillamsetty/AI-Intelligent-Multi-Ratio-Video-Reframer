"""Tests for shot detection module."""

from pathlib import Path

from reframer.shot_detector import build_frame_to_shot_map, detect_shots, detect_shots_histogram

DEMO_VIDEO = Path(__file__).resolve().parent.parent / "outputs" / "demo_inputs" / "multi_shot_demo.mp4"


def test_detect_shots_finds_three_scenes_in_demo():
    shots = detect_shots(DEMO_VIDEO, total_frames=150)
    assert len(shots) == 3
    assert shots[0].start_frame == 0
    assert abs(shots[0].end_frame - 50) <= 2
    assert abs(shots[1].end_frame - 100) <= 2
    assert shots[-1].end_frame == 150

    mapping = build_frame_to_shot_map(shots, 150)
    assert len(mapping) == 150
    assert mapping[0] == 0
    assert mapping[75] == 1
    assert mapping[140] == 2


def test_histogram_fallback_detects_cuts():
    shots = detect_shots_histogram(DEMO_VIDEO, total_frames=150)
    assert len(shots) == 3
    assert sum(s.length for s in shots) == 150
