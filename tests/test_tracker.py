"""Tests for multi-subject per-shot tracker."""

from reframer.config import Detection
from reframer.tracker import SubjectTracker, compute_iou


def test_compute_iou():
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) - (50.0 / 150.0)) < 1e-5


def test_tracker_preserves_ids_and_bridges_dropouts():
    tracker = SubjectTracker(1280, 720, max_missed=3)

    f0 = [Detection(bbox=(100, 100, 200, 220), label="face", category="face", confidence=0.9)]
    t0 = tracker.update(f0)
    assert len(t0) == 1
    tid = t0[0].track_id
    assert tid is not None

    f1 = [Detection(bbox=(115, 100, 215, 220), label="face", category="face", confidence=0.9)]
    t1 = tracker.update(f1)
    assert t1[0].track_id == tid

    t2 = tracker.update([])
    assert len(t2) == 1
    assert t2[0].track_id == tid

    tracker.reset()
    assert tracker.update([]) == []
