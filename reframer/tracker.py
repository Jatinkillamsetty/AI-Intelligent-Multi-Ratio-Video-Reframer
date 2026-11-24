"""Multi-subject per-shot tracker using Hungarian IoU + centroid association."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from reframer.config import Detection


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union of two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-6 else 0.0


@dataclass
class Track:
    """Tracked subject state across frames within a shot."""

    track_id: int
    bbox: tuple[float, float, float, float]
    label: str
    category: str
    confidence: float
    speaker_score: float = 0.0
    is_active_speaker: bool = False
    vx: float = 0.0
    vy: float = 0.0
    age: int = 1
    hits: int = 1
    missed: int = 0

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    def to_detection(self) -> Detection:
        return Detection(
            bbox=self.bbox,
            label=self.label,
            category=self.category,
            confidence=self.confidence * (0.9 ** self.missed),
            speaker_score=self.speaker_score,
            is_active_speaker=self.is_active_speaker,
            track_id=self.track_id,
        )


class SubjectTracker:
    """Associates detections across frames and bridges brief detector dropouts."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        iou_weight: float = 0.65,
        max_missed: int = 8,
        max_cost: float = 0.78,
    ) -> None:
        self.frame_diag = float(np.hypot(max(1, frame_width), max(1, frame_height)))
        self.iou_weight = iou_weight
        self.max_missed = max_missed
        self.max_cost = max_cost
        self._next_id = 1
        self._tracks: dict[int, Track] = {}

    def reset(self) -> None:
        """Clear all active tracks (must be called at shot boundaries)."""
        self._tracks.clear()

    def _predict_bbox(self, track: Track) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = track.bbox
        return (x1 + track.vx * 0.75, y1 + track.vy * 0.75, x2 + track.vx * 0.75, y2 + track.vy * 0.75)

    def update(self, detections: list[Detection]) -> list[Detection]:
        """Update tracks with current frame detections and return tracked detections."""
        if not self._tracks:
            out: list[Detection] = []
            for det in detections:
                tid = self._next_id
                self._next_id += 1
                track = Track(
                    track_id=tid,
                    bbox=det.bbox,
                    label=det.label,
                    category=det.category,
                    confidence=det.confidence,
                    speaker_score=det.speaker_score,
                    is_active_speaker=det.is_active_speaker,
                )
                self._tracks[tid] = track
                det.track_id = tid
                out.append(det)
            return out

        track_list = list(self._tracks.values())
        n_t = len(track_list)
        n_d = len(detections)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        if n_t > 0 and n_d > 0:
            cost_matrix = np.full((n_t, n_d), 10.0, dtype=np.float32)
            for ti, tr in enumerate(track_list):
                pred_box = self._predict_bbox(tr)
                pcx = (pred_box[0] + pred_box[2]) * 0.5
                pcy = (pred_box[1] + pred_box[3]) * 0.5
                for di, det in enumerate(detections):
                    if tr.category != det.category:
                        continue
                    iou = compute_iou(pred_box, det.bbox)
                    dcx, dcy = det.center
                    norm_dist = float(np.hypot(dcx - pcx, dcy - pcy)) / self.frame_diag
                    cost = self.iou_weight * (1.0 - iou) + (1.0 - self.iou_weight) * min(1.0, norm_dist * 3.0)
                    cost_matrix[ti, di] = cost

            row_idx, col_idx = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_idx, col_idx):
                if cost_matrix[r, c] <= self.max_cost:
                    tr = track_list[r]
                    det = detections[c]
                    old_cx, old_cy = tr.center
                    new_cx, new_cy = det.center
                    tr.vx = 0.6 * tr.vx + 0.4 * (new_cx - old_cx)
                    tr.vy = 0.6 * tr.vy + 0.4 * (new_cy - old_cy)
                    alpha = 0.65
                    tr.bbox = tuple(
                        alpha * det.bbox[k] + (1.0 - alpha) * tr.bbox[k] for k in range(4)
                    )
                    tr.label = det.label
                    tr.confidence = det.confidence
                    tr.speaker_score = det.speaker_score
                    tr.is_active_speaker = det.is_active_speaker
                    tr.age += 1
                    tr.hits += 1
                    tr.missed = 0
                    det.track_id = tr.track_id
                    matched_tracks.add(tr.track_id)
                    matched_dets.add(c)

        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = Track(
                track_id=tid,
                bbox=det.bbox,
                label=det.label,
                category=det.category,
                confidence=det.confidence,
                speaker_score=det.speaker_score,
                is_active_speaker=det.is_active_speaker,
            )
            det.track_id = tid

        stale_ids: list[int] = []
        for tid, tr in self._tracks.items():
            if tid not in matched_tracks:
                tr.missed += 1
                tr.age += 1
                if tr.missed > self.max_missed:
                    stale_ids.append(tid)
                else:
                    tr.bbox = self._predict_bbox(tr)
                    tr.vx *= 0.8
                    tr.vy *= 0.8

        for tid in stale_ids:
            del self._tracks[tid]

        return [tr.to_detection() for tr in self._tracks.values()]
