"""Benchmarking suite comparing AI Reframing against baseline Center Cropping."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from reframer.config import CropBox, Detection, ReframeConfig, Shot
from reframer.saliency import score_detection


def _box_intersection_fraction(
    det_bbox: tuple[float, float, float, float],
    crop: CropBox,
) -> float:
    dx1, dy1, dx2, dy2 = det_bbox
    det_area = max(0.0, dx2 - dx1) * max(0.0, dy2 - dy1)
    if det_area <= 1e-6:
        return 0.0
    ix1 = max(dx1, float(crop.x))
    iy1 = max(dy1, float(crop.y))
    ix2 = min(dx2, float(crop.x + crop.w))
    iy2 = min(dy2, float(crop.y + crop.h))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return float(np.clip(inter / det_area, 0.0, 1.0))


def _center_inside_crop(det_bbox: tuple[float, float, float, float], crop: CropBox) -> bool:
    cx = (det_bbox[0] + det_bbox[2]) * 0.5
    cy = (det_bbox[1] + det_bbox[3]) * 0.5
    return (crop.x <= cx <= crop.x + crop.w) and (crop.y <= cy <= crop.y + crop.h)


@dataclass
class MethodMetrics:
    """Quantitative metrics for a single reframing method."""

    name: str
    face_retention_rate: float
    face_center_retention_rate: float
    active_speaker_retention_rate: Optional[float]
    subject_visibility_score: float
    mean_intra_shot_velocity_px: float
    mean_intra_shot_jerk_px: float
    max_intra_shot_jump_px: float
    smoothness_index: float
    processing_time_sec: float
    effective_fps: float


@dataclass
class BenchmarkReport:
    """Comparison summary between AI Reframer and Center Crop baseline."""

    aspect_ratio: str
    total_frames: int
    num_shots: int
    frames_with_faces: int
    frames_with_subjects: int
    ai_metrics: MethodMetrics
    center_metrics: MethodMetrics
    face_retention_gain_pct: float
    visibility_gain_pct: float

    def to_dict(self) -> dict:
        return {
            "aspect_ratio": self.aspect_ratio,
            "total_frames": self.total_frames,
            "num_shots": self.num_shots,
            "frames_with_faces": self.frames_with_faces,
            "frames_with_subjects": self.frames_with_subjects,
            "ai_metrics": asdict(self.ai_metrics),
            "center_metrics": asdict(self.center_metrics),
            "face_retention_gain_pct": self.face_retention_gain_pct,
            "visibility_gain_pct": self.visibility_gain_pct,
        }


def evaluate_crop_plan(
    name: str,
    crops: list[CropBox],
    detections_per_frame: list[list[Detection]],
    shots: list[Shot],
    src_w: int,
    src_h: int,
    config: ReframeConfig,
    processing_time_sec: float,
) -> MethodMetrics:
    """Compute retention, visibility, and intra-shot smoothness metrics for a crop sequence."""
    n = min(len(crops), len(detections_per_frame))
    face_ioa_hits = 0
    face_center_hits = 0
    total_faces = 0

    speaker_hits = 0
    total_speakers = 0

    vis_scores: list[float] = []

    for i in range(n):
        crop = crops[i]
        dets = detections_per_frame[i]
        if not dets:
            continue

        frame_weight_sum = 0.0
        frame_vis_sum = 0.0
        for det in dets:
            frac = _box_intersection_fraction(det.bbox, crop)
            if det.category == "face":
                total_faces += 1
                if frac >= 0.60:
                    face_ioa_hits += 1
                if _center_inside_crop(det.bbox, crop):
                    face_center_hits += 1
            if det.is_active_speaker:
                total_speakers += 1
                if frac >= 0.60:
                    speaker_hits += 1

            w = score_detection(det, src_w, src_h, config)
            frame_weight_sum += w
            frame_vis_sum += w * frac

        if frame_weight_sum > 1e-9:
            vis_scores.append(frame_vis_sum / frame_weight_sum)

    velocities: list[float] = []
    jerks: list[float] = []
    for shot in shots:
        s = max(0, shot.start_frame)
        e = min(len(crops), shot.end_frame)
        if e - s < 2:
            continue
        shot_vels: list[float] = []
        for idx in range(s + 1, e):
            dx = crops[idx].cx - crops[idx - 1].cx
            dy = crops[idx].cy - crops[idx - 1].cy
            v = float(np.hypot(dx, dy))
            shot_vels.append(v)
            velocities.append(v)
        for idx in range(1, len(shot_vels)):
            jerks.append(abs(shot_vels[idx] - shot_vels[idx - 1]))

    mean_vel = float(np.mean(velocities)) if velocities else 0.0
    mean_jerk = float(np.mean(jerks)) if jerks else 0.0
    max_jump = float(np.max(velocities)) if velocities else 0.0
    smoothness_idx = float(1.0 / (1.0 + mean_jerk))

    face_ret = (face_ioa_hits / total_faces) if total_faces > 0 else 1.0
    face_center_ret = (face_center_hits / total_faces) if total_faces > 0 else 1.0
    speaker_ret = (speaker_hits / total_speakers) if total_speakers > 0 else None
    subj_vis = float(np.mean(vis_scores)) if vis_scores else 1.0
    eff_fps = (n / processing_time_sec) if processing_time_sec > 1e-6 else 0.0

    return MethodMetrics(
        name=name,
        face_retention_rate=round(face_ret, 4),
        face_center_retention_rate=round(face_center_ret, 4),
        active_speaker_retention_rate=round(speaker_ret, 4) if speaker_ret is not None else None,
        subject_visibility_score=round(subj_vis, 4),
        mean_intra_shot_velocity_px=round(mean_vel, 3),
        mean_intra_shot_jerk_px=round(mean_jerk, 3),
        max_intra_shot_jump_px=round(max_jump, 3),
        smoothness_index=round(smoothness_idx, 4),
        processing_time_sec=round(processing_time_sec, 3),
        effective_fps=round(eff_fps, 2),
    )


def run_benchmark(
    ai_crops: list[CropBox],
    center_crops: list[CropBox],
    detections_per_frame: list[list[Detection]],
    shots: list[Shot],
    src_w: int,
    src_h: int,
    config: ReframeConfig,
    ai_time_sec: float,
    center_time_sec: float,
) -> BenchmarkReport:
    """Compare AI Reframing vs. Center Cropping across retention, visibility, smoothness, and speed."""
    ai_m = evaluate_crop_plan(
        "AI Reframer", ai_crops, detections_per_frame, shots, src_w, src_h, config, ai_time_sec
    )
    cc_m = evaluate_crop_plan(
        "Center Crop", center_crops, detections_per_frame, shots, src_w, src_h, config, center_time_sec
    )

    frames_with_faces = sum(
        1 for dets in detections_per_frame if any(d.category == "face" for d in dets)
    )
    frames_with_subjects = sum(1 for dets in detections_per_frame if len(dets) > 0)

    face_gain = (ai_m.face_retention_rate - cc_m.face_retention_rate) * 100.0
    vis_gain = (ai_m.subject_visibility_score - cc_m.subject_visibility_score) * 100.0

    return BenchmarkReport(
        aspect_ratio=config.aspect_ratio,
        total_frames=len(ai_crops),
        num_shots=len(shots),
        frames_with_faces=frames_with_faces,
        frames_with_subjects=frames_with_subjects,
        ai_metrics=ai_m,
        center_metrics=cc_m,
        face_retention_gain_pct=round(face_gain, 2),
        visibility_gain_pct=round(vis_gain, 2),
    )
