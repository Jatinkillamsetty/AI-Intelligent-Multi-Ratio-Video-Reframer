"""Subject saliency scoring and intelligent crop window positioning."""

from __future__ import annotations

from typing import Optional

import numpy as np

from reframer.config import CropBox, Detection, ReframeConfig, ReframeMode


def _even_floor(val: float) -> int:
    iv = int(val)
    return iv if iv % 2 == 0 else max(2, iv - 1)


def compute_crop_size(
    src_w: int,
    src_h: int,
    ratio: tuple[int, int],
) -> tuple[int, int]:
    """Compute maximum even (crop_w, crop_h) fitting inside (src_w, src_h)."""
    rw, rh = ratio
    target_ar = rw / rh
    src_ar = src_w / max(1, src_h)

    if src_ar >= target_ar:
        crop_h = _even_floor(src_h)
        crop_w = _even_floor(crop_h * target_ar)
        crop_w = min(crop_w, _even_floor(src_w))
    else:
        crop_w = _even_floor(src_w)
        crop_h = _even_floor(crop_w / target_ar)
        crop_h = min(crop_h, _even_floor(src_h))

    return max(2, crop_w), max(2, crop_h)


def clamp_crop_center(
    cx: float,
    cy: float,
    crop_w: int,
    crop_h: int,
    src_w: int,
    src_h: int,
) -> tuple[float, float]:
    """Clamp crop center so the crop window stays strictly within source bounds."""
    half_w = crop_w * 0.5
    half_h = crop_h * 0.5
    min_cx = half_w
    max_cx = max(half_w, src_w - half_w)
    min_cy = half_h
    max_cy = max(half_h, src_h - half_h)
    return (
        float(np.clip(cx, min_cx, max_cx)),
        float(np.clip(cy, min_cy, max_cy)),
    )


def center_to_rect(
    cx: float,
    cy: float,
    crop_w: int,
    crop_h: int,
    src_w: int,
    src_h: int,
) -> tuple[int, int, int, int]:
    """Convert clamped center coordinates into integer (x, y, w, h) rectangle."""
    ccx, ccy = clamp_crop_center(cx, cy, crop_w, crop_h, src_w, src_h)
    x = int(round(ccx - crop_w * 0.5))
    y = int(round(ccy - crop_h * 0.5))
    x = max(0, min(x, src_w - crop_w))
    y = max(0, min(y, src_h - crop_h))
    return x, y, crop_w, crop_h


def score_detection(
    det: Detection,
    src_w: int,
    src_h: int,
    config: ReframeConfig,
) -> float:
    """Compute saliency score for a detected subject."""
    frame_area = float(max(1, src_w * src_h))
    area_norm = np.sqrt(np.clip(det.area / frame_area, 1e-4, 1.0))

    if det.category == "face":
        base = config.face_priority
    elif det.category == "person":
        base = config.person_priority
    else:
        weight = config.class_weights.get(det.label, 0.7)
        base = config.object_priority * weight

    cx, cy = det.center
    dx = abs(cx - src_w * 0.5) / max(1.0, src_w * 0.5)
    dy = abs(cy - src_h * 0.5) / max(1.0, src_h * 0.5)
    center_bias = 1.0 - 0.12 * float(np.hypot(dx, dy) / np.sqrt(2.0))

    speaker_factor = 1.0
    if det.is_active_speaker:
        speaker_factor += config.speaker_boost * max(0.75, det.speaker_score)
    elif det.speaker_score > 0.0:
        speaker_factor += config.speaker_boost * 0.5 * det.speaker_score

    return float(base * max(0.1, det.confidence) * (0.4 + 0.6 * area_norm) * center_bias * speaker_factor)


def _subject_anchor(det: Detection, crop_h: int, config: ReframeConfig) -> tuple[float, float]:
    """Return visually pleasing framing anchor (x, y) for a subject."""
    x1, y1, x2, y2 = det.bbox
    cx = (x1 + x2) * 0.5
    if det.category == "face":
        cy = (y1 + y2) * 0.5 + config.headroom_bias * crop_h
    elif det.category == "person":
        cy = y1 + 0.30 * (y2 - y1) + config.headroom_bias * 0.5 * crop_h
    else:
        cy = (y1 + y2) * 0.5
    return float(cx), float(cy)


def solve_target_crop_center(
    detections: list[Detection],
    src_w: int,
    src_h: int,
    crop_w: int,
    crop_h: int,
    config: ReframeConfig,
    prev_center: Optional[tuple[float, float]] = None,
) -> tuple[float, float, str]:
    """Determine optimal un-smoothed crop center (cx, cy) and reasoning tag."""
    if not detections:
        if prev_center is not None:
            cx, cy = clamp_crop_center(prev_center[0], prev_center[1], crop_w, crop_h, src_w, src_h)
            return cx, cy, "hold_prev"
        return src_w * 0.5, src_h * 0.5, "fallback_center"

    scored = sorted(
        ((score_detection(d, src_w, src_h, config), d) for d in detections),
        key=lambda item: item[0],
        reverse=True,
    )

    top_score, top_det = scored[0]
    ax, ay = _subject_anchor(top_det, crop_h, config)

    if config.mode == ReframeMode.MVP or top_det.is_active_speaker or len(scored) == 1:
        cx, cy = clamp_crop_center(ax, ay, crop_w, crop_h, src_w, src_h)
        tag = f"speaker:{top_det.label}" if top_det.is_active_speaker else f"lock:{top_det.label}"
        return cx, cy, tag

    same_tier = [
        (s, d)
        for s, d in scored[:4]
        if d.category == top_det.category and s >= top_score * 0.45
    ]
    if len(same_tier) >= 2:
        anchors = [_subject_anchor(d, crop_h, config) for _, d in same_tier]
        xs = [p[0] for p in anchors]
        ys = [p[1] for p in anchors]
        span_x = max(xs) - min(xs)
        span_y = max(ys) - min(ys)

        if span_x <= crop_w * config.multi_subject_margin and span_y <= crop_h * config.multi_subject_margin:
            weights = np.asarray([s for s, _ in same_tier], dtype=np.float64)
            weights /= np.sum(weights)
            mx = float(np.sum(np.asarray(xs) * weights))
            my = float(np.sum(np.asarray(ys) * weights))
            cx, cy = clamp_crop_center(mx, my, crop_w, crop_h, src_w, src_h)
            return cx, cy, f"group:{len(same_tier)}"

    cx, cy = clamp_crop_center(ax, ay, crop_w, crop_h, src_w, src_h)
    return cx, cy, f"lock:{top_det.label}"


def build_crop_box(
    frame_idx: int,
    shot_idx: int,
    cx: float,
    cy: float,
    crop_w: int,
    crop_h: int,
    src_w: int,
    src_h: int,
    reason: str = "",
) -> CropBox:
    """Create a clamped CropBox from raw center coordinates."""
    x, y, w, h = center_to_rect(cx, cy, crop_w, crop_h, src_w, src_h)
    return CropBox(
        frame_idx=frame_idx,
        x=x,
        y=y,
        w=w,
        h=h,
        cx=x + w * 0.5,
        cy=y + h * 0.5,
        shot_idx=shot_idx,
        reason=reason,
    )
