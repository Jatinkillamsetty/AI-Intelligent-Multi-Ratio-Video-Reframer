"""Video cropping, annotated preview, side-by-side comparison, and FFmpeg audio-synced rendering."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from reframer.config import CropBox, Detection
from reframer.saliency import build_crop_box, compute_crop_size


def _make_even(v: int) -> int:
    return v if v % 2 == 0 else max(2, v - 1)


def _compute_output_dims(crop_w: int, crop_h: int, target_height: Optional[int]) -> tuple[int, int]:
    if target_height is None or target_height <= 0:
        return _make_even(crop_w), _make_even(crop_h)
    out_h = _make_even(target_height)
    out_w = _make_even(int(round(crop_w * (out_h / max(1, crop_h)))))
    return out_w, out_h


def _open_ffmpeg_writer(
    output_path: Path,
    source_video: Path,
    width: int,
    height: int,
    fps: float,
    crf: int = 20,
    preset: str = "fast",
    include_audio: bool = True,
) -> subprocess.Popen:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
    ]
    if include_audio:
        cmd.extend(["-i", str(source_video), "-map", "0:v:0", "-map", "1:a?"])
    else:
        cmd.extend(["-map", "0:v:0"])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if include_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
    cmd.extend(["-movflags", "+faststart", str(output_path)])

    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def _close_ffmpeg_writer(proc: subprocess.Popen) -> None:
    if proc.stdin:
        proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg encoding failed (exit {ret}): {stderr}")


def render_reframed_video(
    source_video: str | Path,
    output_path: str | Path,
    crops: list[CropBox],
    fps: float,
    output_height: Optional[int] = None,
    crf: int = 20,
    preset: str = "fast",
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Path:
    """Render cropped frames to MP4 while preserving synchronized source audio."""
    src_path = Path(source_video)
    out_path = Path(output_path)
    if not crops:
        raise ValueError("Cannot render video with empty crop plan.")

    out_w, out_h = _compute_output_dims(crops[0].w, crops[0].h, output_height)
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open source video: {src_path}")

    proc = _open_ffmpeg_writer(
        out_path, src_path, out_w, out_h, fps=fps, crf=crf, preset=preset, include_audio=True
    )
    total = len(crops)
    idx = 0
    try:
        while idx < total:
            ret, frame = cap.read()
            if not ret:
                break
            cb = crops[idx]
            patch = frame[cb.y : cb.y + cb.h, cb.x : cb.x + cb.w]
            if patch.shape[1] != out_w or patch.shape[0] != out_h:
                patch = cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
            assert proc.stdin is not None
            proc.stdin.write(np.ascontiguousarray(patch).tobytes())
            idx += 1
            if progress_callback and idx % 15 == 0:
                progress_callback(idx / total)
    finally:
        cap.release()
        _close_ffmpeg_writer(proc)

    if progress_callback:
        progress_callback(1.0)
    return out_path


def build_center_crop_plan(
    total_frames: int,
    src_w: int,
    src_h: int,
    ratio: tuple[int, int],
) -> list[CropBox]:
    """Build static baseline center-crop boxes for comparison and benchmarking."""
    cw, ch = compute_crop_size(src_w, src_h, ratio)
    cx, cy = src_w * 0.5, src_h * 0.5
    return [
        build_crop_box(
            frame_idx=i,
            shot_idx=0,
            cx=cx,
            cy=cy,
            crop_w=cw,
            crop_h=ch,
            src_w=src_w,
            src_h=src_h,
            reason="center_crop",
        )
        for i in range(total_frames)
    ]


def annotate_frame(
    frame_bgr: np.ndarray,
    ai_crop: CropBox,
    center_crop: CropBox,
    detections: list[Detection],
) -> np.ndarray:
    """Draw detections, active-speaker badge, center crop box, and AI crop box."""
    vis = frame_bgr.copy()

    cv2.rectangle(
        vis,
        (center_crop.x, center_crop.y),
        (center_crop.x + center_crop.w, center_crop.y + center_crop.h),
        (60, 60, 235),
        2,
    )

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        if det.is_active_speaker:
            color = (0, 215, 255)
            tag = f"SPEAKER ({det.speaker_score:.2f})"
        elif det.category == "face":
            color = (255, 180, 0)
            tag = f"face#{det.track_id or '-'}"
        elif det.category == "person":
            color = (200, 140, 255)
            tag = f"person#{det.track_id or '-'}"
        else:
            color = (180, 220, 120)
            tag = f"{det.label}#{det.track_id or '-'}"

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis,
            tag,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.rectangle(
        vis,
        (ai_crop.x, ai_crop.y),
        (ai_crop.x + ai_crop.w, ai_crop.y + ai_crop.h),
        (40, 230, 80),
        3,
    )
    cv2.putText(
        vis,
        f"Shot {ai_crop.shot_idx} | {ai_crop.reason}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (40, 230, 80),
        2,
        cv2.LINE_AA,
    )
    return vis


def render_comparison_video(
    source_video: str | Path,
    output_path: str | Path,
    ai_crops: list[CropBox],
    center_crops: list[CropBox],
    detections_per_frame: list[list[Detection]],
    fps: float,
    panel_height: int = 420,
    crf: int = 22,
    preset: str = "fast",
) -> Path:
    """Render side-by-side comparison: [Annotated Original | Center Crop | AI Reframed]."""
    src_path = Path(source_video)
    out_path = Path(output_path)
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open source video: {src_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ph = _make_even(panel_height)

    orig_pw = _make_even(int(round(src_w * (ph / max(1, src_h)))))
    crop_pw = _make_even(int(round(ai_crops[0].w * (ph / max(1, ai_crops[0].h)))))
    header_h = 34
    total_w = orig_pw + crop_pw * 2
    total_h = _make_even(ph + header_h)

    proc = _open_ffmpeg_writer(
        out_path, src_path, total_w, total_h, fps=fps, crf=crf, preset=preset, include_audio=True
    )

    n = min(len(ai_crops), len(center_crops))
    idx = 0
    try:
        while idx < n:
            ret, frame = cap.read()
            if not ret:
                break
            dets = detections_per_frame[idx] if idx < len(detections_per_frame) else []
            ai_c = ai_crops[idx]
            cc = center_crops[idx]

            annotated = annotate_frame(frame, ai_c, cc, dets)
            left_panel = cv2.resize(annotated, (orig_pw, ph), interpolation=cv2.INTER_AREA)

            center_patch = frame[cc.y : cc.y + cc.h, cc.x : cc.x + cc.w]
            mid_panel = cv2.resize(center_patch, (crop_pw, ph), interpolation=cv2.INTER_AREA)

            ai_patch = frame[ai_c.y : ai_c.y + ai_c.h, ai_c.x : ai_c.x + ai_c.w]
            right_panel = cv2.resize(ai_patch, (crop_pw, ph), interpolation=cv2.INTER_AREA)

            canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)
            canvas[:] = (22, 24, 28)
            canvas[header_h : header_h + ph, 0:orig_pw] = left_panel
            canvas[header_h : header_h + ph, orig_pw : orig_pw + crop_pw] = mid_panel
            canvas[header_h : header_h + ph, orig_pw + crop_pw : total_w] = right_panel

            cv2.putText(canvas, "Original (Green=AI, Red=Center)", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.putText(canvas, "Center Crop", (orig_pw + 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 120, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, "AI Reframed", (orig_pw + crop_pw + 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 240, 110), 1, cv2.LINE_AA)

            assert proc.stdin is not None
            proc.stdin.write(np.ascontiguousarray(canvas).tobytes())
            idx += 1
    finally:
        cap.release()
        _close_ffmpeg_writer(proc)

    return out_path
