"""End-to-end orchestrator for MVP and Advanced AI Video Reframing."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2

from reframer.benchmark import BenchmarkReport, run_benchmark
from reframer.config import (
    CropBox,
    Detection,
    ReframeConfig,
    ReframeMode,
    Shot,
    SmoothingMethod,
)
from reframer.detectors import SubjectDetector
from reframer.renderer import (
    build_center_crop_plan,
    render_comparison_video,
    render_reframed_video,
)
from reframer.saliency import (
    build_crop_box,
    compute_crop_size,
    solve_target_crop_center,
)
from reframer.shot_detector import build_frame_to_shot_map, detect_shots
from reframer.smoothing import smooth_crop_trajectory
from reframer.speaker_detector import (
    ActiveSpeakerDetector,
    extract_frame_audio_energy,
)
from reframer.tracker import SubjectTracker


@dataclass
class ReframeResult:
    """Outputs, telemetry, and benchmark metrics from a reframing run."""

    source_video: Path
    output_video: Path
    center_video: Optional[Path]
    comparison_video: Optional[Path]
    src_width: int
    src_height: int
    fps: float
    total_frames: int
    shots: list[Shot]
    raw_crops: list[CropBox]
    smoothed_crops: list[CropBox]
    center_crops: list[CropBox]
    detections_per_frame: list[list[Detection]]
    stage_timings: dict[str, float] = field(default_factory=dict)
    benchmark: Optional[BenchmarkReport] = None


def _propagate_detections(detections: list[Detection], frame_delta: int = 1) -> list[Detection]:
    """Create lightweight copies for skipped-stride frames."""
    return [copy.copy(d) for d in detections]


def reframe_video(
    source_video: str | Path,
    output_dir: str | Path,
    config: Optional[ReframeConfig] = None,
    render_center_baseline: bool = True,
    render_comparison: bool = True,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> ReframeResult:
    """Run the complete intelligent reframing pipeline on a video file."""
    cfg = copy.deepcopy(config) if config else ReframeConfig()
    if cfg.mode == ReframeMode.MVP:
        cfg.smoothing_method = SmoothingMethod.EMA
        cfg.enable_active_speaker = False

    src_path = Path(source_video)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ratio_tag = cfg.aspect_ratio.replace(":", "x")
    stem = src_path.stem

    ai_out_path = out_dir / f"{stem}_reframed_{ratio_tag}.mp4"
    center_out_path = out_dir / f"{stem}_center_{ratio_tag}.mp4"
    comp_out_path = out_dir / f"{stem}_comparison_{ratio_tag}.mp4"

    def _emit(stage: str, pct: float) -> None:
        if progress_callback:
            progress_callback(stage, pct)

    t_pipeline_start = time.perf_counter()
    timings: dict[str, float] = {}

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {src_path}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0.0:
        fps = 30.0
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    _emit("shot_detection", 0.05)
    t0 = time.perf_counter()
    shots = detect_shots(
        src_path,
        total_frames=reported_frames,
        threshold=cfg.shot_threshold,
        min_shot_frames=cfg.min_shot_frames,
    )
    timings["shot_detection"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    if cfg.enable_active_speaker and cfg.mode == ReframeMode.ADVANCED:
        audio_energy = extract_frame_audio_energy(src_path, fps=fps, total_frames=max(1, reported_frames))
        has_audio = bool((audio_energy > 0.01).any())
    else:
        audio_energy = None
        has_audio = False
    timings["audio_extraction"] = round(time.perf_counter() - t0, 3)

    _emit("subject_analysis", 0.15)
    t0 = time.perf_counter()
    detector = SubjectDetector(cfg)
    tracker = (
        SubjectTracker(
            src_w,
            src_h,
            iou_weight=cfg.track_iou_weight,
            max_missed=cfg.track_max_missed,
        )
        if cfg.mode == ReframeMode.ADVANCED
        else None
    )
    speaker_detector = (
        ActiveSpeakerDetector(models_dir=cfg.models_dir)
        if (cfg.enable_active_speaker and cfg.mode == ReframeMode.ADVANCED)
        else None
    )

    crop_w, crop_h = compute_crop_size(src_w, src_h, cfg.ratio_tuple())
    frame_to_shot = build_frame_to_shot_map(shots, max(1, reported_frames))

    raw_crops: list[CropBox] = []
    detections_per_frame: list[list[Detection]] = []

    cap = cv2.VideoCapture(str(src_path))
    prev_shot_idx = -1
    prev_center: Optional[tuple[float, float]] = None
    last_dets: list[Detection] = []
    stride = max(1, int(cfg.detect_stride))
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            shot_idx = (
                int(frame_to_shot[frame_idx])
                if frame_idx < len(frame_to_shot)
                else (shots[-1].index if shots else 0)
            )
            shot_changed = shot_idx != prev_shot_idx
            if shot_changed:
                if tracker is not None:
                    tracker.reset()
                if speaker_detector is not None:
                    speaker_detector.reset()
                prev_center = None
                last_dets = []
                prev_shot_idx = shot_idx

            if shot_changed or (frame_idx % stride == 0):
                dets = detector.detect(frame)
                if tracker is not None:
                    dets = tracker.update(dets)
                if speaker_detector is not None:
                    e_val = (
                        float(audio_energy[frame_idx])
                        if (audio_energy is not None and frame_idx < len(audio_energy))
                        else 0.0
                    )
                    dets = speaker_detector.score_detections(
                        frame, dets, audio_energy=e_val, has_audio=has_audio
                    )
                last_dets = dets
            else:
                dets = _propagate_detections(last_dets)

            cx, cy, reason = solve_target_crop_center(
                dets, src_w, src_h, crop_w, crop_h, cfg, prev_center=prev_center
            )
            prev_center = (cx, cy)

            detections_per_frame.append(dets)
            raw_crops.append(
                build_crop_box(
                    frame_idx=frame_idx,
                    shot_idx=shot_idx,
                    cx=cx,
                    cy=cy,
                    crop_w=crop_w,
                    crop_h=crop_h,
                    src_w=src_w,
                    src_h=src_h,
                    reason=reason,
                )
            )
            frame_idx += 1
            if reported_frames > 0 and frame_idx % 20 == 0:
                _emit("subject_analysis", 0.15 + 0.45 * min(1.0, frame_idx / reported_frames))
    finally:
        cap.release()
        detector.close()
        if speaker_detector is not None:
            speaker_detector.close()

    total_frames = frame_idx
    if total_frames == 0:
        raise ValueError(f"Video contained 0 readable frames: {src_path}")

    if shots and shots[-1].end_frame != total_frames:
        shots = [s for s in shots if s.start_frame < total_frames]
        if shots:
            shots[-1] = Shot(
                index=shots[-1].index,
                start_frame=shots[-1].start_frame,
                end_frame=total_frames,
            )
        else:
            shots = [Shot(index=0, start_frame=0, end_frame=total_frames)]

    timings["subject_analysis"] = round(time.perf_counter() - t0, 3)

    _emit("smoothing", 0.65)
    t0 = time.perf_counter()
    smoothed_crops = smooth_crop_trajectory(raw_crops, shots, src_w, src_h, fps, cfg)
    timings["smoothing"] = round(time.perf_counter() - t0, 3)

    _emit("rendering_ai", 0.72)
    t0 = time.perf_counter()
    render_reframed_video(
        src_path,
        ai_out_path,
        smoothed_crops,
        fps=fps,
        output_height=cfg.output_height,
        crf=cfg.crf,
        preset=cfg.preset,
        progress_callback=lambda p: _emit("rendering_ai", 0.72 + 0.18 * p),
    )
    timings["rendering_ai"] = round(time.perf_counter() - t0, 3)
    ai_total_time = time.perf_counter() - t_pipeline_start

    t0 = time.perf_counter()
    center_crops = build_center_crop_plan(total_frames, src_w, src_h, cfg.ratio_tuple())
    actual_center_path: Optional[Path] = None
    if render_center_baseline:
        _emit("rendering_center", 0.91)
        actual_center_path = render_reframed_video(
            src_path,
            center_out_path,
            center_crops,
            fps=fps,
            output_height=cfg.output_height,
            crf=cfg.crf,
            preset=cfg.preset,
        )
    center_time = time.perf_counter() - t0
    timings["rendering_center"] = round(center_time, 3)

    actual_comp_path: Optional[Path] = None
    if render_comparison:
        _emit("rendering_comparison", 0.96)
        t0 = time.perf_counter()
        actual_comp_path = render_comparison_video(
            src_path,
            comp_out_path,
            smoothed_crops,
            center_crops,
            detections_per_frame,
            fps=fps,
            crf=max(18, cfg.crf),
            preset=cfg.preset,
        )
        timings["rendering_comparison"] = round(time.perf_counter() - t0, 3)

    benchmark = run_benchmark(
        ai_crops=smoothed_crops,
        center_crops=center_crops,
        detections_per_frame=detections_per_frame,
        shots=shots,
        src_w=src_w,
        src_h=src_h,
        config=cfg,
        ai_time_sec=ai_total_time,
        center_time_sec=max(0.01, center_time),
    )

    _emit("done", 1.0)
    return ReframeResult(
        source_video=src_path,
        output_video=ai_out_path,
        center_video=actual_center_path,
        comparison_video=actual_comp_path,
        src_width=src_w,
        src_height=src_h,
        fps=fps,
        total_frames=total_frames,
        shots=shots,
        raw_crops=raw_crops,
        smoothed_crops=smoothed_crops,
        center_crops=center_crops,
        detections_per_frame=detections_per_frame,
        stage_timings=timings,
        benchmark=benchmark,
    )
