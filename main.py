"""CLI entrypoint for Intelligent Multi-Ratio Video Reframer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from reframer.config import (
    ASPECT_RATIOS,
    ReframeConfig,
    ReframeMode,
    SmoothingMethod,
)
from reframer.pipeline import reframe_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI-powered multi-ratio video reframing CLI."
    )
    parser.add_argument("input", type=Path, help="Path to source 16:9 video.")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to write reframed outputs and benchmark JSON.",
    )
    parser.add_argument(
        "-r",
        "--ratios",
        nargs="+",
        default=["9:16"],
        choices=[*ASPECT_RATIOS.keys(), "all"],
        help="Target aspect ratios (e.g. 9:16 4:5 1:1 or all).",
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in ReframeMode],
        default=ReframeMode.ADVANCED.value,
        help="Reframing pipeline mode (mvp or advanced).",
    )
    parser.add_argument(
        "--smoothing",
        choices=[s.value for s in SmoothingMethod],
        default=SmoothingMethod.SAVGOL.value,
        help="Temporal smoothing method.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=2,
        help="Run subject detection every N frames (default: 2).",
    )
    parser.add_argument(
        "--no-comparison",
        action="store_true",
        help="Skip rendering side-by-side comparison video.",
    )
    parser.add_argument(
        "--no-yolo",
        action="store_true",
        help="Disable YOLOv8 object/person detector (face-only mode).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ratios = list(ASPECT_RATIOS.keys()) if "all" in args.ratios else args.ratios

    reports: dict[str, dict] = {}
    for ratio in ratios:
        cfg = ReframeConfig(
            aspect_ratio=ratio,
            mode=ReframeMode(args.mode),
            smoothing_method=SmoothingMethod(args.smoothing),
            detect_stride=max(1, args.stride),
            enable_yolo=not args.no_yolo,
        )
        print(f"\n=== Reframing {args.input.name} -> {ratio} ({cfg.mode.value}) ===")
        result = reframe_video(
            source_video=args.input,
            output_dir=args.output_dir,
            config=cfg,
            render_center_baseline=True,
            render_comparison=not args.no_comparison,
            progress_callback=lambda stage, pct: print(
                f"  [{stage}] {pct * 100:5.1f}%", end="\r", flush=True
            ),
        )
        print()
        print(f"  Shots detected : {len(result.shots)}")
        print(f"  AI Output      : {result.output_video}")
        if result.comparison_video:
            print(f"  Comparison     : {result.comparison_video}")
        if result.benchmark:
            b = result.benchmark
            reports[ratio] = b.to_dict()
            print(
                f"  Face Retention : AI={b.ai_metrics.face_retention_rate:.1%} vs "
                f"Center={b.center_metrics.face_retention_rate:.1%} "
                f"(+{b.face_retention_gain_pct:.1f} pp)"
            )
            print(
                f"  Visibility     : AI={b.ai_metrics.subject_visibility_score:.1%} vs "
                f"Center={b.center_metrics.subject_visibility_score:.1%} "
                f"(+{b.visibility_gain_pct:.1f} pp)"
            )
            print(
                f"  Smoothness Jerk: AI={b.ai_metrics.mean_intra_shot_jerk_px:.2f} px/f^2 "
                f"(Smoothness={b.ai_metrics.smoothness_index:.3f})"
            )
            print(
                f"  Processing Time: AI={b.ai_metrics.processing_time_sec:.2f}s "
                f"({b.ai_metrics.effective_fps:.1f} fps) | "
                f"Center={b.center_metrics.processing_time_sec:.2f}s"
            )

    report_path = args.output_dir / f"{args.input.stem}_benchmark.json"
    report_path.write_text(json.dumps(reports, indent=2))
    print(f"\nSaved benchmark report to {report_path}")


if __name__ == "__main__":
    main()
