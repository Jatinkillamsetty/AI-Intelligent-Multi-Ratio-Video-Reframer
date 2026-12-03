"""End-to-end integration and benchmark tests across 9:16, 4:5, and 1:1."""

import json
import subprocess
from pathlib import Path

from reframer.config import ASPECT_RATIOS, ReframeConfig, ReframeMode
from reframer.pipeline import reframe_video

DEMO_VIDEO = Path(__file__).resolve().parent.parent / "outputs" / "demo_inputs" / "multi_shot_demo.mp4"


def _probe_streams(video_path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height,nb_frames",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def test_mvp_mode_pipeline(tmp_path: Path):
    cfg = ReframeConfig(aspect_ratio="9:16", mode=ReframeMode.MVP, detect_stride=3)
    res = reframe_video(
        DEMO_VIDEO,
        tmp_path,
        config=cfg,
        render_center_baseline=False,
        render_comparison=False,
    )
    assert res.output_video.exists()
    assert res.total_frames == 150
    assert len(res.shots) == 3

    info = _probe_streams(res.output_video)
    streams = info["streams"]
    v_streams = [s for s in streams if s["codec_type"] == "video"]
    a_streams = [s for s in streams if s["codec_type"] == "audio"]
    assert len(v_streams) == 1
    assert len(a_streams) == 1
    assert int(v_streams[0]["width"]) == 404
    assert int(v_streams[0]["height"]) == 720
    assert abs(float(info["format"]["duration"]) - 6.0) < 0.2


def test_advanced_pipeline_all_ratios_and_benchmark(tmp_path: Path):
    for ratio in ASPECT_RATIOS:
        cfg = ReframeConfig(aspect_ratio=ratio, mode=ReframeMode.ADVANCED, detect_stride=2)
        ratio_dir = tmp_path / ratio.replace(":", "x")
        res = reframe_video(
            DEMO_VIDEO,
            ratio_dir,
            config=cfg,
            render_center_baseline=True,
            render_comparison=(ratio == "9:16"),
        )
        assert res.output_video.exists()
        assert res.center_video is not None and res.center_video.exists()
        if ratio == "9:16":
            assert res.comparison_video is not None and res.comparison_video.exists()

        info = _probe_streams(res.output_video)
        v_stream = [s for s in info["streams"] if s["codec_type"] == "video"][0]
        rw, rh = ASPECT_RATIOS[ratio]
        w, h = int(v_stream["width"]), int(v_stream["height"])
        assert abs((w / h) - (rw / rh)) < 0.01

        assert res.benchmark is not None
        b = res.benchmark
        assert b.ai_metrics.face_retention_rate >= b.center_metrics.face_retention_rate
        assert b.ai_metrics.subject_visibility_score >= b.center_metrics.subject_visibility_score
        if ratio == "9:16":
            assert b.ai_metrics.face_retention_rate > b.center_metrics.face_retention_rate
            assert b.ai_metrics.subject_visibility_score > b.center_metrics.subject_visibility_score
