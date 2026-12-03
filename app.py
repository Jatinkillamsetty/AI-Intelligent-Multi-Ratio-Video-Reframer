"""Streamlit Web Interface for the Intelligent Multi-Ratio Video Reframer."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from reframer.config import (
    ASPECT_RATIOS,
    ReframeConfig,
    ReframeMode,
    SmoothingMethod,
)
from reframer.pipeline import ReframeResult, reframe_video

st.set_page_config(
    page_title="AI Multi-Ratio Video Reframer",
    page_icon="🎬",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEMO_DIR = PROJECT_ROOT / "outputs" / "demo_inputs"


def _render_result_tab(ratio: str, res: ReframeResult) -> None:
    st.subheader(f"Output — {ratio}")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**AI Reframed**")
        st.video(str(res.output_video))
        with open(res.output_video, "rb") as f:
            st.download_button(
                label=f"Download AI ({ratio})",
                data=f,
                file_name=res.output_video.name,
                mime="video/mp4",
                key=f"dl_ai_{ratio}",
            )
    with c2:
        if res.center_video and res.center_video.exists():
            st.markdown("**Baseline Center Crop**")
            st.video(str(res.center_video))
            with open(res.center_video, "rb") as f:
                st.download_button(
                    label=f"Download Center ({ratio})",
                    data=f,
                    file_name=res.center_video.name,
                    mime="video/mp4",
                    key=f"dl_cc_{ratio}",
                )
    with c3:
        if res.comparison_video and res.comparison_video.exists():
            st.markdown("**Side-by-Side Comparison + Detections**")
            st.video(str(res.comparison_video))
            with open(res.comparison_video, "rb") as f:
                st.download_button(
                    label=f"Download Comparison ({ratio})",
                    data=f,
                    file_name=res.comparison_video.name,
                    mime="video/mp4",
                    key=f"dl_cmp_{ratio}",
                )

    st.markdown("#### Crop Center Trajectory & Shot Boundaries")
    traj_df = pd.DataFrame(
        {
            "frame": [c.frame_idx for c in res.raw_crops],
            "raw_cx": [c.cx for c in res.raw_crops],
            "smoothed_cx": [c.cx for c in res.smoothed_crops],
            "center_cx": [c.cx for c in res.center_crops],
        }
    ).set_index("frame")
    st.line_chart(traj_df)

    shot_rows = [
        {
            "Shot": s.index,
            "Start Frame": s.start_frame,
            "End Frame": s.end_frame,
            "Duration (s)": round(s.length / max(1.0, res.fps), 2),
        }
        for s in res.shots
    ]
    st.dataframe(pd.DataFrame(shot_rows), use_container_width=True, hide_index=True)

    if res.benchmark:
        b = res.benchmark
        st.markdown("#### Benchmark: AI Reframer vs. Center Crop")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Face Retention",
            f"{b.ai_metrics.face_retention_rate:.1%}",
            f"{b.face_retention_gain_pct:+.1f} pp vs Center",
        )
        m2.metric(
            "Subject Visibility",
            f"{b.ai_metrics.subject_visibility_score:.1%}",
            f"{b.visibility_gain_pct:+.1f} pp vs Center",
        )
        m3.metric(
            "Smoothness Index",
            f"{b.ai_metrics.smoothness_index:.3f}",
            f"Jerk {b.ai_metrics.mean_intra_shot_jerk_px:.2f} px/f²",
        )
        m4.metric(
            "Processing Speed",
            f"{b.ai_metrics.processing_time_sec:.2f}s",
            f"{b.ai_metrics.effective_fps:.1f} fps",
        )

        comp_table = pd.DataFrame(
            [
                {
                    "Method": b.ai_metrics.name,
                    "Face Retention (IoA≥0.6)": f"{b.ai_metrics.face_retention_rate:.1%}",
                    "Face Center Retention": f"{b.ai_metrics.face_center_retention_rate:.1%}",
                    "Subject Visibility": f"{b.ai_metrics.subject_visibility_score:.1%}",
                    "Intra-Shot Vel (px/f)": b.ai_metrics.mean_intra_shot_velocity_px,
                    "Intra-Shot Jerk (px/f²)": b.ai_metrics.mean_intra_shot_jerk_px,
                    "Smoothness Index": b.ai_metrics.smoothness_index,
                    "Time (s)": b.ai_metrics.processing_time_sec,
                    "Effective FPS": b.ai_metrics.effective_fps,
                },
                {
                    "Method": b.center_metrics.name,
                    "Face Retention (IoA≥0.6)": f"{b.center_metrics.face_retention_rate:.1%}",
                    "Face Center Retention": f"{b.center_metrics.face_center_retention_rate:.1%}",
                    "Subject Visibility": f"{b.center_metrics.subject_visibility_score:.1%}",
                    "Intra-Shot Vel (px/f)": b.center_metrics.mean_intra_shot_velocity_px,
                    "Intra-Shot Jerk (px/f²)": b.center_metrics.mean_intra_shot_jerk_px,
                    "Smoothness Index": b.center_metrics.smoothness_index,
                    "Time (s)": b.center_metrics.processing_time_sec,
                    "Effective FPS": b.center_metrics.effective_fps,
                },
            ]
        )
        st.dataframe(comp_table, use_container_width=True, hide_index=True)


def main() -> None:
    st.title("🎬 Intelligent Multi-Ratio Video Reframer")
    st.caption(
        "AI-powered landscape-to-vertical/square reframing inspired by multi-ratio video resizing concepts "
        "(PySceneDetect + MediaPipe + YOLOv8 + Audio-Visual Speaker Detection + Shot-Aware Smoothing + FFmpeg)."
    )

    with st.sidebar:
        st.header("Reframing Settings")
        target_ratios = st.multiselect(
            "Target Aspect Ratios",
            options=list(ASPECT_RATIOS.keys()),
            default=["9:16"],
        )
        mode_str = st.selectbox(
            "Pipeline Mode",
            options=[ReframeMode.ADVANCED.value, ReframeMode.MVP.value],
            index=0,
            help="Advanced uses Hungarian tracking, active speaker detection, and bidirectional smoothing.",
        )
        smoothing_str = st.selectbox(
            "Temporal Smoothing",
            options=[s.value for s in SmoothingMethod],
            index=2,
        )
        detect_stride = st.slider("Detection Stride (frames)", 1, 6, 2)
        enable_yolo = st.checkbox("Enable YOLOv8 Object/Person Detection", value=True)
        enable_speaker = st.checkbox("Enable Active Speaker Detection", value=True)
        render_cmp = st.checkbox("Render Side-by-Side Comparison", value=True)

    uploaded = st.file_uploader(
        "Upload a landscape video (MP4 / MOV / MKV)",
        type=["mp4", "mov", "mkv", "avi"],
    )

    demo_files = sorted(DEMO_DIR.glob("*.mp4")) if DEMO_DIR.exists() else []
    selected_demo: Path | None = None
    if not uploaded and demo_files:
        demo_choice = st.selectbox(
            "Or select a local test video:",
            options=["(None)"] + [p.name for p in demo_files],
        )
        if demo_choice != "(None)":
            selected_demo = DEMO_DIR / demo_choice

    source_path: Path | None = None
    if uploaded is not None:
        if "upload_dir" not in st.session_state:
            st.session_state["upload_dir"] = tempfile.mkdtemp(prefix="reframer_ui_")
        upload_path = Path(st.session_state["upload_dir"]) / uploaded.name
        upload_path.write_bytes(uploaded.getbuffer())
        source_path = upload_path
    elif selected_demo is not None:
        source_path = selected_demo

    if source_path is not None:
        st.markdown("#### Source Video")
        st.video(str(source_path))

        if st.button("🚀 Reframe Video", type="primary", disabled=not target_ratios):
            out_dir = Path(tempfile.mkdtemp(prefix="reframer_out_"))
            results: dict[str, ReframeResult] = {}
            progress_bar = st.progress(0.0, text="Starting pipeline...")

            for r_idx, ratio in enumerate(target_ratios):
                cfg = ReframeConfig(
                    aspect_ratio=ratio,
                    mode=ReframeMode(mode_str),
                    smoothing_method=SmoothingMethod(smoothing_str),
                    detect_stride=detect_stride,
                    enable_yolo=enable_yolo,
                    enable_active_speaker=enable_speaker,
                )

                def _cb(stage: str, pct: float, ri: int = r_idx, rr: str = ratio) -> None:
                    overall = (ri + pct) / max(1, len(target_ratios))
                    progress_bar.progress(
                        min(1.0, overall),
                        text=f"[{rr}] {stage.replace('_', ' ').title()} ({pct * 100:.0f}%)",
                    )

                results[ratio] = reframe_video(
                    source_video=source_path,
                    output_dir=out_dir / ratio.replace(":", "x"),
                    config=cfg,
                    render_center_baseline=True,
                    render_comparison=render_cmp,
                    progress_callback=_cb,
                )

            st.session_state["results"] = results
            st.success("Reframing complete!")

    if "results" in st.session_state and st.session_state["results"]:
        results: dict[str, ReframeResult] = st.session_state["results"]
        tabs = st.tabs(list(results.keys()))
        for tab, (ratio, res) in zip(tabs, results.items()):
            with tab:
                _render_result_tab(ratio, res)

        all_bench = {
            ratio: res.benchmark.to_dict()
            for ratio, res in results.items()
            if res.benchmark is not None
        }
        if all_bench:
            st.download_button(
                "📊 Download Benchmark JSON",
                data=json.dumps(all_bench, indent=2),
                file_name="reframer_benchmark.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()
