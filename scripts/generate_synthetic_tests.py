"""Generate multi-shot 16:9 demo/test videos with real human subjects and synchronized audio."""

from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np
import ultralytics


def _write_wav(wav_path: Path, duration_sec: float, sample_rate: int = 16000) -> None:
    n_samples = int(duration_sec * sample_rate)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)
    env = np.where((t >= 2.0) & (t < 4.0), 0.7, 0.15)
    sig = env * (0.6 * np.sin(2 * math.pi * 220.0 * t) + 0.4 * np.sin(2 * math.pi * 440.0 * t))
    pcm = np.clip(sig * 28000.0, -32767, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def generate_multi_shot_demo(
    output_path: Path,
    width: int = 1280,
    height: int = 720,
    fps: float = 25.0,
) -> Path:
    """Create a 6-second (150-frame) 3-shot 16:9 test video with audio."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    assets_dir = Path(ultralytics.__file__).parent / "assets"
    zidane = cv2.imread(str(assets_dir / "zidane.jpg"))
    bus = cv2.imread(str(assets_dir / "bus.jpg"))
    if zidane is None or bus is None:
        raise FileNotFoundError("Could not load ultralytics sample assets.")

    person_a = cv2.resize(zidane[30:700, 740:1150], (320, 520))
    person_b = cv2.resize(bus[380:930, 40:350], (300, 520))

    raw_mp4 = output_path.with_suffix(".silent.mp4")
    wav_path = output_path.with_suffix(".wav")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_mp4), fourcc, fps, (width, height))

    total_frames = 150
    try:
        for i in range(total_frames):
            if i < 50:
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                frame[:, :] = (48, 38, 32)
                cv2.rectangle(frame, (0, 580), (width, height), (35, 28, 24), -1)
                x_pos = int(40 + i * 3.5)
                y_pos = 110 + int(6 * math.sin(i * 0.25))
                frame[y_pos : y_pos + person_a.shape[0], x_pos : x_pos + person_a.shape[1]] = person_a
            elif i < 100:
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                frame[:, :] = (210, 215, 220)
                shift = int((i - 50) * 1.5)
                crop_z = cv2.resize(zidane, (width, height))
                frame[:, shift:] = crop_z[:, : width - shift]
            else:
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                frame[:, :] = (45, 72, 55)
                cv2.rectangle(frame, (0, 600), (width, height), (35, 55, 42), -1)
                x_pos = int(930 - (i - 100) * 2.5)
                y_pos = 120
                frame[y_pos : y_pos + person_b.shape[0], x_pos : x_pos + person_b.shape[1]] = person_b

            writer.write(frame)
    finally:
        writer.release()

    _write_wav(wav_path, duration_sec=total_frames / fps)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(raw_mp4),
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    raw_mp4.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)
    return output_path


if __name__ == "__main__":
    out = generate_multi_shot_demo(
        Path(__file__).resolve().parent.parent / "outputs" / "demo_inputs" / "multi_shot_demo.mp4"
    )
    print(f"Generated demo video: {out}")
