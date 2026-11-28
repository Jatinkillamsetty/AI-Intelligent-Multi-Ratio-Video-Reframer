"""Shot-aware temporal crop smoothing (Deadband, EMA, Kalman, Savitzky-Golay)."""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from reframer.config import CropBox, ReframeConfig, Shot, SmoothingMethod
from reframer.saliency import build_crop_box


def _apply_deadband(values: np.ndarray, threshold_px: float) -> np.ndarray:
    """Suppress micro-jitter smaller than `threshold_px` with hysteresis."""
    if values.size <= 1 or threshold_px <= 0.0:
        return values.copy()

    out = np.empty_like(values, dtype=np.float64)
    anchor = float(values[0])
    out[0] = anchor
    for i in range(1, values.size):
        diff = float(values[i]) - anchor
        if abs(diff) > threshold_px:
            anchor = float(values[i]) - np.sign(diff) * threshold_px * 0.5
        out[i] = anchor
    return out


def _smooth_ema(values: np.ndarray, alpha: float) -> np.ndarray:
    if values.size <= 1:
        return values.copy()
    out = np.empty_like(values, dtype=np.float64)
    out[0] = values[0]
    for i in range(1, values.size):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _smooth_kalman_1d(
    values: np.ndarray,
    process_var: float = 0.35,
    meas_var: float = 18.0,
) -> np.ndarray:
    """1D constant-velocity Kalman filter for smooth camera pan trajectories."""
    n = values.size
    if n <= 1:
        return values.copy()

    x = np.array([float(values[0]), 0.0], dtype=np.float64)
    P = np.array([[10.0, 0.0], [0.0, 2.0]], dtype=np.float64)
    F = np.array([[1.0, 1.0], [0.0, 0.92]], dtype=np.float64)
    H = np.array([[1.0, 0.0]], dtype=np.float64)
    Q = np.array([[process_var * 0.25, process_var * 0.5], [process_var * 0.5, process_var]], dtype=np.float64)
    R = np.array([[meas_var]], dtype=np.float64)
    I2 = np.eye(2, dtype=np.float64)

    out = np.empty(n, dtype=np.float64)
    out[0] = x[0]

    for i in range(1, n):
        x = F @ x
        P = F @ P @ F.T + Q

        z = float(values[i])
        y = z - float((H @ x)[0])
        S = float((H @ P @ H.T + R)[0, 0])
        K = (P @ H.T)[:, 0] / max(1e-9, S)
        x = x + K * y
        P = (I2 - np.outer(K, H)) @ P
        out[i] = x[0]

    return out


def _smooth_savgol(values: np.ndarray, window_frames: int) -> np.ndarray:
    n = values.size
    if n < 5:
        return _smooth_ema(values, alpha=0.35)
    win = min(window_frames, n if n % 2 == 1 else n - 1)
    if win < 5:
        return _smooth_ema(values, alpha=0.35)
    if win % 2 == 0:
        win -= 1
    return savgol_filter(values, window_length=win, polyorder=2, mode="interp")


def _clamp_velocity(values: np.ndarray, max_step_px: float) -> np.ndarray:
    if values.size <= 1 or max_step_px <= 0.0:
        return values.copy()
    out = np.empty_like(values, dtype=np.float64)
    out[0] = values[0]
    for i in range(1, values.size):
        delta = values[i] - out[i - 1]
        if abs(delta) > max_step_px:
            delta = float(np.sign(delta) * max_step_px)
        out[i] = out[i - 1] + delta
    return out


def smooth_crop_trajectory(
    raw_crops: list[CropBox],
    shots: list[Shot],
    src_w: int,
    src_h: int,
    fps: float,
    config: ReframeConfig,
) -> list[CropBox]:
    """Smooth crop trajectories per shot without bleeding motion across cuts."""
    if not raw_crops:
        return []

    smoothed: list[CropBox] = list(raw_crops)
    deadband_px = config.deadband_ratio * src_w
    max_step_px = config.max_pan_speed_ratio * src_w
    savgol_win = max(5, int(round(config.savgol_window_sec * max(1.0, fps))))
    if savgol_win % 2 == 0:
        savgol_win += 1

    for shot in shots:
        s = max(0, shot.start_frame)
        e = min(len(raw_crops), shot.end_frame)
        if e <= s:
            continue

        segment = raw_crops[s:e]
        cxs = np.asarray([c.cx for c in segment], dtype=np.float64)
        cys = np.asarray([c.cy for c in segment], dtype=np.float64)

        cxs_db = _apply_deadband(cxs, deadband_px)
        cys_db = _apply_deadband(cys, deadband_px * 0.8)

        if config.smoothing_method == SmoothingMethod.EMA:
            sx = _smooth_ema(cxs_db, config.ema_alpha)
            sy = _smooth_ema(cys_db, config.ema_alpha)
        elif config.smoothing_method == SmoothingMethod.KALMAN:
            sx = _smooth_kalman_1d(cxs_db)
            sy = _smooth_kalman_1d(cys_db)
        else:
            sx = _smooth_savgol(cxs_db, savgol_win)
            sy = _smooth_savgol(cys_db, savgol_win)

        sx = _clamp_velocity(sx, max_step_px)
        sy = _clamp_velocity(sy, max_step_px)

        for offset, orig in enumerate(segment):
            smoothed[s + offset] = build_crop_box(
                frame_idx=orig.frame_idx,
                shot_idx=shot.index,
                cx=float(sx[offset]),
                cy=float(sy[offset]),
                crop_w=orig.w,
                crop_h=orig.h,
                src_w=src_w,
                src_h=src_h,
                reason=orig.reason,
            )

    return smoothed
