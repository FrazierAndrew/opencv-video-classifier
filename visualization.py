"""Live overlay for tracked detections, measured FPS, and calibration state."""

from __future__ import annotations

import cv2
import numpy as np

from calibration import ScaleCalibration
from tracking import TrackedDetection


def draw_velocity_overlay(
    frame: np.ndarray,
    tracks: list[TrackedDetection],
    *,
    measured_fps: float | None,
    processing_ms: float,
    calibration: ScaleCalibration | None,
) -> np.ndarray:
    height, width = frame.shape[:2]

    for track in tracks:
        x1, y1, x2, y2 = track.detection.box
        x1 = max(0, min(width - 1, x1))
        x2 = max(0, min(width - 1, x2))
        y1 = max(0, min(height - 1, y1))
        y2 = max(0, min(height - 1, y2))
        color = _track_color(track.track_id)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = _track_label(track, calibration)
        _draw_label(frame, label, x1, y1, color)

        if track.velocity_px_s is not None:
            cx, cy = map(int, track.centroid_px)
            vx, vy = track.velocity_px_s
            # The arrow shows about 0.15 seconds of image-plane motion.
            end_x = int(max(0, min(width - 1, cx + vx * 0.15)))
            end_y = int(max(0, min(height - 1, cy + vy * 0.15)))
            cv2.arrowedLine(
                frame,
                (cx, cy),
                (end_x, end_y),
                color,
                2,
                cv2.LINE_AA,
                tipLength=0.25,
            )

    fps_text = f"{measured_fps:.1f}" if measured_fps is not None else "warming up"
    cv2.putText(
        frame,
        f"Measured capture FPS: {fps_text} | processing: {processing_ms:.1f} ms",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if calibration is None:
        calibration_text = "UNCALIBRATED - run with --reference-length, then press C"
        status_color = (0, 180, 255)
    else:
        calibration_text = (
            f"Scale: {calibration.pixels_per_unit:.2f} px/{calibration.unit} "
            f"({calibration.reference_axis}) | C recalibrates"
        )
        status_color = (80, 230, 120)
    cv2.putText(
        frame,
        calibration_text,
        (10, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        status_color,
        2,
        cv2.LINE_AA,
    )
    return frame


def _track_label(
    track: TrackedDetection, calibration: ScaleCalibration | None
) -> str:
    prefix = (
        f"#{track.track_id} {track.detection.label} "
        f"{track.detection.confidence:.0%}"
    )
    if calibration is None:
        return f"{prefix} | calibrate for real units"
    if track.speed_units_s is None:
        return f"{prefix} | velocity warming up"
    vx, vy = track.velocity_units_s or (0.0, 0.0)
    return (
        f"{prefix} | {track.speed_units_s:.2f} {calibration.unit}/s "
        f"({vx:+.2f}, {vy:+.2f})"
    )


def _draw_label(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
    )
    frame_height, frame_width = frame.shape[:2]
    left = max(0, min(frame_width - text_width - 6, x))
    bottom = y if y >= text_height + baseline + 8 else y + text_height + baseline + 8
    bottom = min(frame_height - 1, bottom)
    top = max(0, bottom - text_height - baseline - 6)
    cv2.rectangle(
        frame,
        (left, top),
        (min(frame_width - 1, left + text_width + 6), bottom),
        color,
        cv2.FILLED,
    )
    cv2.putText(
        frame,
        text,
        (left + 3, bottom - baseline - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )


def _track_color(track_id: int) -> tuple[int, int, int]:
    # Deterministic, bright BGR color without an extra dependency.
    return (
        70 + (track_id * 67) % 160,
        70 + (track_id * 97) % 160,
        70 + (track_id * 37) % 160,
    )

