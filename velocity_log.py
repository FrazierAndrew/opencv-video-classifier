"""CSV and throttled console output for per-object velocity readings."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from calibration import ScaleCalibration
from tracking import TrackedDetection

CSV_FIELDS = [
    "timestamp_local",
    "capture_monotonic_s",
    "frame_index",
    "measured_fps",
    "track_id",
    "label",
    "confidence",
    "centroid_x_px",
    "centroid_y_px",
    "track_dt_s",
    "vx_px_s",
    "vy_px_s",
    "speed_px_s",
    "pixels_per_unit",
    "unit",
    "vx_unit_s",
    "vy_unit_s",
    "speed_unit_s",
]


class VelocityLogger:
    def __init__(self, path: Path, console_interval_s: float = 0.5) -> None:
        if console_interval_s < 0:
            raise ValueError("console_interval_s cannot be negative")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_FIELDS)
        self._writer.writeheader()
        self._console_interval_s = console_interval_s
        self._last_console_time: dict[int, float] = {}

    def log(
        self,
        *,
        frame_index: int,
        capture_timestamp_s: float,
        measured_fps: float | None,
        tracks: list[TrackedDetection],
        calibration: ScaleCalibration | None,
    ) -> None:
        wall_time = datetime.now().astimezone().isoformat(timespec="milliseconds")
        for track in tracks:
            vx_px_s, vy_px_s = track.velocity_px_s or (None, None)
            vx_unit_s, vy_unit_s = track.velocity_units_s or (None, None)
            self._writer.writerow(
                {
                    "timestamp_local": wall_time,
                    "capture_monotonic_s": _number(capture_timestamp_s),
                    "frame_index": frame_index,
                    "measured_fps": _number(measured_fps),
                    "track_id": track.track_id,
                    "label": track.detection.label,
                    "confidence": _number(track.detection.confidence),
                    "centroid_x_px": _number(track.centroid_px[0]),
                    "centroid_y_px": _number(track.centroid_px[1]),
                    "track_dt_s": _number(track.frame_dt_s),
                    "vx_px_s": _number(vx_px_s),
                    "vy_px_s": _number(vy_px_s),
                    "speed_px_s": _number(track.speed_px_s),
                    "pixels_per_unit": _number(
                        calibration.pixels_per_unit if calibration else None
                    ),
                    "unit": calibration.unit if calibration else "",
                    "vx_unit_s": _number(vx_unit_s),
                    "vy_unit_s": _number(vy_unit_s),
                    "speed_unit_s": _number(track.speed_units_s),
                }
            )
            self._maybe_print(track, capture_timestamp_s, measured_fps, calibration)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def _maybe_print(
        self,
        track: TrackedDetection,
        timestamp_s: float,
        measured_fps: float | None,
        calibration: ScaleCalibration | None,
    ) -> None:
        if track.speed_px_s is None:
            return
        last_time = self._last_console_time.get(track.track_id)
        if (
            last_time is not None
            and timestamp_s - last_time < self._console_interval_s
        ):
            return
        self._last_console_time[track.track_id] = timestamp_s
        fps_text = f"{measured_fps:.1f}" if measured_fps is not None else "warming"

        if calibration is not None and track.speed_units_s is not None:
            vx, vy = track.velocity_units_s or (0.0, 0.0)
            velocity_text = (
                f"speed={track.speed_units_s:.3f} {calibration.unit}/s "
                f"vx={vx:+.3f} vy={vy:+.3f}"
            )
        else:
            vx, vy = track.velocity_px_s or (0.0, 0.0)
            velocity_text = (
                f"UNCALIBRATED speed={track.speed_px_s:.1f} px/s "
                f"vx={vx:+.1f} vy={vy:+.1f}"
            )

        print(
            f"[FPS {fps_text}] track={track.track_id} "
            f"{track.detection.label} {velocity_text}",
            flush=True,
        )


def _number(value: float | None) -> str | float:
    return "" if value is None else round(value, 6)

