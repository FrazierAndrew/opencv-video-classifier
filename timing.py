"""Measured webcam timing.

OpenCV camera properties pass through backend, driver, and hardware layers, so
the requested/reported FPS is not treated as ground truth. Velocity uses
monotonic timestamps captured immediately after each successful cap.read().
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class CaptureTiming:
    timestamp_s: float
    frame_interval_s: float | None
    measured_fps: float | None


class CaptureRateMeter:
    def __init__(self, window_size: int = 30, max_interval_s: float = 1.0) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        if max_interval_s <= 0:
            raise ValueError("max_interval_s must be positive")
        self._intervals: deque[float] = deque(maxlen=window_size)
        self._last_timestamp_s: float | None = None
        self._max_interval_s = max_interval_s

    def reset(self) -> None:
        self._intervals.clear()
        self._last_timestamp_s = None

    def update(self, timestamp_s: float) -> CaptureTiming:
        interval: float | None = None
        if self._last_timestamp_s is not None:
            candidate = timestamp_s - self._last_timestamp_s
            if 0 < candidate <= self._max_interval_s:
                interval = candidate
                self._intervals.append(candidate)
            else:
                self._intervals.clear()
        self._last_timestamp_s = timestamp_s

        measured_fps = None
        if self._intervals:
            mean_interval = sum(self._intervals) / len(self._intervals)
            measured_fps = 1.0 / mean_interval
        return CaptureTiming(timestamp_s, interval, measured_fps)

