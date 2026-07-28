"""Swappable pixel-to-real-world scale calibration.

This first implementation uses a manually selected reference of known length.
It intentionally does not assume camera field of view, height, angle, or focal
length. The resulting scale is only valid near the plane/depth where the
reference was measured.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

SUPPORTED_UNITS = {"m", "ft"}
SUPPORTED_AXES = {"horizontal", "vertical"}


@dataclass(frozen=True)
class ScaleCalibration:
    """A local image scale measured at one scene plane.

    One scalar is applied to both image axes. That is only a useful
    approximation when the motion plane is close to fronto-parallel; a tilted
    floor/wall has a spatially varying projective scale.
    """

    pixels_per_unit: float
    unit: str
    reference_length: float
    reference_pixels: float
    reference_axis: str
    frame_width: int
    frame_height: int
    created_at_utc: str

    @classmethod
    def from_reference(
        cls,
        *,
        reference_pixels: float,
        reference_length: float,
        unit: str,
        reference_axis: str,
        frame_width: int,
        frame_height: int,
    ) -> "ScaleCalibration":
        if reference_pixels <= 0:
            raise ValueError("reference_pixels must be positive")
        if reference_length <= 0:
            raise ValueError("reference_length must be positive")
        if unit not in SUPPORTED_UNITS:
            raise ValueError(f"unit must be one of {sorted(SUPPORTED_UNITS)}")
        if reference_axis not in SUPPORTED_AXES:
            raise ValueError(
                f"reference_axis must be one of {sorted(SUPPORTED_AXES)}"
            )
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame dimensions must be positive")

        return cls(
            pixels_per_unit=reference_pixels / reference_length,
            unit=unit,
            reference_length=reference_length,
            reference_pixels=reference_pixels,
            reference_axis=reference_axis,
            frame_width=frame_width,
            frame_height=frame_height,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
        )

    def pixels_to_units(self, pixels: float) -> float:
        return pixels / self.pixels_per_unit

    def velocity_to_units(
        self, vx_px_s: float, vy_px_s: float
    ) -> tuple[float, float]:
        return (
            self.pixels_to_units(vx_px_s),
            self.pixels_to_units(vy_px_s),
        )

    def matches_frame(self, frame: np.ndarray) -> bool:
        height, width = frame.shape[:2]
        return width == self.frame_width and height == self.frame_height

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, **asdict(self)}
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ScaleCalibration":
        payload = json.loads(path.read_text(encoding="utf-8"))
        version = payload.pop("version", None)
        if version != 1:
            raise ValueError(f"Unsupported calibration file version: {version!r}")
        return cls(**payload)


class ScaleCalibrator(Protocol):
    """Interface for replacing manual calibration later."""

    def calibrate(
        self,
        frame: np.ndarray,
        *,
        reference_length: float,
        unit: str,
        reference_axis: str,
    ) -> ScaleCalibration | None: ...


class ManualReferenceCalibrator:
    """Measure a known object/distance by selecting a rectangle in one frame."""

    WINDOW = "Calibration: select known reference, ENTER confirms, C cancels"

    def calibrate(
        self,
        frame: np.ndarray,
        *,
        reference_length: float,
        unit: str,
        reference_axis: str,
    ) -> ScaleCalibration | None:
        if reference_length <= 0:
            raise ValueError("reference_length must be positive")
        if unit not in SUPPORTED_UNITS:
            raise ValueError(f"unit must be one of {sorted(SUPPORTED_UNITS)}")
        if reference_axis not in SUPPORTED_AXES:
            raise ValueError(
                f"reference_axis must be one of {sorted(SUPPORTED_AXES)}"
            )

        preview = frame.copy()
        axis_word = "WIDTH" if reference_axis == "horizontal" else "HEIGHT"
        cv2.putText(
            preview,
            f"Box the reference so its {axis_word} = {reference_length:g} {unit}",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        x, y, width, height = cv2.selectROI(
            self.WINDOW,
            preview,
            showCrosshair=True,
            fromCenter=False,
        )
        del x, y
        try:
            cv2.destroyWindow(self.WINDOW)
        except cv2.error:
            pass

        reference_pixels = float(width if reference_axis == "horizontal" else height)
        if reference_pixels < 2:
            return None

        frame_height, frame_width = frame.shape[:2]
        return ScaleCalibration.from_reference(
            reference_pixels=reference_pixels,
            reference_length=reference_length,
            unit=unit,
            reference_axis=reference_axis,
            frame_width=frame_width,
            frame_height=frame_height,
        )
