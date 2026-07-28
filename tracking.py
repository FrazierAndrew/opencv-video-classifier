"""Minimal class-aware centroid tracking and velocity estimation.

Kept simple on purpose - just numpy, no appearance/ReID features. Same-class
objects that cross or disappear for too long can swap IDs.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from calibration import ScaleCalibration
from detector import Detection

Box = tuple[int, int, int, int]
Point = tuple[float, float]
Velocity = tuple[float, float]


@dataclass(frozen=True)
class TrackedDetection:
    track_id: int
    detection: Detection
    centroid_px: Point
    frame_dt_s: float | None
    velocity_px_s: Velocity | None
    speed_px_s: float | None
    velocity_units_s: Velocity | None
    speed_units_s: float | None


@dataclass
class _TrackState:
    track_id: int
    label: str
    box: Box
    centroid_px: Point
    last_timestamp_s: float
    velocity_history_px_s: deque[Velocity]
    missed_frames: int = 0


class CentroidVelocityTracker:
    """Associate same-class boxes and estimate smoothed centroid velocity."""

    def __init__(
        self,
        *,
        smoothing_window: int = 5,
        max_missed_frames: int = 8,
        max_match_distance_px: float = 120.0,
        max_velocity_interval_s: float = 0.75,
    ) -> None:
        if smoothing_window < 1:
            raise ValueError("smoothing_window must be at least 1")
        if max_missed_frames < 0:
            raise ValueError("max_missed_frames cannot be negative")
        if max_match_distance_px <= 0:
            raise ValueError("max_match_distance_px must be positive")
        if max_velocity_interval_s <= 0:
            raise ValueError("max_velocity_interval_s must be positive")

        self.smoothing_window = smoothing_window
        self.max_missed_frames = max_missed_frames
        self.max_match_distance_px = max_match_distance_px
        self.max_velocity_interval_s = max_velocity_interval_s
        self._tracks: dict[int, _TrackState] = {}
        self._next_track_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    def reset_motion(self) -> None:
        """Keep IDs but discard velocity history after calibration/UI pauses."""
        for track in self._tracks.values():
            track.velocity_history_px_s.clear()

    def update(
        self,
        detections: list[Detection],
        *,
        timestamp_s: float,
        calibration: ScaleCalibration | None,
    ) -> list[TrackedDetection]:
        centroids = [_centroid(det.box) for det in detections]
        matches = self._associate(detections, centroids)
        matched_track_ids = {track_id for track_id, _ in matches}
        matched_detection_indices = {det_index for _, det_index in matches}
        output_by_detection: dict[int, TrackedDetection] = {}

        for track_id, detection_index in matches:
            state = self._tracks[track_id]
            detection = detections[detection_index]
            centroid = centroids[detection_index]
            dt_s = timestamp_s - state.last_timestamp_s

            velocity_px_s: Velocity | None = None
            speed_px_s: float | None = None
            velocity_units_s: Velocity | None = None
            speed_units_s: float | None = None

            if 0 < dt_s <= self.max_velocity_interval_s:
                raw_velocity = (
                    (centroid[0] - state.centroid_px[0]) / dt_s,
                    (centroid[1] - state.centroid_px[1]) / dt_s,
                )
                state.velocity_history_px_s.append(raw_velocity)
                velocity_px_s = _mean_velocity(state.velocity_history_px_s)
                speed_px_s = math.hypot(*velocity_px_s)

                if calibration is not None:
                    velocity_units_s = calibration.velocity_to_units(*velocity_px_s)
                    speed_units_s = math.hypot(*velocity_units_s)
            else:
                state.velocity_history_px_s.clear()
                dt_s = None

            state.box = detection.box
            state.centroid_px = centroid
            state.last_timestamp_s = timestamp_s
            state.missed_frames = 0

            output_by_detection[detection_index] = TrackedDetection(
                track_id=track_id,
                detection=detection,
                centroid_px=centroid,
                frame_dt_s=dt_s,
                velocity_px_s=velocity_px_s,
                speed_px_s=speed_px_s,
                velocity_units_s=velocity_units_s,
                speed_units_s=speed_units_s,
            )

        for track_id, state in list(self._tracks.items()):
            if track_id in matched_track_ids:
                continue
            state.missed_frames += 1
            if state.missed_frames > self.max_missed_frames:
                del self._tracks[track_id]

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detection_indices:
                continue
            centroid = centroids[detection_index]
            track_id = self._next_track_id
            self._next_track_id += 1
            self._tracks[track_id] = _TrackState(
                track_id=track_id,
                label=detection.label,
                box=detection.box,
                centroid_px=centroid,
                last_timestamp_s=timestamp_s,
                velocity_history_px_s=deque(maxlen=self.smoothing_window),
            )
            output_by_detection[detection_index] = TrackedDetection(
                track_id=track_id,
                detection=detection,
                centroid_px=centroid,
                frame_dt_s=None,
                velocity_px_s=None,
                speed_px_s=None,
                velocity_units_s=None,
                speed_units_s=None,
            )

        return [output_by_detection[index] for index in range(len(detections))]

    def _associate(
        self,
        detections: list[Detection],
        centroids: list[Point],
    ) -> list[tuple[int, int]]:
        candidates: list[tuple[float, int, int]] = []
        for track_id, state in self._tracks.items():
            for detection_index, detection in enumerate(detections):
                if detection.label != state.label:
                    continue
                centroid = centroids[detection_index]
                distance = math.dist(state.centroid_px, centroid)
                scale = max(_box_diagonal(state.box), _box_diagonal(detection.box), 1.0)
                allowed_distance = max(self.max_match_distance_px, 1.5 * scale)
                if distance > allowed_distance:
                    continue
                cost = distance / scale + 0.25 * (1.0 - _iou(state.box, detection.box))
                candidates.append((cost, track_id, detection_index))

        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        matches: list[tuple[int, int]] = []
        for _, track_id, detection_index in sorted(candidates):
            if track_id in matched_tracks or detection_index in matched_detections:
                continue
            matched_tracks.add(track_id)
            matched_detections.add(detection_index)
            matches.append((track_id, detection_index))
        return matches


def _centroid(box: Box) -> Point:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _box_diagonal(box: Box) -> float:
    x1, y1, x2, y2 = box
    return math.hypot(max(0, x2 - x1), max(0, y2 - y1))


def _iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    intersection_width = max(0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    a_area = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    b_area = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = a_area + b_area - intersection
    return intersection / union if union > 0 else 0.0


def _mean_velocity(values: deque[Velocity]) -> Velocity:
    count = len(values)
    return (
        sum(value[0] for value in values) / count,
        sum(value[1] for value in values) / count,
    )
