import unittest

from calibration import ScaleCalibration
from detector import Detection
from tracking import CentroidVelocityTracker


def calibration() -> ScaleCalibration:
    return ScaleCalibration.from_reference(
        reference_pixels=100.0,
        reference_length=1.0,
        unit="m",
        reference_axis="horizontal",
        frame_width=640,
        frame_height=480,
    )


def detection(
    x1: int,
    y1: int = 10,
    x2: int | None = None,
    y2: int = 30,
    label: str = "person",
) -> Detection:
    return Detection(
        label=label,
        confidence=0.9,
        box=(x1, y1, x2 if x2 is not None else x1 + 20, y2),
    )


class CentroidVelocityTrackerTests(unittest.TestCase):
    def test_stable_id_and_real_world_velocity(self) -> None:
        tracker = CentroidVelocityTracker(smoothing_window=3)
        first = tracker.update(
            [detection(0)],
            timestamp_s=1.0,
            calibration=calibration(),
        )[0]
        second = tracker.update(
            [detection(50)],
            timestamp_s=1.5,
            calibration=calibration(),
        )[0]

        self.assertEqual(first.track_id, second.track_id)
        self.assertIsNone(first.speed_units_s)
        self.assertAlmostEqual(second.velocity_px_s[0], 100.0)
        self.assertAlmostEqual(second.velocity_units_s[0], 1.0)
        self.assertAlmostEqual(second.speed_units_s or 0.0, 1.0)

    def test_velocity_is_vector_smoothed_before_speed(self) -> None:
        tracker = CentroidVelocityTracker(smoothing_window=2)
        tracker.update([detection(0)], timestamp_s=1.0, calibration=calibration())
        tracker.update([detection(50)], timestamp_s=1.5, calibration=calibration())
        third = tracker.update(
            [detection(150)],
            timestamp_s=2.0,
            calibration=calibration(),
        )[0]

        self.assertAlmostEqual(third.velocity_px_s[0], 150.0)
        self.assertAlmostEqual(third.speed_units_s or 0.0, 1.5)

    def test_association_is_class_aware(self) -> None:
        tracker = CentroidVelocityTracker()
        person = tracker.update(
            [detection(0, label="person")],
            timestamp_s=1.0,
            calibration=None,
        )[0]
        dog = tracker.update(
            [detection(2, label="dog")],
            timestamp_s=1.1,
            calibration=None,
        )[0]
        self.assertNotEqual(person.track_id, dog.track_id)

    def test_long_observation_gap_does_not_emit_misleading_velocity(self) -> None:
        tracker = CentroidVelocityTracker(max_velocity_interval_s=0.5)
        tracker.update([detection(0)], timestamp_s=1.0, calibration=calibration())
        result = tracker.update(
            [detection(20)],
            timestamp_s=2.0,
            calibration=calibration(),
        )[0]
        self.assertIsNone(result.velocity_px_s)
        self.assertIsNone(result.speed_units_s)

    def test_distant_detection_starts_a_new_track(self) -> None:
        tracker = CentroidVelocityTracker(max_match_distance_px=30)
        first = tracker.update(
            [detection(0, x2=10)],
            timestamp_s=1.0,
            calibration=None,
        )[0]
        second = tracker.update(
            [detection(300, x2=310)],
            timestamp_s=1.1,
            calibration=None,
        )[0]
        self.assertNotEqual(first.track_id, second.track_id)


if __name__ == "__main__":
    unittest.main()

