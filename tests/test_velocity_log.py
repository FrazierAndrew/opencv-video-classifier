import csv
import tempfile
import unittest
from pathlib import Path

from calibration import ScaleCalibration
from detector import Detection
from tracking import TrackedDetection
from velocity_log import VelocityLogger


class VelocityLoggerTests(unittest.TestCase):
    def test_csv_contains_pixel_and_real_world_velocity(self) -> None:
        scale = ScaleCalibration.from_reference(
            reference_pixels=100,
            reference_length=1,
            unit="m",
            reference_axis="horizontal",
            frame_width=640,
            frame_height=480,
        )
        track = TrackedDetection(
            track_id=7,
            detection=Detection("person", 0.91, (10, 10, 40, 80)),
            centroid_px=(25.0, 45.0),
            frame_dt_s=0.05,
            velocity_px_s=(100.0, 0.0),
            speed_px_s=100.0,
            velocity_units_s=(1.0, 0.0),
            speed_units_s=1.0,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "velocity.csv"
            logger = VelocityLogger(path, console_interval_s=999)
            logger.log(
                frame_index=2,
                capture_timestamp_s=123.4,
                measured_fps=20.0,
                tracks=[track],
                calibration=scale,
            )
            logger.close()
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["track_id"], "7")
        self.assertEqual(rows[0]["unit"], "m")
        self.assertEqual(float(rows[0]["speed_unit_s"]), 1.0)


if __name__ == "__main__":
    unittest.main()

