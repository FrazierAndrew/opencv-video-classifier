import tempfile
import unittest
from pathlib import Path

import numpy as np

from calibration import ScaleCalibration


class ScaleCalibrationTests(unittest.TestCase):
    def make_calibration(self) -> ScaleCalibration:
        return ScaleCalibration.from_reference(
            reference_pixels=250.0,
            reference_length=2.5,
            unit="m",
            reference_axis="horizontal",
            frame_width=1280,
            frame_height=720,
        )

    def test_reference_builds_pixels_per_unit_scale(self) -> None:
        calibration = self.make_calibration()
        self.assertEqual(calibration.pixels_per_unit, 100.0)
        self.assertEqual(calibration.pixels_to_units(50.0), 0.5)
        self.assertEqual(calibration.velocity_to_units(100.0, -50.0), (1.0, -0.5))

    def test_round_trip_json(self) -> None:
        calibration = self.make_calibration()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "calibration.json"
            calibration.save(path)
            loaded = ScaleCalibration.load(path)
        self.assertEqual(loaded, calibration)

    def test_resolution_must_match(self) -> None:
        calibration = self.make_calibration()
        matching = np.zeros((720, 1280, 3), dtype=np.uint8)
        different = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertTrue(calibration.matches_frame(matching))
        self.assertFalse(calibration.matches_frame(different))

    def test_invalid_reference_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ScaleCalibration.from_reference(
                reference_pixels=0,
                reference_length=1,
                unit="m",
                reference_axis="horizontal",
                frame_width=640,
                frame_height=480,
            )


if __name__ == "__main__":
    unittest.main()

