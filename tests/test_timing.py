import unittest

from timing import CaptureRateMeter


class CaptureRateMeterTests(unittest.TestCase):
    def test_measures_fps_from_observed_intervals(self) -> None:
        meter = CaptureRateMeter(window_size=3)
        first = meter.update(10.0)
        second = meter.update(10.1)
        third = meter.update(10.2)

        self.assertIsNone(first.measured_fps)
        self.assertAlmostEqual(second.frame_interval_s or 0.0, 0.1)
        self.assertAlmostEqual(third.measured_fps or 0.0, 10.0)

    def test_long_pause_resets_rate_window(self) -> None:
        meter = CaptureRateMeter(max_interval_s=0.5)
        meter.update(1.0)
        meter.update(1.1)
        after_pause = meter.update(3.0)
        self.assertIsNone(after_pause.frame_interval_s)
        self.assertIsNone(after_pause.measured_fps)


if __name__ == "__main__":
    unittest.main()

