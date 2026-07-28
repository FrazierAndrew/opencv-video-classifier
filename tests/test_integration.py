import unittest
from pathlib import Path

import numpy as np

from detector import ObjectDetector


class DetectorIntegrationTests(unittest.TestCase):
    def test_existing_mobilenet_detector_still_runs(self) -> None:
        root = Path(__file__).resolve().parents[1]
        detector = ObjectDetector(root / "models")
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        results = detector.detect(blank)
        self.assertIsInstance(results, list)


if __name__ == "__main__":
    unittest.main()

