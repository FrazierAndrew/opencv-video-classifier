"""
OpenCV DNN object detector using MobileNet-SSD (Caffe).

MobileNet-SSD detects 20 Pascal VOC classes (person, car, dog, etc.).
This is the model used in most OpenCV DNN tutorials.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

LABELS = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

INPUT_SIZE = (300, 300)


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2


class ObjectDetector:
    def __init__(
        self,
        models_dir: Path,
        confidence_threshold: float = 0.4,
    ) -> None:
        prototxt = models_dir / "MobileNetSSD_deploy.prototxt"
        weights = models_dir / "MobileNetSSD_deploy.caffemodel"

        if not prototxt.exists() or not weights.exists():
            raise FileNotFoundError(
                f"Model files missing in {models_dir}. Run: python download_models.py"
            )

        # readNetFromCaffe loads a Caffe model into OpenCV's DNN backend
        # (it can also load TensorFlow, ONNX, Darknet, etc.)
        self.net = cv2.dnn.readNetFromCaffe(str(prototxt), str(weights))
        self.confidence_threshold = confidence_threshold

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """
        Run inference on a single BGR frame (OpenCV's default color order).

        Pipeline:
          1. blobFromImage — resize, subtract mean, swap RB→BR for the network
          2. setInput + forward — run the neural net
          3. parse output rows into bounding boxes scaled back to frame size
        """
        h, w = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=0.007843,  # 1/127.5
            size=INPUT_SIZE,
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        self.net.setInput(blob)
        detections_raw = self.net.forward()

        results: list[Detection] = []
        for i in range(detections_raw.shape[2]):
            confidence = float(detections_raw[0, 0, i, 2])
            if confidence < self.confidence_threshold:
                continue

            class_id = int(detections_raw[0, 0, i, 1])
            if class_id < 0 or class_id >= len(LABELS):
                continue

            box = detections_raw[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)

            results.append(
                Detection(
                    label=LABELS[class_id],
                    confidence=confidence,
                    box=(x1, y1, x2, y2),
                )
            )

        return results

    @staticmethod
    def draw(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = det.box
            label = f"{det.label}: {det.confidence:.0%}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                frame,
                (x1, y1 - th - baseline - 4),
                (x1 + tw, y1),
                (0, 255, 0),
                cv2.FILLED,
            )
            cv2.putText(
                frame,
                label,
                (x1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        return frame
