"""
OpenCV video stream object classifier.

Usage:
  python download_models.py          # one-time: fetch MobileNet-SSD weights
  python main.py                     # webcam (device 0)
  python main.py --source 1          # second camera
  python main.py --source video.mp4  # video file
  python main.py --source rtsp://... # IP camera / stream URL

Controls while running:
  q / ESC  - quit
  s        - save current frame to captures/
  c        - calibrate/recalibrate from a known reference in the frame
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

from calibration import ManualReferenceCalibrator, ScaleCalibration
from detector import ObjectDetector
from timing import CaptureRateMeter
from tracking import CentroidVelocityTracker
from velocity_log import VelocityLogger
from visualization import draw_velocity_overlay

MODELS_DIR = Path(__file__).parent / "models"
CAPTURES_DIR = Path(__file__).parent / "captures"
LOGS_DIR = Path(__file__).parent / "logs"


def parse_source(source: str) -> int | str:
    """Turn CLI arg into something VideoCapture understands."""
    if source.isdigit():
        return int(source)
    return source


def open_capture(source: int | str) -> cv2.VideoCapture:
    """
    Open a video source.

    cv2.VideoCapture accepts:
      - int  → local camera index (0 = default webcam)
      - str  → file path, RTSP/HTTP URL, etc.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source!r}")
    return cap


def load_calibration(path: Path | None) -> ScaleCalibration | None:
    if path is None or not path.exists():
        return None
    calibration = ScaleCalibration.load(path)
    print(
        f"Loaded calibration from {path}: "
        f"{calibration.pixels_per_unit:.2f} px/{calibration.unit}"
    )
    print(
        "IMPORTANT: press C to recalibrate if the laptop, camera angle, "
        "resolution, reference plane, or working distance changed."
    )
    return calibration


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenCV video object classifier")
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index, video file path, or stream URL (default: 0)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.4,
        help="Minimum detection confidence 0–1 (default: 0.4)",
    )
    parser.add_argument(
        "--reference-length",
        type=float,
        help=(
            "Known length of the calibration reference in --unit. "
            "Press C in the live window to select it."
        ),
    )
    parser.add_argument(
        "--reference-axis",
        choices=("horizontal", "vertical"),
        default="horizontal",
        help=(
            "Which side of the selected calibration rectangle represents "
            "the known length (default: horizontal)"
        ),
    )
    parser.add_argument(
        "--unit",
        choices=("m", "ft"),
        default="m",
        help="Real-world calibration unit (default: m)",
    )
    parser.add_argument(
        "--calibration-file",
        type=Path,
        help=(
            "Optional JSON scale file to load/save. Recalibrate whenever "
            "the laptop or scene geometry changes."
        ),
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help="Velocity CSV path (default: timestamped file under logs/)",
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=5,
        help="Number of velocity samples in the moving average (default: 5)",
    )
    parser.add_argument(
        "--max-missed-frames",
        type=int,
        default=8,
        help="Keep a track alive through this many missed detections (default: 8)",
    )
    parser.add_argument(
        "--max-match-distance",
        type=float,
        default=120.0,
        help="Minimum centroid association gate in pixels (default: 120)",
    )
    parser.add_argument(
        "--console-interval",
        type=float,
        default=0.5,
        help="Seconds between console readings per track (default: 0.5)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without a preview window (requires an existing calibration file)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after this many frames; 0 means no limit (default: 0)",
    )
    args = parser.parse_args()

    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if args.reference_length is not None and args.reference_length <= 0:
        parser.error("--reference-length must be positive")
    if args.smoothing_window < 1:
        parser.error("--smoothing-window must be at least 1")
    if args.max_missed_frames < 0:
        parser.error("--max-missed-frames cannot be negative")
    if args.max_match_distance <= 0:
        parser.error("--max-match-distance must be positive")
    if args.console_interval < 0:
        parser.error("--console-interval cannot be negative")
    if args.max_frames < 0:
        parser.error("--max-frames cannot be negative")

    source = parse_source(args.source)
    cap = open_capture(source)
    detector = ObjectDetector(MODELS_DIR, confidence_threshold=args.confidence)
    tracker = CentroidVelocityTracker(
        smoothing_window=args.smoothing_window,
        max_missed_frames=args.max_missed_frames,
        max_match_distance_px=args.max_match_distance,
    )
    rate_meter = CaptureRateMeter(window_size=30)
    calibrator = ManualReferenceCalibrator()

    try:
        calibration = load_calibration(args.calibration_file)
    except (OSError, ValueError) as error:
        cap.release()
        parser.error(f"Could not load calibration: {error}")
    calibration_template = calibration

    csv_path = args.csv
    if csv_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        csv_path = LOGS_DIR / f"velocity_{timestamp}.csv"
    velocity_logger = VelocityLogger(
        csv_path,
        console_interval_s=args.console_interval,
    )

    # Optional: set resolution (not all cameras honor this)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    window = "OpenCV Object Classifier"
    if not args.no_display:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    frame_count = 0
    calibration_resolution_checked = False

    print(f"Velocity CSV: {csv_path}")
    print("Running. Press q or ESC to quit, s to save, c to calibrate.")
    if calibration is None:
        if args.reference_length is None:
            print(
                "No scale calibration: real-world velocity is disabled. "
                "Restart with --reference-length LENGTH, then press C."
            )
        else:
            print(
                f"Press C and select the {args.reference_length:g} {args.unit} "
                f"reference along its {args.reference_axis} dimension."
            )

    try:
        while True:
            # cap.read() returns (success, frame). frame is a numpy BGR array.
            ok, frame = cap.read()
            capture_timestamp_s = time.perf_counter()
            if not ok:
                print("End of stream or read failure.")
                break

            timing = rate_meter.update(capture_timestamp_s)
            if not calibration_resolution_checked:
                calibration_resolution_checked = True
                if calibration is not None and not calibration.matches_frame(frame):
                    print(
                        "Ignoring saved calibration because its frame resolution "
                        f"({calibration.frame_width}x{calibration.frame_height}) does not "
                        f"match the live feed ({frame.shape[1]}x{frame.shape[0]})."
                    )
                    calibration = None

            processing_start_s = time.perf_counter()

            detections = detector.detect(frame)
            tracks = tracker.update(
                detections,
                timestamp_s=capture_timestamp_s,
                calibration=calibration,
            )
            processing_ms = (time.perf_counter() - processing_start_s) * 1000.0

            velocity_logger.log(
                frame_index=frame_count,
                capture_timestamp_s=capture_timestamp_s,
                measured_fps=timing.measured_fps,
                tracks=tracks,
                calibration=calibration,
            )
            annotated = draw_velocity_overlay(
                frame.copy(),
                tracks,
                measured_fps=timing.measured_fps,
                processing_ms=processing_ms,
                calibration=calibration,
            )

            key = -1
            if not args.no_display:
                cv2.imshow(window, annotated)
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            if key == ord("s"):
                CAPTURES_DIR.mkdir(exist_ok=True)
                path = CAPTURES_DIR / f"frame_{frame_count:05d}.jpg"
                cv2.imwrite(str(path), annotated)
                print(f"Saved {path}")
            if key == ord("c"):
                reference_length = args.reference_length
                reference_unit = args.unit
                reference_axis = args.reference_axis
                prior_calibration = calibration or calibration_template
                if reference_length is None and prior_calibration is not None:
                    reference_length = prior_calibration.reference_length
                    reference_unit = prior_calibration.unit
                    reference_axis = prior_calibration.reference_axis

                if reference_length is None:
                    print(
                        "Calibration needs a known length. Restart with, for example: "
                        "python main.py --reference-length 1.0 --unit m"
                    )
                else:
                    new_calibration = calibrator.calibrate(
                        frame,
                        reference_length=reference_length,
                        unit=reference_unit,
                        reference_axis=reference_axis,
                    )
                    if new_calibration is None:
                        print("Calibration canceled.")
                    else:
                        calibration = new_calibration
                        calibration_template = new_calibration
                        calibration_resolution_checked = True
                        tracker.reset_motion()
                        rate_meter.reset()
                        print(
                            "Calibrated: "
                            f"{calibration.reference_pixels:.1f} pixels / "
                            f"{calibration.reference_length:g} {calibration.unit} = "
                            f"{calibration.pixels_per_unit:.2f} "
                            f"px/{calibration.unit}"
                        )
                        if args.calibration_file is not None:
                            calibration.save(args.calibration_file)
                            print(f"Saved calibration to {args.calibration_file}")

            frame_count += 1
            if args.max_frames and frame_count >= args.max_frames:
                break

    finally:
        velocity_logger.close()
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print(f"Velocity data saved to {csv_path}")


if __name__ == "__main__":
    main()
