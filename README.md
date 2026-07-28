# opencv-video-classifier

Live object detection from a webcam, plus real-world velocity. Point it at a scene, calibrate against something of known length (a meter stick, a doorway), and it tracks objects and reports how fast they're moving in m/s or ft/s - overlaid on the video and logged to CSV.

Under the hood it's OpenCV DNN running MobileNet-SSD (the 20 Pascal VOC classes), with a small centroid tracker I wrote on top for stable IDs. No heavyweight tracking framework - just OpenCV and numpy.

## Setup

```bash
python -m pip install -r requirements.txt
python download_models.py   # one-time: fetches the MobileNet-SSD weights
```

On macOS, give Terminal (or your IDE) camera access under System Settings -> Privacy & Security -> Camera.

## Quick start

Put a reference of known length in the plane where things will move, then:

```bash
python main.py --source 0 --reference-length 1.0 --unit m --csv logs/walk_test.csv
```

When the window opens, press `c`, drag a rectangle so its width spans your 1-meter reference, and hit Enter. Then remove the reference and walk through the frame - you'll see velocity labels and motion arrows on each tracked object.

For a vertical reference (say a 6-foot doorway), add `--reference-axis vertical` and the rectangle's height is what counts.

Controls:

| Key | Action |
|---|---|
| `c` | calibrate / recalibrate |
| `s` | save the annotated frame to `captures/` |
| `q` / Esc | quit |

Running without calibration still works - you get tracking IDs and pixels/sec, the real-world fields just stay blank.

## How velocity is measured

Each frame, the tracker takes the detection box centroid, diffs it against the previous position, and divides by the actual elapsed time (measured with `time.perf_counter()` after each frame read - not an assumed 30 FPS, since webcams rarely deliver what they claim). Pixel velocity divided by the calibrated pixels-per-unit gives real velocity. Samples are vector-averaged over the last 5 observations to smooth out bounding-box jitter (`--smoothing-window` to tune).

The scale is specific to your camera position, angle, resolution, and distance to the motion plane - press `c` again anytime something moves. You can persist a calibration with `--calibration-file desk.json`; it reloads on later runs and gets rejected if the resolution changed.

## How accurate is it?

Honestly - it depends, and the biggest problem is depth. Image scale is inversely proportional to distance from the camera, so if you calibrate at 2 meters and the person walks at 3 meters, readings come in about 33% low. What you're really getting is image-plane velocity at the calibrated depth, not true 3D velocity - one webcam can't recover toward-camera motion.

Other noise sources: SSD boxes wobbling around the object, IDs swapping when same-class objects cross, lens distortion near the edges, rolling shutter on fast motion.

There's a sanity-check procedure I use: mark a measured path parallel to the camera, time someone walking it at a steady pace, then compare the median CSV speed for their track ID against distance/time (trimming the acceleration at both ends).

## CSV output

Every tracked object gets a row per frame: timestamps, frame index, measured FPS, track ID, label, confidence, centroid, and velocity in both pixels/sec and real units. If `--csv` is omitted a timestamped file lands in `logs/`. Console output is throttled to one line per object every half second (`--console-interval`).

## Tracker tuning

The tracker matches detections by class, centroid distance, and box overlap - greedy nearest match. Useful knobs:

- `--max-match-distance` - lower it if IDs jump between nearby objects, raise it if fast objects keep getting new IDs
- `--max-missed-frames` - lower it if stale IDs get reused wrongly, raise it if brief dropouts spawn too many new tracks

It's intentionally simple (no appearance/ReID features), so crowded scenes and occlusions will confuse it. The interface is small enough that a better tracker could slot in behind `TrackedDetection` without touching calibration or logging.

## Code map

```text
detector.py      MobileNet-SSD detection
calibration.py   pixel-to-real-world scale (manual ROI selection)
timing.py        measured frame intervals / effective FPS
tracking.py      track IDs, centroid association, smoothed velocity
velocity_log.py  CSV + throttled console output
visualization.py velocity labels, arrows, status overlay
main.py          camera loop wiring it all together
```

## Tests

No camera needed - covers the calibration math, timing, tracking, velocity conversion, and CSV output:

```bash
python -m unittest discover -s tests -v
```
