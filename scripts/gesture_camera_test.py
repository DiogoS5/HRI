"""
Live hand gesture debug view: webcam, palm-center crosshair, and grab vs open.

Uses the same closed-hand logic as the game (pinch, fist, clenched shapes).

Run from project root:
  python scripts/gesture_camera_test.py

Quit with Q or Escape.
"""

from __future__ import annotations

from pathlib import Path
import sys
import urllib.request

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2
import mediapipe as mp_pkg
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from src.hand_closure import is_hand_closed, palm_center_norm

_HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _ensure_hand_landmarker_model() -> Path | None:
    root = _project_root()
    models_dir = root / "models"
    path = models_dir / "hand_landmarker.task"
    if path.is_file() and path.stat().st_size > 0:
        return path
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".task.download")
        urllib.request.urlretrieve(_HAND_LANDMARKER_MODEL_URL, tmp)
        tmp.replace(path)
        return path
    except OSError:
        return None


def main() -> int:
    model_path = _ensure_hand_landmarker_model()
    if model_path is None:
        print("Could not download or find hand_landmarker.task in models/", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam 0 not available.", file=sys.stderr)
        return 1

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    Image = mp_pkg.Image
    ImageFormat = mp_pkg.ImageFormat
    video_timestamp_ms = 0
    window = "Gesture test (q=quit)"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_timestamp_ms += 33
            mp_image = Image(image_format=ImageFormat.SRGB, data=frame_rgb)
            result = detector.detect_for_video(mp_image, video_timestamp_ms)

            status = "NO HAND"
            color = (180, 180, 180)

            if result.hand_landmarks:
                lm = result.hand_landmarks[0]
                cx, cy = palm_center_norm(lm)
                px, py = int(cx * w), int(cy * h)
                closed = is_hand_closed(lm)

                if closed:
                    status = "GRAB"
                    color = (0, 200, 100)
                else:
                    status = "OPEN"
                    color = (60, 120, 255)

                cv2.circle(frame, (px, py), 12, color, 2)
                cv2.circle(frame, (px, py), 3, color, -1)

            cv2.rectangle(frame, (0, 0), (w, 56), (0, 0, 0), -1)
            cv2.putText(
                frame,
                status,
                (16, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                color,
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
