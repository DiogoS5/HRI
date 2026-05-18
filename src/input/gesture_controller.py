from __future__ import annotations

import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame

from ..config import WINDOW_HEIGHT, WINDOW_WIDTH
from ..hand_closure import is_hand_closed, palm_center_norm
from ..models import HandState

_HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _ensure_hand_landmarker_model() -> Path | None:
    root = _project_root()
    path = root / "models" / "hand_landmarker.task"
    if path.is_file() and path.stat().st_size > 0:
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".task.download")
        urllib.request.urlretrieve(_HAND_LANDMARKER_MODEL_URL, tmp)
        tmp.replace(path)
        return path
    except OSError:
        return None


def _open_webcam():
    import cv2  # noqa: PLC0415

    backends: list[int | None] = []
    if sys.platform == "win32":
        backends.append(cv2.CAP_DSHOW)
    backends.append(None)

    for index in (0, 1, 2):
        for backend in backends:
            cap = (
                cv2.VideoCapture(index, backend)
                if backend is not None
                else cv2.VideoCapture(index)
            )
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            for _ in range(8):
                ok, _ = cap.read()
                if ok:
                    return cap, index
                time.sleep(0.05)
            cap.release()
    return None, None


@dataclass
class _GestureRuntime:
    x: float
    y: float
    hand_closed: bool
    available: bool
    error_message: str
    hand_seen: bool


class GestureHandController:
    """Webcam + MediaPipe on the main thread (reliable on Windows with pygame)."""

    def __init__(self, start_x: float, start_y: float) -> None:
        self._state = _GestureRuntime(
            x=start_x,
            y=start_y,
            hand_closed=False,
            available=False,
            error_message="Starting camera...",
            hand_seen=False,
        )
        self._prev_closed = False
        self._smooth_x = start_x
        self._smooth_y = start_y
        self._alpha = 0.35
        self._video_start_ms = 0
        self._cap = None
        self._detector = None
        self._mp_image_cls = None
        self._mp_image_format = None
        self._init_capture()

    def _init_capture(self) -> None:
        try:
            import mediapipe as mp_pkg  # noqa: PLC0415
            from mediapipe.tasks.python import vision  # noqa: PLC0415
            from mediapipe.tasks.python.core.base_options import BaseOptions  # noqa: PLC0415
        except Exception as e:  # noqa: BLE001
            self._set_error(f"MediaPipe/OpenCV missing: {e}")
            return

        model_path = _ensure_hand_landmarker_model()
        if model_path is None:
            self._set_error("Hand model missing (models/hand_landmarker.task)")
            return

        cap, index = _open_webcam()
        if cap is None:
            self._set_error("Webcam not available (close other apps using the camera)")
            return

        try:
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            detector = vision.HandLandmarker.create_from_options(options)
        except Exception as e:  # noqa: BLE001
            cap.release()
            self._set_error(f"Hand tracker failed: {e}")
            return

        self._cap = cap
        self._detector = detector
        self._mp_image_cls = mp_pkg.Image
        self._mp_image_format = mp_pkg.ImageFormat
        self._video_start_ms = int(time.monotonic() * 1000)
        self._state.available = True
        self._state.error_message = f"Camera ready (index {index}). Show your hand."

    def _set_error(self, message: str) -> None:
        self._state.available = False
        self._state.error_message = message

    def handle_event(self, event: pygame.event.Event) -> None:
        _ = event

    def update(self, dt_s: float) -> None:
        _ = dt_s
        if self._cap is None or self._detector is None or not self._cap.isOpened():
            return

        ok, frame = self._cap.read()
        if not ok:
            return

        import cv2  # noqa: PLC0415

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb = np.ascontiguousarray(frame_rgb)

        timestamp_ms = int(time.monotonic() * 1000) - self._video_start_ms
        mp_image = self._mp_image_cls(
            image_format=self._mp_image_format.SRGB,
            data=frame_rgb,
        )
        result = self._detector.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            px, py = palm_center_norm(lm)
            target_x = px * WINDOW_WIDTH
            target_y = py * WINDOW_HEIGHT
            self._smooth_x = (1 - self._alpha) * self._smooth_x + self._alpha * target_x
            self._smooth_y = (1 - self._alpha) * self._smooth_y + self._alpha * target_y
            closed = is_hand_closed(lm)
            self._state.x = max(0.0, min(float(WINDOW_WIDTH), self._smooth_x))
            self._state.y = max(0.0, min(float(WINDOW_HEIGHT), self._smooth_y))
            self._state.hand_closed = closed
            self._state.hand_seen = True
            self._state.error_message = ""
        else:
            self._state.hand_closed = False

    def get_state(self) -> HandState:
        closed = self._state.hand_closed
        grab_edge = closed and not self._prev_closed
        release_edge = (not closed) and self._prev_closed
        self._prev_closed = closed
        return HandState(
            x=self._state.x,
            y=self._state.y,
            grab_pressed=grab_edge,
            release_pressed=release_edge,
            raw_grab_closed=closed,
        )

    def is_available(self) -> bool:
        return self._state.available

    def error_message(self) -> str:
        return self._state.error_message

    def hand_seen(self) -> bool:
        return self._state.hand_seen

    def stop(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._state.available = False
