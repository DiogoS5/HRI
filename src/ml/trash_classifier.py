from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Optional

import numpy as np
import pygame

from ..config import TRASH_CNN_INPUT_SIZE, TRASH_CNN_LABEL_MAP_PATH, TRASH_CNN_MODEL_PATH


def surface_to_rgb_hwc(surface: pygame.Surface) -> np.ndarray:
    """RGB uint8 array shape (H, W, 3)."""
    if surface.get_flags() & pygame.SRCALPHA:
        rgb = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        rgb.fill((255, 255, 255))
        rgb.blit(surface, (0, 0))
        arr = pygame.surfarray.array3d(rgb)
    else:
        arr = pygame.surfarray.array3d(surface)
    return np.transpose(arr, (1, 0, 2)).astype(np.uint8, copy=False)


class TrashClassifier:
    """Synchronous load + fast numpy/cv2 preprocess + compiled inference."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        label_map_path: Path | str | None = None,
        input_size: int | None = None,
    ) -> None:
        self._model_path = Path(model_path or TRASH_CNN_MODEL_PATH)
        self._label_map_path = Path(label_map_path or TRASH_CNN_LABEL_MAP_PATH)
        self._input_size = int(input_size or TRASH_CNN_INPUT_SIZE)
        self._model = None
        self._class_names: list[str] = []
        self._load_error: Optional[str] = None
        self._infer_fn = None

    @property
    def available(self) -> bool:
        return self._load_error is None and self._model is not None and bool(self._class_names)

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def load(self, on_status: Callable[[str], None] | None = None) -> None:
        def status(msg: str) -> None:
            if on_status is not None:
                on_status(msg)

        self._load_error = None
        try:
            status("Importing TensorFlow...")
            import tensorflow as tf  # noqa: PLC0415
            from tensorflow import keras  # noqa: PLC0415

            if not self._model_path.is_file():
                raise FileNotFoundError(f"Model file not found: {self._model_path}")
            if not self._label_map_path.is_file():
                raise FileNotFoundError(f"Label map not found: {self._label_map_path}")

            status("Loading model...")
            data = json.loads(self._label_map_path.read_text(encoding="utf-8"))
            names = data.get("class_names")
            if not isinstance(names, list) or not all(isinstance(x, str) for x in names):
                raise ValueError("Invalid label map: missing class_names list")
            size = data.get("input_size")
            input_size = int(size) if isinstance(size, int) and size > 0 else self._input_size

            model = keras.models.load_model(self._model_path)

            status("Warming up...")
            dummy = keras.applications.mobilenet_v2.preprocess_input(
                np.zeros((input_size, input_size, 3), dtype=np.float32)
            )
            dummy = np.expand_dims(dummy, axis=0)
            _ = model(dummy, training=False)

            @tf.function(reduce_retracing=True)
            def infer_fn(x: tf.Tensor) -> tf.Tensor:
                return model(x, training=False)

            infer_fn(tf.constant(dummy, dtype=tf.float32))

            self._class_names = names
            self._input_size = input_size
            self._model = model
            self._infer_fn = infer_fn
            status("Ready")
        except Exception as e:  # noqa: BLE001
            self._load_error = str(e)
            self._model = None
            self._infer_fn = None
            raise

    def _preprocess_batch(self, surface: pygame.Surface) -> np.ndarray:
        import cv2  # noqa: PLC0415
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input  # noqa: PLC0415

        rgb = surface_to_rgb_hwc(surface)
        resized = cv2.resize(
            rgb,
            (self._input_size, self._input_size),
            interpolation=cv2.INTER_LINEAR,
        )
        x = preprocess_input(resized.astype(np.float32))
        return np.expand_dims(x, axis=0)

    def predict(self, surface: pygame.Surface) -> tuple[str, float]:
        if not self.available or self._infer_fn is None:
            raise RuntimeError(self._load_error or "Model not loaded")

        batch = self._preprocess_batch(surface)
        probs = self._infer_fn(batch).numpy()
        idx = int(np.argmax(probs[0]))
        conf = float(probs[0][idx])
        if idx < 0 or idx >= len(self._class_names):
            raise RuntimeError(f"Invalid prediction index: {idx}")
        return self._class_names[idx], conf
