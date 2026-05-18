"""
Train a Keras classifier on assets/trash/<class>/* images.
Writes models/trash_cnn.keras and models/trash_label_map.json.

  pip install -r requirements-ml.txt
  python scripts/train_trash_cnn.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import ASSETS_DIR, MODELS_DIR, TRASH_CNN_INPUT_SIZE
from src.models import ALL_TRASH_TYPES

# PARAMS
SEED = 42
EPOCHS = 40
BATCH_SIZE = 16
VAL_FRACTION = 0.2
OUT_MODEL = MODELS_DIR / "trash_cnn.keras"
OUT_LABEL_MAP = MODELS_DIR / "trash_label_map.json"

_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def _collect_paths_labels() -> tuple[list[str], list[int]]:
    paths: list[str] = []
    labels: list[int] = []
    for idx, cls in enumerate(ALL_TRASH_TYPES):
        folder = ASSETS_DIR / "trash" / cls
        if not folder.is_dir():
            continue
        for f in folder.iterdir():
            if f.suffix.lower() not in _IMAGE_EXT:
                continue
            paths.append(str(f.resolve()))
            labels.append(idx)
    return paths, labels


def _decode_resize(path: tf.Tensor, label: tf.Tensor, size: int) -> tuple[tf.Tensor, tf.Tensor]:
    data = tf.io.read_file(path)
    image = tf.io.decode_image(data, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [size, size], method="bilinear")
    return tf.cast(image, tf.uint8), label


def _make_dataset(
    paths: list[str],
    labels: list[int],
    size: int,
    *,
    shuffle: bool,
    augment: bool,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda p, y: _decode_resize(p, y, size), num_parallel_calls=tf.data.AUTOTUNE)

    if augment:
        aug = keras.Sequential(
            [
                layers.RandomFlip("horizontal"),
                layers.RandomRotation(0.12),
                layers.RandomZoom(0.12),
                layers.RandomContrast(0.12),
            ]
        )

        def _aug(img: tf.Tensor, y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            return aug(img, training=True), y

        ds = ds.map(_aug, num_parallel_calls=tf.data.AUTOTUNE)

    def _preprocess(img: tf.Tensor, y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        x = keras.applications.mobilenet_v2.preprocess_input(tf.cast(img, tf.float32))
        return x, tf.cast(y, tf.int32)

    ds = ds.map(_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(min(1024, max(32, len(paths))), reshuffle_each_iteration=True)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def _build_model(num_classes: int, size: int) -> keras.Model:
    base = keras.applications.MobileNetV2(
        input_shape=(size, size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False
    inp = keras.Input(shape=(size, size, 3))
    x = base(inp, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inp, out, name="trash_mobilenet_v2")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    np.random.seed(SEED)

    paths, labels = _collect_paths_labels()
    n_classes = len(ALL_TRASH_TYPES)
    counts = np.bincount(labels, minlength=n_classes)
    missing = [ALL_TRASH_TYPES[i] for i in range(n_classes) if counts[i] == 0]
    if missing:
        print(f"ERROR: No images for classes: {missing}", file=sys.stderr)
        print(f"Add files under {ASSETS_DIR / 'trash'}/<class>/", file=sys.stderr)
        sys.exit(1)
    if len(paths) < 2:
        print("ERROR: Need at least two images for train/val split.", file=sys.stderr)
        sys.exit(1)

    stratify = labels if len(set(labels)) > 1 else None
    try:
        train_p, val_p, train_y, val_y = train_test_split(
            paths, labels, test_size=VAL_FRACTION, random_state=SEED, stratify=stratify
        )
    except ValueError:
        train_p, val_p, train_y, val_y = train_test_split(
            paths, labels, test_size=VAL_FRACTION, random_state=SEED
        )

    if not val_p:
        train_p, val_p = paths[:-1], paths[-1:]
        train_y, val_y = labels[:-1], labels[-1:]

    size = TRASH_CNN_INPUT_SIZE
    train_ds = _make_dataset(train_p, train_y, size, shuffle=True, augment=True)
    val_ds = _make_dataset(val_p, val_y, size, shuffle=False, augment=False)

    model = _build_model(n_classes, size)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=5, restore_best_weights=True
            )
        ],
    )
    print(f"val_accuracy: {float(history.history['val_accuracy'][-1]):.4f}")

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    model.save(OUT_MODEL)
    OUT_LABEL_MAP.write_text(
        json.dumps({"class_names": list(ALL_TRASH_TYPES), "input_size": size}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {OUT_MODEL}")
    print(f"Saved {OUT_LABEL_MAP}")


if __name__ == "__main__":
    main()
