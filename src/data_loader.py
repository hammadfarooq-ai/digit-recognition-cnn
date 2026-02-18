"""
Dataset loading utilities for handwritten digit recognition.

Supports:
- MNIST via keras.datasets
- Hooks for external Kaggle datasets (USPS, Kanji) if downloaded locally
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from tensorflow.keras.datasets import mnist

from . import config


def load_mnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the MNIST dataset and reshape to (N, H, W, C) with normalization."""
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Reshape to (N, H, W, 1) and normalize to [0, 1]
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    return x_train, y_train, x_test, y_test


def load_usps_csv(path: str | Path, limit: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load the USPS Kaggle dataset (if downloaded) from a CSV file.

    Expected format:
    - First column: label (0-9)
    - Remaining columns: flattened pixel values
    """
    import pandas as pd

    path = Path(path)
    df = pd.read_csv(path)
    if limit is not None:
        df = df.iloc[:limit]

    y = df.iloc[:, 0].to_numpy(dtype="int64")
    x = df.iloc[:, 1:].to_numpy(dtype="float32") / 255.0
    x = x.reshape((-1, config.IMAGE_HEIGHT, config.IMAGE_WIDTH, 1))
    return x, y


def load_kanji_folder(root: str | Path, limit: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a subset of the Kanji dataset from a folder of images.

    Assumes directory structure:
        root/
            <label0>/*.png
            <label1>/*.png
            ...

    Labels are taken from folder names. This is a generic utility; you may need
    to adapt to the exact Kaggle dataset structure you download.
    """
    import cv2

    root = Path(root)
    images: list[np.ndarray] = []
    labels: list[int] = []

    for label_dir in sorted(root.iterdir()):
        if not label_dir.is_dir():
            continue
        try:
            label_int = int(label_dir.name)
        except ValueError:
            # Skip folders that are not digit labels
            continue
        for img_path in label_dir.glob("*.png"):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (config.IMAGE_WIDTH, config.IMAGE_HEIGHT))
            img = img.astype("float32") / 255.0
            images.append(img[..., None])
            labels.append(label_int)
            if limit is not None and len(images) >= limit:
                break
        if limit is not None and len(images) >= limit:
            break

    x = np.stack(images, axis=0) if images else np.empty((0, config.IMAGE_HEIGHT, config.IMAGE_WIDTH, 1))
    y = np.array(labels, dtype="int64") if labels else np.empty((0,), dtype="int64")
    return x, y

