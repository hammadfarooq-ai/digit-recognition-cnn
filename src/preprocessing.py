"""
Image preprocessing utilities for handwritten digit recognition.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from . import config


def preprocess_digit_image(
    img_bgr: np.ndarray,
    invert: bool = True,
    threshold: bool = True,
) -> np.ndarray:
    """
    Preprocess an arbitrary BGR image containing a single digit into a
    normalized tensor of shape (H, W, 1) suitable for the CNN.
    """
    # Convert to grayscale
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Resize with padding to keep aspect ratio
    resized = _resize_with_padding(gray, (config.IMAGE_WIDTH, config.IMAGE_HEIGHT))

    if threshold:
        _, resized = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if invert:
        # MNIST is white digit on black background; adapt if needed
        resized = 255 - resized

    # Normalize to [0, 1] and add channel dimension
    tensor = resized.astype("float32") / 255.0
    tensor = np.expand_dims(tensor, axis=-1)
    return tensor


def _resize_with_padding(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Resize an image while preserving aspect ratio and padding with black."""
    target_w, target_h = target_size
    h, w = image.shape[:2]

    # Compute scaling factor
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Create padded canvas
    padded = np.zeros((target_h, target_w), dtype=image.dtype)
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    padded[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
    return padded

