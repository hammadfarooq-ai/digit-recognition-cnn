"""
Model loading and prediction helpers.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Tuple

import numpy as np
from tensorflow.keras.models import load_model

from . import config, db, preprocessing


def model_exists() -> bool:
    """Return True if the default CNN model file exists."""
    return os.path.exists(config.DEFAULT_CNN_MODEL_PATH)


@lru_cache(maxsize=1)
def get_default_cnn_model():
    """Load the default CNN model from disk (cached)."""
    if not model_exists():
        raise FileNotFoundError(f"Model not found at {config.DEFAULT_CNN_MODEL_PATH}. Run: python -m src.train")
    return load_model(config.DEFAULT_CNN_MODEL_PATH)


def predict_digit_from_image_array(
    img_bgr: np.ndarray,
    source: str = "unknown",
) -> Tuple[int, float, np.ndarray]:
    """
    Run preprocessing + prediction on a raw BGR image containing a single digit.

    Returns:
        predicted_digit, confidence, probabilities_vector
    """
    model = get_default_cnn_model()

    processed = preprocessing.preprocess_digit_image(img_bgr)
    x = np.expand_dims(processed, axis=0)  # (1, H, W, 1)

    probs: np.ndarray = model.predict(x, verbose=0)[0]
    predicted_digit = int(np.argmax(probs))
    confidence = float(np.max(probs))

    db.log_prediction(
        source=source,
        predicted_digit=predicted_digit,
        confidence=confidence,
        probabilities=probs.tolist(),
    )

    return predicted_digit, confidence, probs

