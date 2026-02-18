"""
Evaluation utilities for trained models.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from tensorflow.keras.models import load_model

from . import config, data_loader


def evaluate_cnn_on_mnist(model_path: str | None = None) -> None:
    """Load a trained CNN and evaluate it on the MNIST test set."""
    if model_path is None:
        model_path = config.DEFAULT_CNN_MODEL_PATH

    print(f"Loading model from {model_path}...")
    model = load_model(model_path)

    print("Loading MNIST dataset...")
    _, _, x_test, y_test = data_loader.load_mnist()

    print("Evaluating model...")
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {loss:.4f}, Test accuracy: {acc:.4f}")

    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    precision = precision_score(y_test, y_pred, average="macro")
    recall = recall_score(y_test, y_pred, average="macro")
    f1 = f1_score(y_test, y_pred, average="macro")

    print(f"Precision (macro): {precision:.4f}")
    print(f"Recall (macro): {recall:.4f}")
    print(f"F1-score (macro): {f1:.4f}")

    print("Classification report:")
    print(classification_report(y_test, y_pred, digits=4))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    evaluate_cnn_on_mnist()

