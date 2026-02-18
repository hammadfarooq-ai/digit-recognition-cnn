"""
Training script for the CNN on MNIST.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

from . import config, data_loader, models


def train_cnn_mnist(
    epochs: int = 12,
    batch_size: int = 128,
    validation_split: float = 0.1,
) -> None:
    """Train a CNN on MNIST and save the best model."""
    print("Loading MNIST dataset...")
    x_train, y_train, x_test, y_test = data_loader.load_mnist()

    print("Building CNN model...")
    model = models.build_cnn()
    model.summary()

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.LOGS_DIR, exist_ok=True)

    checkpoint_path = config.DEFAULT_CNN_MODEL_PATH

    callbacks = [
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    print("Starting training...")
    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=2,
    )

    print(f"Training finished. Best model saved to {checkpoint_path}")

    print("Evaluating on test set...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

    # Detailed metrics
    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("Classification report:")
    print(classification_report(y_test, y_pred, digits=4))

    cm = confusion_matrix(y_test, y_pred)
    _plot_confusion_matrix(cm, title="MNIST Confusion Matrix")


def _plot_confusion_matrix(cm: np.ndarray, title: str) -> None:
    """Plot and save a confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    out_path = os.path.join(config.LOGS_DIR, "confusion_matrix_mnist.png")
    plt.savefig(out_path)
    print(f"Confusion matrix saved to {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    train_cnn_mnist()

