"""
Model architectures for handwritten digit recognition.

Includes:
- A simple CNN for MNIST-scale digits
- Optional transfer-learning models using VGG16 / ResNet50 backbones
"""

from __future__ import annotations

from typing import Tuple

from tensorflow.keras import Input, Model
from tensorflow.keras.applications import ResNet50, VGG16
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    MaxPooling2D,
)
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.metrics import Accuracy
from tensorflow.keras.optimizers import Adam

from . import config


def build_cnn(input_shape: Tuple[int, int, int] | None = None, num_classes: int | None = None) -> Model:
    """Build a small CNN suitable for MNIST."""
    if input_shape is None:
        input_shape = (config.IMAGE_HEIGHT, config.IMAGE_WIDTH, config.IMAGE_CHANNELS)
    if num_classes is None:
        num_classes = config.NUM_CLASSES

    inputs = Input(shape=input_shape)

    x = Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)

    x = Flatten()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs, name="cnn_mnist")
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss=SparseCategoricalCrossentropy(),
        metrics=[Accuracy(name="accuracy")],
    )
    return model


def build_resnet_transfer(input_shape=(224, 224, 3), num_classes: int | None = None) -> Model:
    """
    Build a ResNet50-based classifier for digits, using transfer learning.

    Note: you will need to upsample 28x28 grayscale images to 224x224x3.
    """
    if num_classes is None:
        num_classes = config.NUM_CLASSES

    base_model = ResNet50(weights="imagenet", include_top=False, input_shape=input_shape)
    base_model.trainable = False  # freeze base by default

    x = base_model.output
    x = Flatten()(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=outputs, name="resnet_transfer")
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss=SparseCategoricalCrossentropy(),
        metrics=[Accuracy(name="accuracy")],
    )
    return model


def build_vgg16_transfer(input_shape=(224, 224, 3), num_classes: int | None = None) -> Model:
    """
    Build a VGG16-based classifier for digits, using transfer learning.

    Note: you will need to upsample 28x28 grayscale images to 224x224x3.
    """
    if num_classes is None:
        num_classes = config.NUM_CLASSES

    base_model = VGG16(weights="imagenet", include_top=False, input_shape=input_shape)
    base_model.trainable = False

    x = base_model.output
    x = Flatten()(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=outputs, name="vgg16_transfer")
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss=SparseCategoricalCrossentropy(),
        metrics=[Accuracy(name="accuracy")],
    )
    return model

