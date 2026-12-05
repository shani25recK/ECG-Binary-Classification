"""
Simplified CNN for binary ECG image classification.
No BatchNormalization layers.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tensorflow import keras
from tensorflow.keras import layers

import config


def build_augmentation():
    return keras.Sequential(
        [
            layers.RandomTranslation(
                0.02, 0.02,
                fill_mode="constant",
                fill_value=1.0
            ),
            layers.RandomZoom(
                0.05,
                fill_mode="constant",
                fill_value=1.0
            ),
        ],
        name="augmentation"
    )


def conv_block(x, filters, index):
    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name=f"conv{index}_1"
    )(x)

    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name=f"conv{index}_2"
    )(x)

    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D(2)(x)

    x = layers.Dropout(0.20)(x)

    return x


def build_cnn(input_shape=None, augment=True):

    input_shape = input_shape or config.INPUT_SHAPE

    inputs = keras.Input(
        shape=input_shape,
        name="ecg_image"
    )

    x = inputs

    if augment and config.AUGMENTATION_ENABLED:
        x = build_augmentation()(x)

    x = conv_block(x, 16, 1)
    x = conv_block(x, 32, 2)
    x = conv_block(x, 64, 3)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        64,
        activation="relu",
        kernel_regularizer=keras.regularizers.l2(0.0001)
    )(x)

    x = layers.Dropout(0.40)(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="output"
    )(x)

    return keras.Model(
        inputs,
        outputs,
        name="ecg_binary_cnn"
    )


def compile_model(model, learning_rate=None):

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate or config.LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ]
    )

    return model


if __name__ == "__main__":
    build_cnn().summary()