# -*- coding: utf-8 -*-
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, Model


def conv_block(x, filters: int, dropout: float = 0.0, name: str = "conv"):
    x = layers.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal", name=f"{name}_conv1")(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("relu", name=f"{name}_relu1")(x)

    x = layers.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal", name=f"{name}_conv2")(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    x = layers.Activation("relu", name=f"{name}_relu2")(x)

    if dropout and dropout > 0:
        x = layers.Dropout(dropout, name=f"{name}_drop")(x)

    return x


def upsample_to(x, filters: int, name: str):
    x = layers.UpSampling2D(size=(2, 2), interpolation="bilinear", name=f"{name}_up")(x)
    x = layers.Conv2D(filters, 2, padding="same", kernel_initializer="he_normal", name=f"{name}_upconv")(x)
    x = layers.BatchNormalization(name=f"{name}_upbn")(x)
    x = layers.Activation("relu", name=f"{name}_uprelu")(x)
    return x


def build_unetpp(input_shape=(256, 256, 3), model_cfg=None):
    """
    UNet++ / Nested U-Net baseline.

    This implementation follows the standard nested dense skip design:
    X^{i,j} receives encoder/decoder features from the same resolution and
    the upsampled feature from the deeper level.
    """
    if model_cfg is None:
        model_cfg = {}

    base_filters = int(model_cfg.get("base_filters", 32))
    dropout = float(model_cfg.get("dropout", 0.1))
    deep_supervision = bool(model_cfg.get("deep_supervision", False))

    f1 = base_filters
    f2 = base_filters * 2
    f3 = base_filters * 4
    f4 = base_filters * 8
    f5 = base_filters * 16

    inputs = layers.Input(shape=input_shape)

    # Encoder column j=0
    x00 = conv_block(inputs, f1, dropout, name="x00")
    p0 = layers.MaxPooling2D((2, 2), name="pool0")(x00)

    x10 = conv_block(p0, f2, dropout, name="x10")
    p1 = layers.MaxPooling2D((2, 2), name="pool1")(x10)

    x20 = conv_block(p1, f3, dropout, name="x20")
    p2 = layers.MaxPooling2D((2, 2), name="pool2")(x20)

    x30 = conv_block(p2, f4, dropout, name="x30")
    p3 = layers.MaxPooling2D((2, 2), name="pool3")(x30)

    x40 = conv_block(p3, f5, dropout, name="x40")

    # Nested decoder
    x01_in = layers.Concatenate(name="x01_concat")([
        x00,
        upsample_to(x10, f1, name="x01_from_x10"),
    ])
    x01 = conv_block(x01_in, f1, dropout, name="x01")

    x11_in = layers.Concatenate(name="x11_concat")([
        x10,
        upsample_to(x20, f2, name="x11_from_x20"),
    ])
    x11 = conv_block(x11_in, f2, dropout, name="x11")

    x21_in = layers.Concatenate(name="x21_concat")([
        x20,
        upsample_to(x30, f3, name="x21_from_x30"),
    ])
    x21 = conv_block(x21_in, f3, dropout, name="x21")

    x31_in = layers.Concatenate(name="x31_concat")([
        x30,
        upsample_to(x40, f4, name="x31_from_x40"),
    ])
    x31 = conv_block(x31_in, f4, dropout, name="x31")

    x02_in = layers.Concatenate(name="x02_concat")([
        x00,
        x01,
        upsample_to(x11, f1, name="x02_from_x11"),
    ])
    x02 = conv_block(x02_in, f1, dropout, name="x02")

    x12_in = layers.Concatenate(name="x12_concat")([
        x10,
        x11,
        upsample_to(x21, f2, name="x12_from_x21"),
    ])
    x12 = conv_block(x12_in, f2, dropout, name="x12")

    x22_in = layers.Concatenate(name="x22_concat")([
        x20,
        x21,
        upsample_to(x31, f3, name="x22_from_x31"),
    ])
    x22 = conv_block(x22_in, f3, dropout, name="x22")

    x03_in = layers.Concatenate(name="x03_concat")([
        x00,
        x01,
        x02,
        upsample_to(x12, f1, name="x03_from_x12"),
    ])
    x03 = conv_block(x03_in, f1, dropout, name="x03")

    x13_in = layers.Concatenate(name="x13_concat")([
        x10,
        x11,
        x12,
        upsample_to(x22, f2, name="x13_from_x22"),
    ])
    x13 = conv_block(x13_in, f2, dropout, name="x13")

    x04_in = layers.Concatenate(name="x04_concat")([
        x00,
        x01,
        x02,
        x03,
        upsample_to(x13, f1, name="x04_from_x13"),
    ])
    x04 = conv_block(x04_in, f1, dropout, name="x04")

    if deep_supervision:
        out1 = layers.Conv2D(1, 1, activation="sigmoid", name="mask_ds1")(x01)
        out2 = layers.Conv2D(1, 1, activation="sigmoid", name="mask_ds2")(x02)
        out3 = layers.Conv2D(1, 1, activation="sigmoid", name="mask_ds3")(x03)
        out4 = layers.Conv2D(1, 1, activation="sigmoid", name="mask")(x04)
        model = Model(inputs, [out1, out2, out3, out4], name="unetpp")
    else:
        outputs = layers.Conv2D(1, 1, activation="sigmoid", name="mask")(x04)
        model = Model(inputs, outputs, name="unetpp")

    return model
