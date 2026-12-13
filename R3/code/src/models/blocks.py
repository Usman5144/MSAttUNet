from __future__ import annotations
import tensorflow as tf
from tensorflow.keras import layers


def conv_block(x, filters: int, dropout: float = 0.0, name: str | None = None):
    x = layers.Conv2D(filters, 3, padding='same', activation='relu', name=None if name is None else f'{name}_conv1')(x)
    x = layers.BatchNormalization(name=None if name is None else f'{name}_bn1')(x)
    x = layers.Conv2D(filters, 3, padding='same', activation='relu', name=None if name is None else f'{name}_conv2')(x)
    x = layers.BatchNormalization(name=None if name is None else f'{name}_bn2')(x)
    if dropout > 0:
        x = layers.Dropout(dropout, name=None if name is None else f'{name}_drop')(x)
    return x


def residual_block(x, filters: int, dropout: float = 0.0, name: str | None = None):
    shortcut = layers.Conv2D(filters, 1, padding='same', name=None if name is None else f'{name}_shortcut')(x)
    shortcut = layers.BatchNormalization(name=None if name is None else f'{name}_shortcut_bn')(shortcut)

    out = layers.Conv2D(filters, 3, padding='same', activation='relu', name=None if name is None else f'{name}_conv1')(x)
    out = layers.BatchNormalization(name=None if name is None else f'{name}_bn1')(out)
    out = layers.Conv2D(filters, 3, padding='same', activation=None, name=None if name is None else f'{name}_conv2')(out)
    out = layers.BatchNormalization(name=None if name is None else f'{name}_bn2')(out)
    out = layers.Add(name=None if name is None else f'{name}_add')([shortcut, out])
    out = layers.Activation('relu', name=None if name is None else f'{name}_relu')(out)
    if dropout > 0:
        out = layers.Dropout(dropout, name=None if name is None else f'{name}_drop')(out)
    return out


def attention_gate(skip, gating, inter_channels: int, name: str | None = None):
    theta_x = layers.Conv2D(inter_channels, 1, padding='same', name=None if name is None else f'{name}_theta')(skip)
    phi_g = layers.Conv2D(inter_channels, 1, padding='same', name=None if name is None else f'{name}_phi')(gating)
    add = layers.Add(name=None if name is None else f'{name}_add')([theta_x, phi_g])
    act = layers.Activation('relu', name=None if name is None else f'{name}_relu')(add)
    psi = layers.Conv2D(1, 1, padding='same', activation='sigmoid', name=None if name is None else f'{name}_psi')(act)
    return layers.Multiply(name=None if name is None else f'{name}_mul')([skip, psi])


def upsample_concat(x, skip, filters: int, attention: bool = False, name: str | None = None):
    x = layers.UpSampling2D((2, 2), interpolation='bilinear', name=None if name is None else f'{name}_up')(x)
    x = layers.Conv2D(filters, 2, padding='same', activation='relu', name=None if name is None else f'{name}_upconv')(x)
    if attention:
        skip = attention_gate(skip, x, max(filters // 2, 8), name=None if name is None else f'{name}_att')
    return layers.Concatenate(name=None if name is None else f'{name}_concat')([x, skip])


def multiscale_fusion(x, filters: int, dilations: list[int], use_global_pool: bool = True, name: str | None = None):
    branches = []
    branches.append(layers.Conv2D(filters, 1, padding='same', activation='relu', name=None if name is None else f'{name}_b1x1')(x))
    for d in dilations:
        branches.append(
            layers.Conv2D(filters, 3, padding='same', dilation_rate=d, activation='relu', name=None if name is None else f'{name}_d{d}')(x)
        )
    if use_global_pool:
        gp = layers.GlobalAveragePooling2D(name=None if name is None else f'{name}_gap')(x)
        gp = layers.Reshape((1, 1, x.shape[-1]), name=None if name is None else f'{name}_reshape')(gp)
        gp = layers.Conv2D(filters, 1, padding='same', activation='relu', name=None if name is None else f'{name}_gpconv')(gp)
        gp = layers.UpSampling2D(size=(x.shape[1], x.shape[2]), interpolation='nearest', name=None if name is None else f'{name}_gup')(gp)
        branches.append(gp)
    out = layers.Concatenate(name=None if name is None else f'{name}_cat')(branches)
    out = layers.Conv2D(filters, 1, padding='same', activation='relu', name=None if name is None else f'{name}_compress')(out)
    return out
