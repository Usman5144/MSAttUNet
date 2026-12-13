from __future__ import annotations
import tensorflow as tf
from tensorflow.keras import layers, Model
from .blocks import conv_block, residual_block, upsample_concat, multiscale_fusion


def build_unet(input_shape=(256, 256, 3), base_filters: int = 32, dropout: float = 0.1):
    inputs = layers.Input(shape=input_shape)
    f = base_filters

    c1 = conv_block(inputs, f, dropout, 'enc1'); p1 = layers.MaxPooling2D()(c1)
    c2 = conv_block(p1, f*2, dropout, 'enc2'); p2 = layers.MaxPooling2D()(c2)
    c3 = conv_block(p2, f*4, dropout, 'enc3'); p3 = layers.MaxPooling2D()(c3)
    c4 = conv_block(p3, f*8, dropout, 'enc4'); p4 = layers.MaxPooling2D()(c4)
    bn = conv_block(p4, f*16, dropout, 'bottleneck')

    u4 = upsample_concat(bn, c4, f*8, False, 'dec4'); c5 = conv_block(u4, f*8, dropout, 'dec4c')
    u3 = upsample_concat(c5, c3, f*4, False, 'dec3'); c6 = conv_block(u3, f*4, dropout, 'dec3c')
    u2 = upsample_concat(c6, c2, f*2, False, 'dec2'); c7 = conv_block(u2, f*2, dropout, 'dec2c')
    u1 = upsample_concat(c7, c1, f, False, 'dec1'); c8 = conv_block(u1, f, dropout, 'dec1c')

    outputs = layers.Conv2D(1, 1, activation='sigmoid', name='mask')(c8)
    return Model(inputs, outputs, name='unet')


def build_resunet(input_shape=(256, 256, 3), base_filters: int = 32, dropout: float = 0.1):
    inputs = layers.Input(shape=input_shape)
    f = base_filters

    c1 = residual_block(inputs, f, dropout, 'enc1'); p1 = layers.MaxPooling2D()(c1)
    c2 = residual_block(p1, f*2, dropout, 'enc2'); p2 = layers.MaxPooling2D()(c2)
    c3 = residual_block(p2, f*4, dropout, 'enc3'); p3 = layers.MaxPooling2D()(c3)
    c4 = residual_block(p3, f*8, dropout, 'enc4'); p4 = layers.MaxPooling2D()(c4)
    bn = residual_block(p4, f*16, dropout, 'bottleneck')

    u4 = upsample_concat(bn, c4, f*8, False, 'dec4'); c5 = residual_block(u4, f*8, dropout, 'dec4c')
    u3 = upsample_concat(c5, c3, f*4, False, 'dec3'); c6 = residual_block(u3, f*4, dropout, 'dec3c')
    u2 = upsample_concat(c6, c2, f*2, False, 'dec2'); c7 = residual_block(u2, f*2, dropout, 'dec2c')
    u1 = upsample_concat(c7, c1, f, False, 'dec1'); c8 = residual_block(u1, f, dropout, 'dec1c')

    outputs = layers.Conv2D(1, 1, activation='sigmoid', name='mask')(c8)
    return Model(inputs, outputs, name='resunet')


def build_attunet(input_shape=(256, 256, 3), base_filters: int = 32, dropout: float = 0.1):
    inputs = layers.Input(shape=input_shape)
    f = base_filters

    c1 = conv_block(inputs, f, dropout, 'enc1'); p1 = layers.MaxPooling2D()(c1)
    c2 = conv_block(p1, f*2, dropout, 'enc2'); p2 = layers.MaxPooling2D()(c2)
    c3 = conv_block(p2, f*4, dropout, 'enc3'); p3 = layers.MaxPooling2D()(c3)
    c4 = conv_block(p3, f*8, dropout, 'enc4'); p4 = layers.MaxPooling2D()(c4)
    bn = conv_block(p4, f*16, dropout, 'bottleneck')

    u4 = upsample_concat(bn, c4, f*8, True, 'dec4'); c5 = conv_block(u4, f*8, dropout, 'dec4c')
    u3 = upsample_concat(c5, c3, f*4, True, 'dec3'); c6 = conv_block(u3, f*4, dropout, 'dec3c')
    u2 = upsample_concat(c6, c2, f*2, True, 'dec2'); c7 = conv_block(u2, f*2, dropout, 'dec2c')
    u1 = upsample_concat(c7, c1, f, True, 'dec1'); c8 = conv_block(u1, f, dropout, 'dec1c')

    outputs = layers.Conv2D(1, 1, activation='sigmoid', name='mask')(c8)
    return Model(inputs, outputs, name='attunet')

def build_attunet_ms(
    input_shape=(256, 256, 3),
    base_filters: int = 32,
    dropout: float = 0.1,
    ms_dilations: list[int] | None = None,
    use_global_pool: bool = True,
):
    if ms_dilations is None:
        ms_dilations = [1, 2, 4]

    inputs = layers.Input(shape=input_shape)
    f = base_filters

    c1 = conv_block(inputs, f, dropout, 'enc1'); p1 = layers.MaxPooling2D()(c1)
    c2 = conv_block(p1, f*2, dropout, 'enc2'); p2 = layers.MaxPooling2D()(c2)
    c3 = conv_block(p2, f*4, dropout, 'enc3'); p3 = layers.MaxPooling2D()(c3)
    c4 = conv_block(p3, f*8, dropout, 'enc4'); p4 = layers.MaxPooling2D()(c4)

    bn = conv_block(p4, f*16, dropout, 'bottleneck')
    bn = multiscale_fusion(bn, f*8, ms_dilations, use_global_pool, 'msf')

    u4 = upsample_concat(bn, c4, f*8, True, 'dec4'); c5 = conv_block(u4, f*8, dropout, 'dec4c')
    u3 = upsample_concat(c5, c3, f*4, True, 'dec3'); c6 = conv_block(u3, f*4, dropout, 'dec3c')
    u2 = upsample_concat(c6, c2, f*2, True, 'dec2'); c7 = conv_block(u2, f*2, dropout, 'dec2c')
    u1 = upsample_concat(c7, c1, f, True, 'dec1'); c8 = conv_block(u1, f, dropout, 'dec1c')

    outputs = layers.Conv2D(1, 1, activation='sigmoid', name='mask')(c8)
    return Model(inputs, outputs, name='attunet_ms')

def build_ms_attunet(input_shape=(256, 256, 3), base_filters: int = 32, dropout: float = 0.1, ms_dilations: list[int] | None = None, use_global_pool: bool = True):
    if ms_dilations is None:
        ms_dilations = [1, 2, 4]
    inputs = layers.Input(shape=input_shape)
    f = base_filters

    c1 = conv_block(inputs, f, dropout, 'enc1'); p1 = layers.MaxPooling2D()(c1)
    c2 = conv_block(p1, f*2, dropout, 'enc2'); p2 = layers.MaxPooling2D()(c2)
    c3 = conv_block(p2, f*4, dropout, 'enc3'); p3 = layers.MaxPooling2D()(c3)
    c4 = conv_block(p3, f*8, dropout, 'enc4'); p4 = layers.MaxPooling2D()(c4)
    bn = conv_block(p4, f*16, dropout, 'bottleneck')
    bn = multiscale_fusion(bn, f*8, ms_dilations, use_global_pool, 'msf')

    u4 = upsample_concat(bn, c4, f*8, True, 'dec4'); c5 = conv_block(u4, f*8, dropout, 'dec4c')
    u3 = upsample_concat(c5, c3, f*4, True, 'dec3'); c6 = conv_block(u3, f*4, dropout, 'dec3c')
    u2 = upsample_concat(c6, c2, f*2, True, 'dec2'); c7 = conv_block(u2, f*2, dropout, 'dec2c')
    u1 = upsample_concat(c7, c1, f, True, 'dec1'); c8 = conv_block(u1, f, dropout, 'dec1c')

    outputs = layers.Conv2D(1, 1, activation='sigmoid', name='mask')(c8)
    return Model(inputs, outputs, name='ms_attunet')
