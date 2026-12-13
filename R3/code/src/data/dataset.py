from __future__ import annotations
from typing import Sequence
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from .pairing import build_pairs


def split_pairs(pairs: list[tuple[str, str]], train_ratio: float, val_ratio: float, test_ratio: float, seed: int):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    images = [p[0] for p in pairs]
    masks = [p[1] for p in pairs]

    x_train, x_tmp, y_train, y_tmp = train_test_split(images, masks, test_size=(1.0 - train_ratio), random_state=seed)
    rel_test = test_ratio / (val_ratio + test_ratio)
    x_val, x_test, y_val, y_test = train_test_split(x_tmp, y_tmp, test_size=rel_test, random_state=seed)
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def load_image(path: tf.Tensor, image_size: tuple[int, int], channels: int) -> tf.Tensor:
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=channels, expand_animations=False)
    img = tf.image.resize(img, image_size, method='bilinear')
    img = tf.cast(img, tf.float32) / 255.0
    return img


def load_mask(path: tf.Tensor, image_size: tuple[int, int]) -> tf.Tensor:
    mask = tf.io.read_file(path)
    mask = tf.image.decode_image(mask, channels=1, expand_animations=False)
    mask = tf.image.resize(mask, image_size, method='nearest')
    mask = tf.cast(mask > 127, tf.float32)
    return mask


def augment(img: tf.Tensor, mask: tf.Tensor, cfg: dict) -> tuple[tf.Tensor, tf.Tensor]:
    if cfg.get('flip_left_right', False):
        if tf.random.uniform(()) > 0.5:
            img = tf.image.flip_left_right(img)
            mask = tf.image.flip_left_right(mask)
    if cfg.get('flip_up_down', False):
        if tf.random.uniform(()) > 0.5:
            img = tf.image.flip_up_down(img)
            mask = tf.image.flip_up_down(mask)
    if cfg.get('rotate_90', False):
        k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
        img = tf.image.rot90(img, k)
        mask = tf.image.rot90(mask, k)
    if cfg.get('brightness_delta', 0) > 0:
        img = tf.image.random_brightness(img, cfg['brightness_delta'])
    if cfg.get('contrast_lower', None) is not None and cfg.get('contrast_upper', None) is not None:
        img = tf.image.random_contrast(img, cfg['contrast_lower'], cfg['contrast_upper'])
    if cfg.get('gaussian_noise_std', 0) > 0:
        noise = tf.random.normal(tf.shape(img), stddev=cfg['gaussian_noise_std'])
        img = tf.clip_by_value(img + noise, 0.0, 1.0)
    return img, mask


def make_dataset(image_paths: Sequence[str], mask_paths: Sequence[str], image_size: tuple[int, int], channels: int, batch_size: int, training: bool, aug_cfg: dict):
    ds = tf.data.Dataset.from_tensor_slices((list(image_paths), list(mask_paths)))

    def _map_fn(img_p, msk_p):
        img = load_image(img_p, image_size, channels)
        mask = load_mask(msk_p, image_size)
        if training and aug_cfg.get('enable', False):
            img, mask = augment(img, mask, aug_cfg)
        return img, mask

    ds = ds.map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(512)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
