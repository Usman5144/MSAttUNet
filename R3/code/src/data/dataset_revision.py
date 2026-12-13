from __future__ import annotations

from typing import Sequence
import tensorflow as tf

from .dataset import load_image, load_mask, augment


def make_dataset_revision(
    image_paths: Sequence[str],
    mask_paths: Sequence[str],
    image_size: tuple[int, int],
    channels: int,
    batch_size: int,
    training: bool,
    aug_cfg: dict,
    seed: int,
):
    if len(image_paths) != len(mask_paths):
        raise ValueError(
            f"Image/mask length mismatch: "
            f"{len(image_paths)} vs {len(mask_paths)}"
        )

    ds = tf.data.Dataset.from_tensor_slices(
        (list(image_paths), list(mask_paths))
    )

    def _map_fn(img_p, mask_p):
        img = load_image(
            img_p,
            image_size,
            channels
        )

        mask = load_mask(
            mask_p,
            image_size
        )

        if training and aug_cfg.get("enable", False):
            img, mask = augment(
                img,
                mask,
                aug_cfg
            )

        return img, mask

    options = tf.data.Options()
    options.experimental_deterministic = True
    ds = ds.with_options(options)

    ds = ds.map(
        _map_fn,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True
    )

    if training:
        buffer_size = min(
            max(len(image_paths), 1),
            2048
        )

        ds = ds.shuffle(
            buffer_size=buffer_size,
            seed=seed,
            reshuffle_each_iteration=True
        )

    ds = ds.batch(
        batch_size,
        drop_remainder=False
    )

    ds = ds.prefetch(
        tf.data.AUTOTUNE
    )

    return ds
