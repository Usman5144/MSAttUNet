from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
from .utils.config import load_config
from .data.dataset import load_image
from .metrics import binarize
from .losses import make_loss, dice_coef, iou_metric


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--model_path', required=True)
    p.add_argument('--image_path', required=True)
    p.add_argument('--out_path', required=True)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    image_size = tuple(cfg['data']['image_size'])
    channels = int(cfg['data']['channels'])
    threshold = float(cfg['metrics']['threshold'])

    model = tf.keras.models.load_model(
        args.model_path,
        custom_objects={'dice_coef': dice_coef, 'iou_metric': iou_metric, '_loss': make_loss(cfg['loss'])},
        compile=False,
    )
    img = load_image(tf.constant(args.image_path), image_size, channels).numpy()
    pred = model.predict(np.expand_dims(img, 0), verbose=0)[0, ..., 0]
    pred_bin = (binarize(pred, threshold) * 255).astype(np.uint8)
    Image.fromarray(pred_bin).save(args.out_path)
    print(f'Saved mask to {args.out_path}')


if __name__ == '__main__':
    main()
