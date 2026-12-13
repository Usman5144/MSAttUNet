from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from .utils.config import load_config
from .utils.seed import set_seed
from .data.pairing import build_pairs
from .data.dataset import split_pairs, make_dataset, load_image, load_mask
from .losses import make_loss, dice_coef, iou_metric
from .metrics import binarize, pixel_metrics, instance_metrics, surface_distance_metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--model_path', required=True)
    p.add_argument('--out_dir', required=True)
    return p.parse_args()


def save_prediction_grid(model, x_test, y_test, image_size, channels, threshold, out_path, n=5):
    n = min(n, len(x_test))
    fig, axes = plt.subplots(n, 3, figsize=(10, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)
    for i in range(n):
        img = load_image(tf.constant(x_test[i]), image_size, channels).numpy()
        gt = load_mask(tf.constant(y_test[i]), image_size).numpy().squeeze()
        pred = model.predict(np.expand_dims(img, 0), verbose=0)[0, ..., 0]
        pred_bin = binarize(pred, threshold)
        axes[i, 0].imshow(img)
        axes[i, 0].set_title('Image')
        axes[i, 1].imshow(gt, cmap='gray')
        axes[i, 1].set_title('GT')
        axes[i, 2].imshow(pred_bin, cmap='gray')
        axes[i, 2].set_title('Pred')
        for j in range(3):
            axes[i, j].axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg['seed'])

    data_cfg = cfg['data']
    train_cfg = cfg['training']
    metric_cfg = cfg['metrics']
    image_size = tuple(data_cfg['image_size'])
    channels = int(data_cfg['channels'])

    pairs = build_pairs(data_cfg['data_dir'], data_cfg['image_extensions'], data_cfg['mask_suffixes'])
    if data_cfg.get('max_samples'):
        pairs = pairs[:int(data_cfg['max_samples'])]
    _, _, (x_test, y_test) = split_pairs(
        pairs,
        data_cfg['split']['train'],
        data_cfg['split']['val'],
        data_cfg['split']['test'],
        cfg['seed'],
    )

    test_ds = make_dataset(x_test, y_test, image_size, channels, train_cfg['batch_size'], False, cfg['augmentation'])

    model = tf.keras.models.load_model(
        args.model_path,
        custom_objects={
            'dice_coef': dice_coef,
            'iou_metric': iou_metric,
            '_loss': make_loss(cfg['loss']),
        },
        compile=False,
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(train_cfg['learning_rate']), loss=make_loss(cfg['loss']), metrics=[dice_coef, iou_metric, 'accuracy'])

    eval_dict = model.evaluate(test_ds, return_dict=True, verbose=0)
    print('Test metrics:')
    for k, v in eval_dict.items():
        print(f'  {k}: {v:.4f}')

    rows = []
    for img_path, mask_path in zip(x_test, y_test):
        img = load_image(tf.constant(img_path), image_size, channels).numpy()
        gt = load_mask(tf.constant(mask_path), image_size).numpy().squeeze().astype(np.uint8)
        pred_prob = model.predict(np.expand_dims(img, 0), verbose=0)[0, ..., 0]
        pred = binarize(pred_prob, metric_cfg['threshold'])
        row = {'image': img_path}
        row.update(pixel_metrics(gt, pred))
        row.update(instance_metrics(gt, pred))
        row.update(surface_distance_metrics(gt, pred, percentile=metric_cfg.get('hausdorff_percentile', 95)))
        rows.append(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    details = pd.DataFrame(rows)
    summary = details.drop(columns=['image']).mean(numeric_only=True).to_frame('mean').T
    details.to_csv(out_dir / 'per_image_metrics.csv', index=False)
    summary.to_csv(out_dir / 'summary_metrics.csv', index=False)
    save_prediction_grid(model, x_test, y_test, image_size, channels, metric_cfg['threshold'], out_dir / 'sample_predictions.png')
    print(summary.to_string(index=False))
    print(f'Saved outputs to {out_dir.resolve()}')


if __name__ == '__main__':
    main()
