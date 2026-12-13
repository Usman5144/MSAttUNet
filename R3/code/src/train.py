from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import tensorflow as tf

from .utils.config import load_config
from .utils.seed import set_seed
from .data.pairing import build_pairs
from .data.dataset import split_pairs, make_dataset
from .models.registry import build_model
from .losses import make_loss, dice_coef, iou_metric


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument(
        '--model',
        required=True,
        choices=['unet', 'resunet', 'attunet', 'attunet_ms', 'ms_attunet', 'unetpp']
    )
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg['seed'])

    data_cfg = cfg['data']
    train_cfg = cfg['training']
    aug_cfg = cfg['augmentation']

    pairs = build_pairs(
        data_cfg['data_dir'],
        data_cfg['image_extensions'],
        data_cfg['mask_suffixes']
    )
    if data_cfg.get('max_samples'):
        pairs = pairs[:int(data_cfg['max_samples'])]
    print(f'Total pairs: {len(pairs)}')

    (x_train, y_train), (x_val, y_val), _ = split_pairs(
        pairs,
        data_cfg['split']['train'],
        data_cfg['split']['val'],
        data_cfg['split']['test'],
        cfg['seed'],
    )
    print(f'Train={len(x_train)} Val={len(x_val)}')

    image_size = tuple(data_cfg['image_size'])
    channels = int(data_cfg['channels'])

    train_ds = make_dataset(
        x_train, y_train, image_size, channels,
        train_cfg['batch_size'], True, aug_cfg
    )
    val_ds = make_dataset(
        x_val, y_val, image_size, channels,
        train_cfg['batch_size'], False, aug_cfg
    )

    input_shape = (image_size[0], image_size[1], channels)
    model_cfg = cfg['models'][args.model]
    model = build_model(args.model, input_shape=input_shape, model_cfg=model_cfg)
    model.summary()

    loss_fn = make_loss(cfg['loss'])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(train_cfg['learning_rate']),
        loss=loss_fn,
        metrics=[dice_coef, iou_metric, 'accuracy'],
    )

    save_dir = Path(train_cfg['save_dir'])
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f'{args.model}_best.keras'

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(ckpt_path),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            patience=train_cfg['reduce_lr_patience'],
            factor=0.5,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=train_cfg['early_stopping_patience'],
            restore_best_weights=True,
            verbose=1
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=train_cfg['epochs'],
        callbacks=callbacks
    )

    hist_df = pd.DataFrame(history.history)
    hist_path = save_dir / f'{args.model}_history.csv'
    hist_df.to_csv(hist_path, index=False)

    print(f'Saved best model to: {ckpt_path}')
    print(f'Saved history to: {hist_path}')


if __name__ == '__main__':
    main()
