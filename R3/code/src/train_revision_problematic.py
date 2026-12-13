from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from .utils.config import load_config
from .data.manifest import load_manifest, split_paths
from .data.dataset_revision import make_dataset_revision
from .models.registry import build_model
from .losses import make_loss, dice_coef, iou_metric


EXISTING_MODELS = [
    "unet",
    "resunet",
    "attunet",
    "attunet_ms",
    "ms_attunet",
    "unetpp",
]


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--config",
        required=True
    )

    p.add_argument(
        "--model",
        required=True,
        choices=EXISTING_MODELS
    )

    p.add_argument(
        "--seed",
        type=int,
        required=True
    )

    p.add_argument(
        "--project_root",
        required=True
    )

    p.add_argument(
        "--smoke",
        action="store_true"
    )

    return p.parse_args()


def set_reproducibility(seed: int):
    tf.keras.utils.set_random_seed(seed)

    np.random.seed(seed)

    try:
        tf.config.experimental.enable_op_determinism()
        print("TensorFlow deterministic ops: ENABLED")
    except Exception as e:
        print(
            "Could not enable deterministic ops:",
            repr(e)
        )


def main():
    args = parse_args()

    project_root = Path(
        args.project_root
    ).expanduser().resolve()

    cfg = load_config(args.config)

    dataset_name = cfg["dataset_name"]

    set_reproducibility(
        args.seed
    )

    manifest_path = (
        project_root /
        cfg["data"]["manifest"]
    )

    manifest = load_manifest(
        manifest_path,
        project_root
    )

    x_train, y_train = split_paths(
        manifest,
        "train"
    )

    x_val, y_val = split_paths(
        manifest,
        "val"
    )

    x_test, y_test = split_paths(
        manifest,
        "test"
    )

    if args.smoke:
        x_train = x_train[:8]
        y_train = y_train[:8]

        x_val = x_val[:4]
        y_val = y_val[:4]

    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    aug_cfg = cfg["augmentation"]

    image_size = tuple(
        data_cfg["image_size"]
    )

    channels = int(
        data_cfg["channels"]
    )

    batch_size = int(
        train_cfg["batch_size"]
    )

    epochs = int(
        train_cfg["epochs"]
    )

    if args.smoke:
        batch_size = 2
        epochs = 1

    print("=" * 70)
    print("REVISION TRAINING")
    print("=" * 70)

    print("Dataset:", dataset_name)
    print("Model:", args.model)
    print("Seed:", args.seed)
    print("Manifest:", manifest_path)
    print("Train:", len(x_train))
    print("Val:", len(x_val))
    print("Frozen test:", len(x_test))
    print("Image size:", image_size)
    print("Batch size:", batch_size)
    print("Epochs:", epochs)
    print("Smoke:", args.smoke)

    train_ds = make_dataset_revision(
        x_train,
        y_train,
        image_size,
        channels,
        batch_size,
        True,
        aug_cfg,
        args.seed,
    )

    val_ds = make_dataset_revision(
        x_val,
        y_val,
        image_size,
        channels,
        batch_size,
        False,
        aug_cfg,
        args.seed,
    )

    input_shape = (
        image_size[0],
        image_size[1],
        channels
    )

    if args.model not in cfg["models"]:
        raise KeyError(
            f"Model '{args.model}' missing from "
            f"{args.config}"
        )

    model_cfg = cfg["models"][
        args.model
    ]

    model = build_model(
        args.model,
        input_shape=input_shape,
        model_cfg=model_cfg
    )

    loss_fn = make_loss(
        cfg["loss"]
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=float(
            train_cfg["learning_rate"]
        )
    )

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            dice_coef,
            iou_metric,
            "accuracy"
        ],
    )

    print(
        "Parameters:",
        f"{model.count_params():,}"
    )

    if args.smoke:
        save_dir = (
            project_root /
            "smoke_results" /
            dataset_name /
            args.model /
            f"seed_{args.seed}"
        )
    else:
        save_dir = (
            project_root /
            "results" /
            dataset_name /
            args.model /
            f"seed_{args.seed}"
        )

    print("[DEBUG A] Creating output directory...", flush=True)
    save_dir.mkdir(
        parents=True,
        exist_ok=True
    )
    print("[DEBUG A] Output directory OK", flush=True)

    ckpt_path = (
        save_dir /
        "best.keras"
    )

    history_path = (
        save_dir /
        "history.csv"
    )

    metadata_path = (
        save_dir /
        "run_metadata.json"
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(ckpt_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=int(
                train_cfg[
                    "reduce_lr_patience"
                ]
            ),
            factor=0.5,
            min_lr=1e-7,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(
                train_cfg[
                    "early_stopping_patience"
                ]
            ),
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            str(
                save_dir /
                "training_log.csv"
            )
        ),
    ]

    metadata = {
        "dataset": dataset_name,
        "model": args.model,
        "seed": args.seed,
        "manifest": str(
            cfg["data"]["manifest"]
        ),
        "train_count": len(x_train),
        "val_count": len(x_val),
        "test_count": len(x_test),
        "image_size": list(
            image_size
        ),
        "channels": channels,
        "batch_size": batch_size,
        "epochs_max": epochs,
        "learning_rate": float(
            train_cfg["learning_rate"]
        ),
        "parameter_count": int(
            model.count_params()
        ),
        "tensorflow": tf.__version__,
        "keras": tf.keras.__version__,
        "python": platform.python_version(),
        "gpu_devices": [
            str(x)
            for x in
            tf.config.list_physical_devices(
                "GPU"
            )
        ],
        "smoke_test": bool(
            args.smoke
        ),
        "model_config": model_cfg,
        "loss_config": cfg["loss"],
        "augmentation": aug_cfg,
    }

    print("[DEBUG B] Writing metadata...", flush=True)
    with open(
        metadata_path,
        "w"
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2
        )

    print("[DEBUG B] Metadata OK", flush=True)
    print("[DEBUG C] Entering model.fit()...", flush=True)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=2
    )

    print("[DEBUG D] model.fit() completed", flush=True)

    pd.DataFrame(
        history.history
    ).to_csv(
        history_path,
        index=False
    )

    print("\n" + "=" * 70)
    print("TRAINING FINISHED")
    print("=" * 70)

    print(
        "Best model:",
        ckpt_path
    )

    print(
        "History:",
        history_path
    )

    print(
        "Metadata:",
        metadata_path
    )


if __name__ == "__main__":
    main()
