from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from .utils.config import load_config
from .data.manifest import load_manifest, split_paths
from .data.dataset_revision import make_dataset_revision
from .models.registry import build_model
from .losses import make_loss, dice_coef, iou_metric


def args_parser():
    p = argparse.ArgumentParser()

    p.add_argument("--config", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--project_root", required=True)
    p.add_argument("--smoke", action="store_true")

    return p.parse_args()


def main():
    args = args_parser()

    root = Path(args.project_root).expanduser().resolve()
    cfg = load_config(args.config)

    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------
    tf.keras.utils.set_random_seed(args.seed)
    np.random.seed(args.seed)

    try:
        # Strict GPU op determinism is not enforced because some
        # TensorFlow CUDA kernels used by this architecture do not
        # provide deterministic gradients. Random seeds remain fixed.
        print("TensorFlow deterministic ops: NOT STRICTLY ENFORCED", flush=True)
    except Exception as e:
        print("Determinism warning:", repr(e), flush=True)

    # --------------------------------------------------------
    # Frozen manifest
    # --------------------------------------------------------
    manifest = load_manifest(
        root / cfg["data"]["manifest"],
        root
    )

    xtr, ytr = split_paths(manifest, "train")
    xva, yva = split_paths(manifest, "val")
    xte, yte = split_paths(manifest, "test")

    if args.smoke:
        xtr, ytr = xtr[:8], ytr[:8]
        xva, yva = xva[:4], yva[:4]

    image_size = tuple(cfg["data"]["image_size"])
    channels = int(cfg["data"]["channels"])

    batch_size = int(cfg["training"]["batch_size"])
    epochs = int(cfg["training"]["epochs"])

    if args.smoke:
        batch_size = 2
        epochs = 1

    print("=" * 70, flush=True)
    print("REVISION TRAINING", flush=True)
    print("=" * 70, flush=True)
    print("Dataset:", cfg["dataset_name"], flush=True)
    print("Model:", args.model, flush=True)
    print("Seed:", args.seed, flush=True)
    print("Train:", len(xtr), flush=True)
    print("Val:", len(xva), flush=True)
    print("Frozen test:", len(xte), flush=True)
    print("Batch size:", batch_size, flush=True)
    print("Epochs:", epochs, flush=True)

    # --------------------------------------------------------
    # Datasets
    # --------------------------------------------------------
    print("[A] Building datasets...", flush=True)

    train_ds = make_dataset_revision(
        xtr,
        ytr,
        image_size,
        channels,
        batch_size,
        True,
        cfg["augmentation"],
        args.seed,
    )

    val_ds = make_dataset_revision(
        xva,
        yva,
        image_size,
        channels,
        batch_size,
        False,
        cfg["augmentation"],
        args.seed,
    )

    print("[A] Datasets OK", flush=True)

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    print("[B] Building model...", flush=True)

    model = build_model(
        args.model,
        input_shape=(
            image_size[0],
            image_size[1],
            channels
        ),
        model_cfg=cfg["models"][args.model],
    )

    print(
        "[B] Parameters:",
        f"{model.count_params():,}",
        flush=True
    )

    # --------------------------------------------------------
    # Compile
    # --------------------------------------------------------
    print("[C] Compiling...", flush=True)

    model.compile(
        jit_compile=False,
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=float(
                cfg["training"]["learning_rate"]
            )
        ),
        loss=make_loss(cfg["loss"]),
        metrics=[
            dice_coef,
            iou_metric,
            "accuracy",
        ],
    )

    print("[C] Compile OK", flush=True)

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------
    base = "smoke_results" if args.smoke else "results"

    out = (
        root /
        base /
        cfg["dataset_name"] /
        args.model /
        f"seed_{args.seed}"
    )

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Callbacks
    # --------------------------------------------------------
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(out / "best.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=int(
                cfg["training"]["reduce_lr_patience"]
            ),
            factor=0.5,
            min_lr=1e-7,
            verbose=1,
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(
                cfg["training"]["early_stopping_patience"]
            ),
            restore_best_weights=True,
            verbose=1,
        ),

        tf.keras.callbacks.CSVLogger(
            str(out / "training_log.csv")
        ),
    ]

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------
    print("[D] Starting model.fit()...", flush=True)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=2,
    )

    print("[D] model.fit() PASSED", flush=True)

    # --------------------------------------------------------
    # Save simple history
    # --------------------------------------------------------
    history_dict = {
        k: [float(v) for v in values]
        for k, values in history.history.items()
    }

    with open(out / "history.json", "w") as f:
        json.dump(
            history_dict,
            f,
            indent=2
        )

    run_info = {
        "dataset": cfg["dataset_name"],
        "model": args.model,
        "seed": args.seed,
        "train_count": len(xtr),
        "val_count": len(xva),
        "frozen_test_count": len(xte),
        "batch_size": batch_size,
        "epochs": epochs,
        "parameters": int(model.count_params()),
        "tensorflow": tf.__version__,
        "smoke": bool(args.smoke),
    }

    with open(out / "run_metadata.json", "w") as f:
        json.dump(
            run_info,
            f,
            indent=2
        )

    print("=" * 70, flush=True)
    print("TRAINING FINISHED SUCCESSFULLY", flush=True)
    print("Output:", out, flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
