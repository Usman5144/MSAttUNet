from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


import LGFFM.Model as LG
from sam2.build_sam import build_sam2 as official_build_sam2

from revision_adapter.dataset_ultrasound_lgffm import (
    UltrasoundDataset,
    load_frozen_manifest,
)


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--config", required=True)
    p.add_argument("--project_root", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--sam2_checkpoint", required=True)
    p.add_argument("--smoke", action="store_true")

    return p.parse_args()


def set_reproducibility(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    try:
        torch.use_deterministic_algorithms(
            True,
            warn_only=True,
        )
    except Exception:
        pass


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")

    return torch.device("cpu")


def build_lgffm(checkpoint_path, device):
    def build_sam2_portable(
        config_file,
        ckpt_path=None,
        **kwargs,
    ):
        kwargs.pop("device", None)

        return official_build_sam2(
            config_file,
            ckpt_path,
            device="cpu",
            **kwargs,
        )

    LG.build_sam2 = build_sam2_portable

    model = LG.LGFFM(
        checkpoint_path=str(checkpoint_path),
        num_classes=1,
    )

    model = model.to(device)

    return model


def normalize_lgffm(images):
    mean = torch.tensor(
        [0.485, 0.456, 0.406],
        dtype=images.dtype,
        device=images.device,
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225],
        dtype=images.dtype,
        device=images.device,
    ).view(1, 3, 1, 1)

    return (images - mean) / std


def soft_dice(
    y_true,
    y_prob,
    smooth=1e-6,
):
    intersection = torch.sum(
        y_true * y_prob,
        dim=(1, 2, 3),
    )

    denom = (
        torch.sum(
            y_true,
            dim=(1, 2, 3),
        )
        +
        torch.sum(
            y_prob,
            dim=(1, 2, 3),
        )
    )

    dice = (
        2.0 * intersection
        + smooth
    ) / (
        denom
        + smooth
    )

    return dice.mean()


def soft_iou(
    y_true,
    y_prob,
    smooth=1e-6,
):
    intersection = torch.sum(
        y_true * y_prob,
        dim=(1, 2, 3),
    )

    union = (
        torch.sum(
            y_true + y_prob,
            dim=(1, 2, 3),
        )
        - intersection
    )

    return (
        (
            intersection + smooth
        )
        /
        (
            union + smooth
        )
    ).mean()


def dice_bce_loss(
    logits,
    y_true,
):
    bce = F.binary_cross_entropy_with_logits(
        logits,
        y_true,
        reduction="mean",
    )

    probabilities = torch.sigmoid(
        logits
    )

    dice = soft_dice(
        y_true,
        probabilities,
    )

    loss = bce + (1.0 - dice)

    return loss, bce, dice


def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
):
    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    totals = {
        "loss": 0.0,
        "bce": 0.0,
        "dice": 0.0,
        "iou": 0.0,
    }

    total_n = 0

    for batch in loader:
        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        masks = batch["mask"].to(
            device,
            non_blocking=True,
        )

        images = normalize_lgffm(
            images
        )

        if training:
            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(training):
            logits = model(images)

            loss, bce, dice = dice_bce_loss(
                logits,
                masks,
            )

            probabilities = torch.sigmoid(
                logits
            )

            iou = soft_iou(
                masks,
                probabilities,
            )

            if training:
                loss.backward()
                optimizer.step()

        bs = int(
            images.shape[0]
        )

        totals["loss"] += (
            float(loss.detach().cpu())
            * bs
        )

        totals["bce"] += (
            float(bce.detach().cpu())
            * bs
        )

        totals["dice"] += (
            float(dice.detach().cpu())
            * bs
        )

        totals["iou"] += (
            float(iou.detach().cpu())
            * bs
        )

        total_n += bs

    return {
        key: value / total_n
        for key, value in totals.items()
    }


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(
                1024 * 1024
            )

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def main():
    args = parse_args()

    os.chdir(REPO_ROOT)

    set_reproducibility(
        args.seed
    )

    root = Path(
        args.project_root
    ).expanduser().resolve()

    config_path = Path(
        args.config
    ).expanduser().resolve()

    output_dir = Path(
        args.output_dir
    ).expanduser().resolve()

    sam2_checkpoint = Path(
        args.sam2_checkpoint
    ).expanduser().resolve()

    if not sam2_checkpoint.exists():
        raise FileNotFoundError(
            sam2_checkpoint
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        config_path,
        "r",
    ) as f:
        cfg = yaml.safe_load(f)

    manifest = load_frozen_manifest(
        root / cfg["data"]["manifest"],
        root,
    )

    train_records = manifest["train"]
    val_records = manifest["val"]
    test_records = manifest["test"]

    batch_size = int(
        cfg["training"]["batch_size"]
    )

    epochs = int(
        cfg["training"]["epochs"]
    )

    if args.smoke:
        train_records = train_records[:2]
        val_records = val_records[:2]
        batch_size = 1
        epochs = 1

    device = get_device()

    print("=" * 72)
    print("LGFFM REVISION TRAINING")
    print("=" * 72)

    print(
        "Dataset:",
        cfg["dataset_name"],
    )

    print(
        "Architecture:",
        "LGFFM + SAM2 Hiera-Large",
    )

    print(
        "Seed:",
        args.seed,
    )

    print(
        "Device:",
        device,
    )

    print(
        "Train:",
        len(train_records),
    )

    print(
        "Val:",
        len(val_records),
    )

    print(
        "Frozen test:",
        len(test_records),
    )

    print(
        "Image size:",
        "(256, 256)",
    )

    print(
        "Batch size:",
        batch_size,
    )

    print(
        "Epochs:",
        epochs,
    )

    train_dataset = UltrasoundDataset(
        train_records,
        image_size=(256, 256),
        training=True,
        augmentation=cfg["augmentation"],
        seed=args.seed,
    )

    val_dataset = UltrasoundDataset(
        val_records,
        image_size=(256, 256),
        training=False,
        augmentation=cfg["augmentation"],
        seed=args.seed,
    )

    generator = torch.Generator()
    generator.manual_seed(
        args.seed
    )

    pin_memory = (
        device.type == "cuda"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    print(
        "Loading official SAM2 checkpoint:",
        sam2_checkpoint,
    )

    model = build_lgffm(
        sam2_checkpoint,
        device,
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen_params = (
        total_params
        - trainable_params
    )

    print(
        "SAM2 initialization: LOADED"
    )

    print(
        "Total parameters:",
        f"{total_params:,}",
    )

    print(
        "Trainable parameters:",
        f"{trainable_params:,}",
    )

    print(
        "Frozen parameters:",
        f"{frozen_params:,}",
    )

    learning_rate = float(
        cfg["training"]["learning_rate"]
    )

    trainable_parameters = [
        p
        for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=learning_rate,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=int(
                cfg["training"][
                    "reduce_lr_patience"
                ]
            ),
            min_lr=1e-7,
        )
    )

    early_patience = int(
        cfg["training"][
            "early_stopping_patience"
        ]
    )

    best_val_loss = float("inf")
    wait = 0

    history = []

    checkpoint_path = (
        output_dir / "best.pt"
    )

    for epoch in range(
        1,
        epochs + 1,
    ):
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            optimizer=optimizer,
        )

        with torch.no_grad():
            val_metrics = run_epoch(
                model,
                val_loader,
                device,
                optimizer=None,
            )

        previous_lr = float(
            optimizer.param_groups[0]["lr"]
        )

        scheduler.step(
            val_metrics["loss"]
        )

        current_lr = float(
            optimizer.param_groups[0]["lr"]
        )

        row = {
            "epoch": epoch,
            "learning_rate":
                current_lr,
            "train_loss":
                train_metrics["loss"],
            "train_bce":
                train_metrics["bce"],
            "train_dice":
                train_metrics["dice"],
            "train_iou":
                train_metrics["iou"],
            "val_loss":
                val_metrics["loss"],
            "val_bce":
                val_metrics["bce"],
            "val_dice":
                val_metrics["dice"],
            "val_iou":
                val_metrics["iou"],
        }

        history.append(row)

        print(
            f"Epoch {epoch:03d}/{epochs:03d} "
            f"- loss {train_metrics['loss']:.6f} "
            f"- dice {train_metrics['dice']:.6f} "
            f"- iou {train_metrics['iou']:.6f} "
            f"- val_loss {val_metrics['loss']:.6f} "
            f"- val_dice {val_metrics['dice']:.6f} "
            f"- val_iou {val_metrics['iou']:.6f} "
            f"- lr {current_lr:.2e}",
            flush=True,
        )

        if current_lr < previous_lr:
            print(
                "Learning rate reduced:",
                previous_lr,
                "->",
                current_lr,
            )

        if (
            val_metrics["loss"]
            < best_val_loss
        ):
            best_val_loss = (
                val_metrics["loss"]
            )

            wait = 0

            torch.save(
                {
                    "model_state":
                        model.state_dict(),
                    "architecture":
                        "LGFFM",
                    "backbone":
                        "SAM2 Hiera-Large",
                    "seed":
                        args.seed,
                    "dataset":
                        cfg["dataset_name"],
                    "image_size":
                        [256, 256],
                    "best_val_loss":
                        best_val_loss,
                },
                checkpoint_path,
            )

            print(
                "Best checkpoint saved:",
                checkpoint_path,
            )

        else:
            wait += 1

        if wait >= early_patience:
            print(
                "Early stopping after",
                early_patience,
                "epochs without improvement.",
            )
            break

    history_path = (
        output_dir
        / "training_history.csv"
    )

    with open(
        history_path,
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                history[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            history
        )

    metadata = {
        "dataset":
            cfg["dataset_name"],
        "architecture":
            "LGFFM",
        "backbone":
            "original SAM2 Hiera-Large",
        "seed":
            args.seed,
        "train_count":
            len(train_records),
        "val_count":
            len(val_records),
        "frozen_test_count":
            len(test_records),
        "image_size":
            [256, 256],
        "batch_size":
            batch_size,
        "epochs_requested":
            epochs,
        "epochs_completed":
            len(history),
        "optimizer":
            "Adam",
        "learning_rate":
            learning_rate,
        "loss":
            "BCE + (1 - per-image soft Dice)",
        "normalization":
            "ImageNet mean/std after matched augmentation",
        "total_parameters":
            int(total_params),
        "trainable_parameters":
            int(trainable_params),
        "frozen_parameters":
            int(frozen_params),
        "sam2_checkpoint":
            str(sam2_checkpoint),
        "sam2_sha256":
            sha256_file(
                sam2_checkpoint
            ),
        "torch_version":
            torch.__version__,
        "device":
            str(device),
        "smoke":
            bool(args.smoke),
    }

    with open(
        output_dir
        / "run_metadata.json",
        "w",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )

    print("=" * 72)
    print("LGFFM TRAINING FINISHED")
    print(
        "Best checkpoint:",
        checkpoint_path,
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
