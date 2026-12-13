from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

# ------------------------------------------------------------
# Official TransUNet repository
# ------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(REPO_ROOT),
    )

from networks.vit_seg_modeling import (
    VisionTransformer as ViT_seg,
)
from networks.vit_seg_modeling import (
    CONFIGS as CONFIGS_ViT_seg,
)

from revision_adapter.dataset_ultrasound import (
    UltrasoundDataset,
    load_frozen_manifest,
)


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--config",
        required=True,
    )

    p.add_argument(
        "--project_root",
        required=True,
    )

    p.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    p.add_argument(
        "--output_dir",
        required=True,
    )

    p.add_argument(
        "--pretrained_npz",
        default=None,
    )

    p.add_argument(
        "--smoke",
        action="store_true",
    )

    return p.parse_args()


def set_reproducibility(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    try:
        torch.use_deterministic_algorithms(
            True,
            warn_only=True,
        )
    except Exception:
        pass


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

    return torch.mean(
        dice
    )


def soft_iou(
    y_true,
    y_prob,
    smooth=1e-6,
):
    inter = torch.sum(
        y_true * y_prob,
        dim=(1, 2, 3),
    )

    union = (
        torch.sum(
            y_true + y_prob,
            dim=(1, 2, 3),
        )
        - inter
    )

    iou = (
        inter
        + smooth
    ) / (
        union
        + smooth
    )

    return torch.mean(
        iou
    )


def dice_bce_loss(
    logits,
    y_true,
):
    # Exact TensorFlow equivalent:
    #
    # BCE mean over all elements
    # +
    # (1 - mean per-image soft Dice)

    bce = F.binary_cross_entropy_with_logits(
        logits,
        y_true,
        reduction="mean",
    )

    y_prob = torch.sigmoid(
        logits
    )

    dice = soft_dice(
        y_true,
        y_prob,
        smooth=1e-6,
    )

    loss = (
        bce
        + (1.0 - dice)
    )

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

    total_loss = 0.0
    total_bce = 0.0
    total_dice = 0.0
    total_iou = 0.0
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

        if training:
            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(
            training
        ):
            logits = model(
                images
            )

            loss, bce, dice = (
                dice_bce_loss(
                    logits,
                    masks,
                )
            )

            probs = torch.sigmoid(
                logits
            )

            iou = soft_iou(
                masks,
                probs,
                smooth=1e-6,
            )

            if training:
                loss.backward()
                optimizer.step()

        bs = int(
            images.shape[0]
        )

        total_loss += (
            float(loss.detach().cpu())
            * bs
        )

        total_bce += (
            float(bce.detach().cpu())
            * bs
        )

        total_dice += (
            float(dice.detach().cpu())
            * bs
        )

        total_iou += (
            float(iou.detach().cpu())
            * bs
        )

        total_n += bs

    return {
        "loss": total_loss / total_n,
        "bce": total_bce / total_n,
        "dice": total_dice / total_n,
        "iou": total_iou / total_n,
    }


def sha256_file(path):
    path = Path(path)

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

    set_reproducibility(
        args.seed
    )

    project_root = Path(
        args.project_root
    ).expanduser().resolve()

    config_path = Path(
        args.config
    ).expanduser().resolve()

    output_dir = Path(
        args.output_dir
    ).expanduser().resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        config_path,
        "r",
    ) as f:
        cfg = yaml.safe_load(
            f
        )

    manifest_path = (
        project_root
        / cfg["data"]["manifest"]
    )

    manifest = load_frozen_manifest(
        manifest_path,
        project_root,
    )

    train_records = manifest[
        "train"
    ]

    val_records = manifest[
        "val"
    ]

    test_records = manifest[
        "test"
    ]

    image_size = tuple(
        int(x)
        for x in cfg[
            "data"
        ]["image_size"]
    )

    if (
        image_size[0]
        != image_size[1]
    ):
        raise ValueError(
            "Official TransUNet adapter currently requires square input."
        )

    batch_size = int(
        cfg["training"][
            "batch_size"
        ]
    )

    epochs = int(
        cfg["training"][
            "epochs"
        ]
    )

    if args.smoke:
        train_records = train_records[
            :8
        ]

        val_records = val_records[
            :4
        ]

        batch_size = 2
        epochs = 1

    if (
        not args.smoke
        and args.pretrained_npz is None
    ):
        raise ValueError(
            "Full TransUNet runs require "
            "--pretrained_npz R50+ViT-B_16.npz"
        )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(
        "=" * 72
    )
    print(
        "TRANSUNET REVISION TRAINING"
    )
    print(
        "=" * 72
    )

    print(
        "Dataset:",
        cfg["dataset_name"],
    )

    print(
        "Architecture:",
        "R50-ViT-B_16",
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
        image_size,
    )

    print(
        "Batch size:",
        batch_size,
    )

    print(
        "Epochs:",
        epochs,
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------
    train_ds = UltrasoundDataset(
        train_records,
        image_size=image_size,
        training=True,
        augmentation=cfg[
            "augmentation"
        ],
        seed=args.seed,
    )

    val_ds = UltrasoundDataset(
        val_records,
        image_size=image_size,
        training=False,
        augmentation=cfg[
            "augmentation"
        ],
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
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
        generator=generator,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    # --------------------------------------------------------
    # Official TransUNet architecture
    # --------------------------------------------------------
    vit_config = copy.deepcopy(
        CONFIGS_ViT_seg[
            "R50-ViT-B_16"
        ]
    )

    vit_config.n_classes = 1
    vit_config.n_skip = 3

    patch_size = 16

    vit_config.patches.grid = (
        int(
            image_size[0]
            / patch_size
        ),
        int(
            image_size[1]
            / patch_size
        ),
    )

    model = ViT_seg(
        vit_config,
        img_size=image_size[0],
        num_classes=1,
    )

    # --------------------------------------------------------
    # Official pretrained R50+ViT-B/16 initialization
    # --------------------------------------------------------
    pretrained_sha256 = None

    if args.pretrained_npz is not None:
        pretrained_path = Path(
            args.pretrained_npz
        ).expanduser().resolve()

        if not pretrained_path.exists():
            raise FileNotFoundError(
                pretrained_path
            )

        print(
            "Loading pretrained weights:",
            pretrained_path,
        )

        weights = np.load(
            pretrained_path
        )

        model.load_from(
            weights
        )

        pretrained_sha256 = (
            sha256_file(
                pretrained_path
            )
        )

        print(
            "Pretrained initialization: LOADED"
        )

    elif args.smoke:
        print(
            "Pretrained initialization: SKIPPED "
            "(allowed only for smoke test)"
        )

    model = model.to(
        device
    )

    n_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        "Parameters:",
        f"{n_params:,}",
    )

    # --------------------------------------------------------
    # Exact matched optimizer
    # --------------------------------------------------------
    learning_rate = float(
        cfg["training"][
            "learning_rate"
        ]
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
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

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------
    best_val_loss = float(
        "inf"
    )

    wait = 0

    history_rows = []

    checkpoint_path = (
        output_dir
        / "best.pt"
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
            optimizer.param_groups[
                0
            ]["lr"]
        )

        scheduler.step(
            val_metrics[
                "loss"
            ]
        )

        current_lr = float(
            optimizer.param_groups[
                0
            ]["lr"]
        )

        row = {
            "epoch": epoch,
            "learning_rate": current_lr,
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

        history_rows.append(
            row
        )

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

        if (
            current_lr
            < previous_lr
        ):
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
                val_metrics[
                    "loss"
                ]
            )

            wait = 0

            torch.save(
                {
                    "model_state":
                        model.state_dict(),
                    "architecture":
                        "R50-ViT-B_16",
                    "n_classes": 1,
                    "image_size":
                        list(
                            image_size
                        ),
                    "seed":
                        args.seed,
                    "dataset":
                        cfg[
                            "dataset_name"
                        ],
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

        if (
            wait
            >= early_patience
        ):
            print(
                f"Early stopping after "
                f"{early_patience} epochs "
                f"without validation improvement."
            )
            break

    # --------------------------------------------------------
    # Save history
    # --------------------------------------------------------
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
                history_rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            history_rows
        )

    metadata = {
        "dataset":
            cfg["dataset_name"],
        "architecture":
            "R50-ViT-B_16",
        "seed":
            args.seed,
        "train_count":
            len(train_records),
        "val_count":
            len(val_records),
        "frozen_test_count":
            len(test_records),
        "image_size":
            list(image_size),
        "batch_size":
            batch_size,
        "epochs_requested":
            epochs,
        "epochs_completed":
            len(history_rows),
        "optimizer":
            "Adam",
        "learning_rate":
            learning_rate,
        "loss":
            "BCE + (1 - per-image soft Dice)",
        "dice_smooth":
            1e-6,
        "early_stopping_patience":
            early_patience,
        "reduce_lr_patience":
            int(
                cfg["training"][
                    "reduce_lr_patience"
                ]
            ),
        "parameters":
            int(n_params),
        "pretrained_npz":
            (
                str(
                    Path(
                        args.pretrained_npz
                    ).expanduser().resolve()
                )
                if args.pretrained_npz
                else None
            ),
        "pretrained_sha256":
            pretrained_sha256,
        "torch_version":
            torch.__version__,
        "cuda_available":
            torch.cuda.is_available(),
        "smoke":
            bool(
                args.smoke
            ),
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

    print(
        "=" * 72
    )

    print(
        "TRANSUNET TRAINING FINISHED"
    )

    print(
        "Best checkpoint:",
        checkpoint_path,
    )

    print(
        "=" * 72
    )


if __name__ == "__main__":
    main()
