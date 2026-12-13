from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from config import get_config
from networks.vision_transformer import SwinUnet

from revision_adapter.dataset_ultrasound_swin import (
    UltrasoundSwinDataset,
    load_frozen_manifest,
)


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--config", required=True)
    p.add_argument("--project_root", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--pretrained_pth", required=True)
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


def make_swin_config(pretrained_path):
    args = SimpleNamespace(
        cfg=str(
            REPO_ROOT
            / "configs"
            / "swin_tiny_patch4_window7_224_lite.yaml"
        ),
        opts=None,
        batch_size=None,
        zip=False,
        cache_mode="part",
        resume=None,
        accumulation_steps=None,
        use_checkpoint=False,
        amp_opt_level="",
        tag=None,
        eval=False,
        throughput=False,
    )

    config = get_config(args)

    config.defrost()

    config.DATA.IMG_SIZE = 224
    config.MODEL.NUM_CLASSES = 1
    config.MODEL.PRETRAIN_CKPT = str(pretrained_path)

    config.freeze()

    return config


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
        torch.sum(y_true, dim=(1, 2, 3))
        +
        torch.sum(y_prob, dim=(1, 2, 3))
    )

    return torch.mean(
        (
            2.0 * intersection
            + smooth
        )
        /
        (
            denom
            + smooth
        )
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

    return torch.mean(
        (inter + smooth)
        /
        (union + smooth)
    )


def dice_bce_loss(
    logits,
    y_true,
):
    bce = F.binary_cross_entropy_with_logits(
        logits,
        y_true,
        reduction="mean",
    )

    probs = torch.sigmoid(logits)

    dice = soft_dice(
        y_true,
        probs,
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

            probs = torch.sigmoid(logits)

            iou = soft_iou(
                masks,
                probs,
                smooth=1e-6,
            )

            if training:
                loss.backward()
                optimizer.step()

        bs = int(images.shape[0])

        totals["loss"] += float(
            loss.detach().cpu()
        ) * bs

        totals["bce"] += float(
            bce.detach().cpu()
        ) * bs

        totals["dice"] += float(
            dice.detach().cpu()
        ) * bs

        totals["iou"] += float(
            iou.detach().cpu()
        ) * bs

        total_n += bs

    return {
        k: v / total_n
        for k, v in totals.items()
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

    set_reproducibility(
        args.seed
    )

    root = Path(
        args.project_root
    ).expanduser().resolve()

    cfg_path = Path(
        args.config
    ).expanduser().resolve()

    out = Path(
        args.output_dir
    ).expanduser().resolve()

    pretrained = Path(
        args.pretrained_pth
    ).expanduser().resolve()

    if not pretrained.exists():
        raise FileNotFoundError(
            pretrained
        )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(cfg_path, "r") as f:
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
        train_records = train_records[:8]
        val_records = val_records[:4]

        batch_size = 2
        epochs = 1

    device = get_device()

    print("=" * 72)
    print("SWIN-UNET REVISION TRAINING")
    print("=" * 72)

    print("Dataset:", cfg["dataset_name"])
    print("Architecture:", "Swin-Unet / Swin-T")
    print("Seed:", args.seed)
    print("Device:", device)
    print("Train:", len(train_records))
    print("Val:", len(val_records))
    print("Frozen test:", len(test_records))
    print("Common preprocessing:", "(256, 256)")
    print("Model input:", "(224, 224)")
    print("Batch size:", batch_size)
    print("Epochs:", epochs)

    train_ds = UltrasoundSwinDataset(
        train_records,
        preprocessing_size=(256, 256),
        model_size=(224, 224),
        training=True,
        augmentation=cfg["augmentation"],
        seed=args.seed,
    )

    val_ds = UltrasoundSwinDataset(
        val_records,
        preprocessing_size=(256, 256),
        model_size=(224, 224),
        training=False,
        augmentation=cfg["augmentation"],
        seed=args.seed,
    )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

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

    swin_config = make_swin_config(
        pretrained
    )

    model = SwinUnet(
        swin_config,
        img_size=224,
        num_classes=1,
    )

    print(
        "Loading pretrained weights:",
        pretrained
    )

    model.load_from(
        swin_config
    )

    print(
        "Pretrained initialization: LOADED"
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
        f"{n_params:,}"
    )

    learning_rate = float(
        cfg["training"]["learning_rate"]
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

    best_val_loss = float("inf")
    wait = 0
    history_rows = []

    checkpoint_path = (
        out / "best.pt"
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
            "learning_rate": current_lr,
            "train_loss": train_metrics["loss"],
            "train_bce": train_metrics["bce"],
            "train_dice": train_metrics["dice"],
            "train_iou": train_metrics["iou"],
            "val_loss": val_metrics["loss"],
            "val_bce": val_metrics["bce"],
            "val_dice": val_metrics["dice"],
            "val_iou": val_metrics["iou"],
        }

        history_rows.append(row)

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
                        "Swin-Unet",
                    "backbone":
                        "swin_tiny_patch4_window7_224",
                    "model_input_size":
                        [224, 224],
                    "evaluation_size":
                        [256, 256],
                    "seed":
                        args.seed,
                    "dataset":
                        cfg["dataset_name"],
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
                "epochs without improvement."
            )
            break

    history_path = (
        out / "training_history.csv"
    )

    with open(
        history_path,
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                history_rows[0].keys()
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
            "Swin-Unet",
        "backbone":
            "swin_tiny_patch4_window7_224",
        "seed":
            args.seed,
        "train_count":
            len(train_records),
        "val_count":
            len(val_records),
        "frozen_test_count":
            len(test_records),
        "common_preprocessing_size":
            [256, 256],
        "model_input_size":
            [224, 224],
        "evaluation_probability_size":
            [256, 256],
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
        "parameters":
            int(n_params),
        "pretrained_pth":
            str(pretrained),
        "pretrained_sha256":
            sha256_file(pretrained),
        "torch_version":
            torch.__version__,
        "device":
            str(device),
        "smoke":
            bool(args.smoke),
    }

    with open(
        out / "run_metadata.json",
        "w",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )

    print("=" * 72)
    print("SWIN-UNET TRAINING FINISHED")
    print("Best checkpoint:", checkpoint_path)
    print("=" * 72)


if __name__ == "__main__":
    main()
