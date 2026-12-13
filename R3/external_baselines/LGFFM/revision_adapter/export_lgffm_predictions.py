from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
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
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sam2_checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--batch_size", type=int, default=1)

    return p.parse_args()


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")

    return torch.device("cpu")


def build_lgffm(
    sam2_checkpoint,
    device,
):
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
        checkpoint_path=str(
            sam2_checkpoint
        ),
        num_classes=1,
    )

    return model.to(device)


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

    return (
        images - mean
    ) / std


def main():
    args = parse_args()

    os.chdir(REPO_ROOT)

    root = Path(
        args.project_root
    ).expanduser().resolve()

    config_path = Path(
        args.config
    ).expanduser().resolve()

    checkpoint_path = Path(
        args.checkpoint
    ).expanduser().resolve()

    sam2_checkpoint = Path(
        args.sam2_checkpoint
    ).expanduser().resolve()

    output_path = Path(
        args.output
    ).expanduser().resolve()

    output_path.parent.mkdir(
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

    records = manifest["test"]

    device = get_device()

    dataset = UltrasoundDataset(
        records,
        image_size=(256, 256),
        training=False,
        augmentation=cfg["augmentation"],
        seed=0,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    print(
        "Building LGFFM from official "
        "SAM2 Hiera-Large..."
    )

    model = build_lgffm(
        sam2_checkpoint,
        device,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )

    model.eval()

    print("=" * 72)
    print("LGFFM PREDICTION EXPORT")
    print("=" * 72)

    print(
        "Dataset:",
        cfg["dataset_name"],
    )

    print(
        "Checkpoint:",
        checkpoint_path,
    )

    print(
        "Test samples:",
        len(records),
    )

    print(
        "Input/output:",
        "(256, 256)",
    )

    print(
        "Device:",
        device,
    )

    probabilities = []

    processed = 0

    with torch.no_grad():
        for batch in loader:
            images = batch[
                "image"
            ].to(
                device,
                non_blocking=True,
            )

            images = normalize_lgffm(
                images
            )

            logits = model(
                images
            )

            if tuple(
                logits.shape[-2:]
            ) != (
                256,
                256,
            ):
                raise RuntimeError(
                    "Unexpected LGFFM output "
                    f"shape: {tuple(logits.shape)}"
                )

            probs = torch.sigmoid(
                logits
            )

            probs = (
                probs[:, 0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            probabilities.append(
                probs
            )

            processed += (
                probs.shape[0]
            )

            print(
                f"Processed "
                f"{processed}/"
                f"{len(records)}",
                flush=True,
            )

    probabilities = np.concatenate(
        probabilities,
        axis=0,
    )

    expected_shape = (
        len(records),
        256,
        256,
    )

    if probabilities.shape != expected_shape:
        raise RuntimeError(
            f"Expected {expected_shape}; "
            f"got {probabilities.shape}"
        )

    if not np.isfinite(
        probabilities
    ).all():
        raise RuntimeError(
            "Non-finite probabilities detected."
        )

    sample_ids = np.asarray(
        [
            Path(rec["image"]).name
            for rec in records
        ],
        dtype=str,
    )

    image_paths = np.asarray(
        [
            str(rec["image"])
            for rec in records
        ],
        dtype=str,
    )

    mask_paths = np.asarray(
        [
            str(rec["mask"])
            for rec in records
        ],
        dtype=str,
    )

    np.savez_compressed(
        output_path,
        probabilities=probabilities,
        image_paths=image_paths,
        mask_paths=mask_paths,
        sample_ids=sample_ids,
        dataset=np.asarray(
            cfg["dataset_name"]
        ),
        image_size=np.asarray(
            [256, 256]
        ),
    )

    print()
    print("EXPORT SUCCESSFUL")
    print(
        "Shape:",
        probabilities.shape,
    )

    print(
        "Probability range:",
        float(
            probabilities.min()
        ),
        "to",
        float(
            probabilities.max()
        ),
    )

    print(
        "Saved:",
        output_path,
    )


if __name__ == "__main__":
    main()
