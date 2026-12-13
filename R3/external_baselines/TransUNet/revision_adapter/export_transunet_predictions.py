from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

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
        "--checkpoint",
        required=True,
    )

    p.add_argument(
        "--output",
        required=True,
    )

    p.add_argument(
        "--batch_size",
        type=int,
        default=8,
    )

    return p.parse_args()


def main():
    args = parse_args()

    project_root = Path(
        args.project_root
    ).expanduser().resolve()

    config_path = Path(
        args.config
    ).expanduser().resolve()

    checkpoint_path = Path(
        args.checkpoint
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
        cfg = yaml.safe_load(
            f
        )

    manifest = load_frozen_manifest(
        project_root
        / cfg["data"]["manifest"],
        project_root,
    )

    records = manifest[
        "test"
    ]

    image_size = tuple(
        int(x)
        for x in cfg[
            "data"
        ]["image_size"]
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

    test_ds = UltrasoundDataset(
        records,
        image_size=image_size,
        training=False,
        augmentation=cfg[
            "augmentation"
        ],
        seed=0,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    vit_config = copy.deepcopy(
        CONFIGS_ViT_seg[
            "R50-ViT-B_16"
        ]
    )

    vit_config.n_classes = 1
    vit_config.n_skip = 3

    vit_config.patches.grid = (
        int(
            image_size[0]
            / 16
        ),
        int(
            image_size[1]
            / 16
        ),
    )

    model = ViT_seg(
        vit_config,
        img_size=image_size[0],
        num_classes=1,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    model.load_state_dict(
        checkpoint[
            "model_state"
        ],
        strict=True,
    )

    model = model.to(
        device
    )

    model.eval()

    print(
        "=" * 72
    )

    print(
        "TRANSUNET PREDICTION EXPORT"
    )

    print(
        "=" * 72
    )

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
        "Device:",
        device,
    )

    probabilities = []

    processed = 0

    with torch.no_grad():
        for batch in test_loader:
            images = batch[
                "image"
            ].to(
                device,
                non_blocking=True,
            )

            logits = model(
                images
            )

            probs = torch.sigmoid(
                logits
            )

            if (
                probs.shape[-2:]
                != image_size
            ):
                raise RuntimeError(
                    "TransUNet output size "
                    f"{tuple(probs.shape[-2:])} "
                    f"does not match expected "
                    f"{image_size}"
                )

            probs = (
                probs[:, 0]
                .detach()
                .cpu()
                .numpy()
                .astype(
                    np.float32
                )
            )

            probabilities.append(
                probs
            )

            processed += (
                probs.shape[
                    0
                ]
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

    if (
        probabilities.shape
        != (
            len(records),
            image_size[0],
            image_size[1],
        )
    ):
        raise RuntimeError(
            f"Unexpected prediction shape: "
            f"{probabilities.shape}"
        )

    sample_ids = np.asarray(
        [
            Path(
                rec["image"]
            ).name
            for rec in records
        ],
        dtype=str,
    )

    image_paths = np.asarray(
        [
            str(
                rec["image"]
            )
            for rec in records
        ],
        dtype=str,
    )

    mask_paths = np.asarray(
        [
            str(
                rec["mask"]
            )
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
            image_size
        ),
    )

    print(
        "\nEXPORT SUCCESSFUL"
    )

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
