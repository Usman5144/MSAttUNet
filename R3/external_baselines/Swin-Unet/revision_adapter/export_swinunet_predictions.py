from __future__ import annotations

import argparse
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
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--batch_size", type=int, default=8)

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


def make_config():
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

    config.freeze()

    return config


def main():
    args = parse_args()

    root = Path(
        args.project_root
    ).expanduser().resolve()

    cfg_path = Path(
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

    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    manifest = load_frozen_manifest(
        root / cfg["data"]["manifest"],
        root,
    )

    records = manifest["test"]

    device = get_device()

    test_ds = UltrasoundSwinDataset(
        records,
        preprocessing_size=(256, 256),
        model_size=(224, 224),
        training=False,
        augmentation=cfg["augmentation"],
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

    swin_config = make_config()

    model = SwinUnet(
        swin_config,
        img_size=224,
        num_classes=1,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    print("=" * 72)
    print("SWIN-UNET PREDICTION EXPORT")
    print("=" * 72)

    print("Dataset:", cfg["dataset_name"])
    print("Checkpoint:", checkpoint_path)
    print("Test samples:", len(records))
    print("Model input:", "(224, 224)")
    print("Evaluation output:", "(256, 256)")
    print("Device:", device)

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

            logits = model(images)

            probs = torch.sigmoid(
                logits
            )

            if tuple(probs.shape[-2:]) != (
                224,
                224,
            ):
                raise RuntimeError(
                    f"Unexpected model output: "
                    f"{tuple(probs.shape)}"
                )

            # ------------------------------------------------
            # Architecture-native 224 probability map
            # -> common 256 evaluation grid
            # ------------------------------------------------
            probs = F.interpolate(
                probs,
                size=(256, 256),
                mode="bilinear",
                align_corners=False,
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

            processed += probs.shape[0]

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
            f"received {probabilities.shape}"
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
        model_input_size=np.asarray(
            [224, 224]
        ),
    )

    print("\nEXPORT SUCCESSFUL")
    print(
        "Shape:",
        probabilities.shape,
    )
    print(
        "Probability range:",
        float(probabilities.min()),
        "to",
        float(probabilities.max()),
    )
    print(
        "Saved:",
        output_path,
    )


if __name__ == "__main__":
    main()
