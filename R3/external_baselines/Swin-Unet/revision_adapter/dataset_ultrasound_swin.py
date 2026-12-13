from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


def load_frozen_manifest(
    manifest_path: str | Path,
    project_root: str | Path,
):
    manifest_path = Path(manifest_path).expanduser().resolve()
    project_root = Path(project_root).expanduser().resolve()

    with open(manifest_path, "r") as f:
        raw = json.load(f)

    out = {}

    for split in ["train", "val", "test"]:
        out[split] = []

        for rec in raw[split]:
            item = dict(rec)

            image_path = Path(str(item["image"])).expanduser()
            mask_path = Path(str(item["mask"])).expanduser()

            if not image_path.is_absolute():
                image_path = project_root / image_path

            if not mask_path.is_absolute():
                mask_path = project_root / mask_path

            item["image_abs"] = str(image_path.resolve())
            item["mask_abs"] = str(mask_path.resolve())

            out[split].append(item)

    return out


def _load_rgb_256(path, size=(256, 256)):
    with Image.open(path) as img:
        img = img.convert("RGB")
        arr = np.asarray(img, dtype=np.uint8).copy()

    x = torch.from_numpy(arr)
    x = x.permute(2, 0, 1).float().unsqueeze(0)

    x = F.interpolate(
        x,
        size=size,
        mode="bilinear",
        align_corners=False,
    )

    return x.squeeze(0) / 255.0


def _load_mask_256(path, size=(256, 256)):
    with Image.open(path) as img:
        img = img.convert("L")
        arr = np.asarray(img, dtype=np.uint8).copy()

    x = torch.from_numpy(arr)
    x = x.float().unsqueeze(0).unsqueeze(0)

    x = F.interpolate(
        x,
        size=size,
        mode="nearest",
    )

    x = x.squeeze(0)

    return (x > 127.0).float()


class UltrasoundSwinDataset(Dataset):
    def __init__(
        self,
        records,
        preprocessing_size=(256, 256),
        model_size=(224, 224),
        training=False,
        augmentation=None,
        seed=42,
    ):
        self.records = list(records)
        self.preprocessing_size = tuple(preprocessing_size)
        self.model_size = tuple(model_size)
        self.training = bool(training)
        self.augmentation = augmentation or {}
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.records)

    def _augment(self, image, mask):
        cfg = self.augmentation

        if cfg.get("flip_left_right", False):
            if self.rng.random() > 0.5:
                image = torch.flip(image, dims=[2])
                mask = torch.flip(mask, dims=[2])

        if cfg.get("flip_up_down", False):
            if self.rng.random() > 0.5:
                image = torch.flip(image, dims=[1])
                mask = torch.flip(mask, dims=[1])

        if cfg.get("rotate_90", False):
            k = int(self.rng.integers(0, 4))

            image = torch.rot90(
                image,
                k=k,
                dims=[1, 2],
            )

            mask = torch.rot90(
                mask,
                k=k,
                dims=[1, 2],
            )

        brightness_delta = float(
            cfg.get("brightness_delta", 0.0)
        )

        if brightness_delta > 0:
            delta = float(
                self.rng.uniform(
                    -brightness_delta,
                    brightness_delta,
                )
            )

            image = image + delta

        contrast_lower = cfg.get(
            "contrast_lower",
            None,
        )

        contrast_upper = cfg.get(
            "contrast_upper",
            None,
        )

        if (
            contrast_lower is not None
            and contrast_upper is not None
        ):
            factor = float(
                self.rng.uniform(
                    float(contrast_lower),
                    float(contrast_upper),
                )
            )

            channel_mean = image.mean(
                dim=(1, 2),
                keepdim=True,
            )

            image = (
                (image - channel_mean)
                * factor
                + channel_mean
            )

        noise_std = float(
            cfg.get("gaussian_noise_std", 0.0)
        )

        if noise_std > 0:
            noise = self.rng.normal(
                loc=0.0,
                scale=noise_std,
                size=tuple(image.shape),
            ).astype(np.float32)

            image = image + torch.from_numpy(noise)

            image = torch.clamp(
                image,
                0.0,
                1.0,
            )

        return image, mask

    def __getitem__(self, index):
        rec = self.records[index]

        image = _load_rgb_256(
            rec["image_abs"],
            self.preprocessing_size,
        )

        mask = _load_mask_256(
            rec["mask_abs"],
            self.preprocessing_size,
        )

        if (
            self.training
            and self.augmentation.get("enable", False)
        ):
            image, mask = self._augment(
                image,
                mask,
            )

        # ----------------------------------------------------
        # Architecture-specific resize: 256 -> 224
        # ----------------------------------------------------
        image = F.interpolate(
            image.unsqueeze(0),
            size=self.model_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        mask = F.interpolate(
            mask.unsqueeze(0),
            size=self.model_size,
            mode="nearest",
        ).squeeze(0)

        return {
            "image": image,
            "mask": mask,
            "sample_id": Path(rec["image"]).name,
            "image_path": str(rec["image"]),
            "mask_path": str(rec["mask"]),
        }
