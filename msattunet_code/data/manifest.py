from __future__ import annotations

import json
from pathlib import Path


def load_manifest(manifest_path: str | Path, project_root: str | Path):
    """
    Load a frozen portable train/val/test manifest.

    All image and mask paths in the manifest are interpreted
    relative to project_root.
    """
    manifest_path = Path(manifest_path).expanduser().resolve()
    project_root = Path(project_root).expanduser().resolve()

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    required = {"train", "val", "test"}

    missing = required - set(manifest.keys())
    if missing:
        raise ValueError(
            f"Manifest {manifest_path} missing keys: {sorted(missing)}"
        )

    resolved = {
        "protocol": manifest.get("protocol", {})
    }

    for split in ["train", "val", "test"]:
        records = []

        for record in manifest[split]:
            r = dict(record)

            image = project_root / r["image"]
            mask = project_root / r["mask"]

            image = image.resolve()
            mask = mask.resolve()

            if not image.exists():
                raise FileNotFoundError(
                    f"Missing image from {split}: {image}"
                )

            if not mask.exists():
                raise FileNotFoundError(
                    f"Missing mask from {split}: {mask}"
                )

            r["image"] = str(image)
            r["mask"] = str(mask)
            records.append(r)

        resolved[split] = records

    return resolved


def split_paths(manifest: dict, split: str):
    records = manifest[split]

    images = [r["image"] for r in records]
    masks = [r["mask"] for r in records]

    return images, masks
