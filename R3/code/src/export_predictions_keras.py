from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from .utils.config import load_config
from .data.manifest import load_manifest
from .data.dataset import load_image
from .models.adaptive_msattunet import AdaptiveScaleFusion


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--config", required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--project_root", required=True)
    p.add_argument("--output", required=True)

    return p.parse_args()


def main():
    args = parse_args()

    root = Path(
        args.project_root
    ).expanduser().resolve()

    cfg = load_config(args.config)

    manifest = load_manifest(
        root / cfg["data"]["manifest"],
        root
    )

    records = manifest["test"]

    image_size = tuple(
        cfg["data"]["image_size"]
    )

    channels = int(
        cfg["data"]["channels"]
    )

    model_path = Path(
        args.model_path
    ).expanduser().resolve()

    output = Path(
        args.output
    ).expanduser().resolve()

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("KERAS PREDICTION EXPORT")
    print("=" * 70)
    print("Dataset:", cfg["dataset_name"])
    print("Model:", model_path)
    print("Test samples:", len(records))
    print("Output:", output)

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    predictions = []
    image_paths = []
    mask_paths = []
    sample_ids = []

    for idx, rec in enumerate(records, start=1):

        img = load_image(
            tf.constant(rec["image"]),
            image_size,
            channels,
        ).numpy()

        prob = model(
            np.expand_dims(img, axis=0),
            training=False,
        ).numpy()[0, ..., 0]

        predictions.append(
            prob.astype(np.float32)
        )

        image_paths.append(
            rec["image"]
        )

        mask_paths.append(
            rec["mask"]
        )

        # Cross-platform stable identifier.
        # Does not depend on Mac/Linux absolute root paths.
        sample_ids.append(
            Path(rec["image"]).name
        )

        if idx % 25 == 0 or idx == len(records):
            print(
                f"Processed {idx}/{len(records)}",
                flush=True
            )

    predictions = np.stack(
        predictions,
        axis=0
    )

    np.savez_compressed(
        output,
        probabilities=predictions,
        image_paths=np.asarray(
            image_paths,
            dtype=str
        ),
        mask_paths=np.asarray(
            mask_paths,
            dtype=str
        ),
        sample_ids=np.asarray(
            sample_ids,
            dtype=str
        ),
        dataset=np.asarray(
            cfg["dataset_name"]
        ),
        image_size=np.asarray(
            image_size
        ),
    )

    print("\nEXPORT SUCCESSFUL")
    print("Shape:", predictions.shape)
    print(
        "Probability range:",
        float(predictions.min()),
        "to",
        float(predictions.max())
    )
    print("Saved:", output)


if __name__ == "__main__":
    main()
