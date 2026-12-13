from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from .utils.config import load_config
from .data.manifest import load_manifest
from .data.dataset import load_image, load_mask
from .losses import make_loss, dice_coef, iou_metric
from .models.adaptive_msattunet import AdaptiveScaleFusion
from .metrics_revision import (
    binarize,
    segmentation_metrics,
    boundary_metrics,
)


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--config",
        required=True
    )

    p.add_argument(
        "--model_path",
        required=True
    )

    p.add_argument(
        "--project_root",
        required=True
    )

    p.add_argument(
        "--out_dir",
        required=True
    )

    return p.parse_args()


def mean_or_nan(series):
    arr = np.asarray(
        series,
        dtype=np.float64
    )

    if np.all(np.isnan(arr)):
        return np.nan

    return float(
        np.nanmean(arr)
    )


def summarise(df, name):
    numeric_metrics = [
        "dice",
        "iou",
        "precision",
        "recall",
        "f1",
        "specificity",
        "accuracy",
        "hd95",
        "asd",
    ]

    result = {
        "subset": name,
        "n": int(len(df)),
    }

    for metric in numeric_metrics:
        if metric in df.columns:
            result[metric] = mean_or_nan(
                df[metric]
            )

    return result


def main():
    args = parse_args()

    root = Path(
        args.project_root
    ).expanduser().resolve()

    cfg = load_config(
        args.config
    )

    manifest = load_manifest(
        root / cfg["data"]["manifest"],
        root,
    )

    records = manifest["test"]

    image_size = tuple(
        cfg["data"]["image_size"]
    )

    channels = int(
        cfg["data"]["channels"]
    )

    threshold = float(
        cfg["metrics"]["threshold"]
    )

    percentile = int(
        cfg["metrics"].get(
            "hausdorff_percentile",
            95
        )
    )

    model_path = Path(
        args.model_path
    ).expanduser().resolve()

    print("=" * 70)
    print("REVISION EVALUATION")
    print("=" * 70)
    print("Dataset:", cfg["dataset_name"])
    print("Model:", model_path)
    print("Test samples:", len(records))
    print("Threshold:", threshold)

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "dice_coef": dice_coef,
            "iou_metric": iou_metric,
            "_loss": make_loss(
                cfg["loss"]
            ),
        },
        compile=False,
    )

    rows = []

    for idx, rec in enumerate(records, start=1):
        img = load_image(
            tf.constant(rec["image"]),
            image_size,
            channels,
        ).numpy()

        gt = load_mask(
            tf.constant(rec["mask"]),
            image_size,
        ).numpy().squeeze()

        gt = (
            gt > 0.5
        ).astype(np.uint8)

        pred_prob = model(
            np.expand_dims(
                img,
                axis=0
            ),
            training=False,
        ).numpy()[0, ..., 0]

        pred = binarize(
            pred_prob,
            threshold
        )

        row = {
            "index": idx,
            "image": rec["image"],
            "mask": rec["mask"],
        }

        # Preserve useful manifest metadata.
        for field in [
            "class",
            "case_id",
            "filename",
            "label",
        ]:
            if field in rec:
                row[field] = rec[field]

        row.update(
            segmentation_metrics(
                gt,
                pred,
            )
        )

        row.update(
            boundary_metrics(
                gt,
                pred,
                percentile=percentile,
            )
        )

        row["gt_pixels"] = int(
            gt.sum()
        )

        row["pred_pixels"] = int(
            pred.sum()
        )

        rows.append(row)

        if idx % 25 == 0 or idx == len(records):
            print(
                f"Processed {idx}/{len(records)}",
                flush=True
            )

    df = pd.DataFrame(rows)

    out = Path(
        args.out_dir
    ).expanduser().resolve()

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        out / "per_image_metrics.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Primary lesion-positive segmentation summary
    # --------------------------------------------------------
    positive_df = df[
        df["gt_positive"] == True
    ].copy()

    # --------------------------------------------------------
    # Empty-GT / normal subset
    # --------------------------------------------------------
    negative_df = df[
        df["gt_positive"] == False
    ].copy()

    summaries = [
        summarise(
            df,
            "all_cases"
        ),
        summarise(
            positive_df,
            "lesion_positive"
        ),
    ]

    summary_df = pd.DataFrame(
        summaries
    )

    summary_df.to_csv(
        out / "summary_metrics.csv",
        index=False,
    )

    correct_empty = int(
        (
            (df["gt_positive"] == False) &
            (df["pred_positive"] == False)
        ).sum()
    )

    false_positive_empty_gt = int(
        (
            (df["gt_positive"] == False) &
            (df["pred_positive"] == True)
        ).sum()
    )

    missed_lesions = int(
        (
            (df["gt_positive"] == True) &
            (df["pred_positive"] == False)
        ).sum()
    )

    audit = {
        "dataset": cfg["dataset_name"],
        "test_count": int(len(df)),
        "lesion_positive_count": int(
            len(positive_df)
        ),
        "empty_gt_count": int(
            len(negative_df)
        ),
        "correct_empty_predictions": correct_empty,
        "false_positive_empty_gt": false_positive_empty_gt,
        "missed_lesion_empty_predictions": missed_lesions,
        "threshold": threshold,
        "boundary_policy": {
            "gt_empty": "excluded_from_HD95_ASD",
            "gt_positive_pred_empty": "image_diagonal_penalty",
        },
        "empty_mask_overlap_policy": {
            "gt_empty_pred_empty": {
                "dice": 1.0,
                "iou": 1.0,
            },
            "one_empty_one_nonempty": {
                "dice": 0.0,
                "iou": 0.0,
            },
        },
    }

    with open(
        out / "evaluation_audit.json",
        "w",
    ) as f:
        json.dump(
            audit,
            f,
            indent=2
        )

    print("\nSUMMARY")
    print(
        summary_df.to_string(
            index=False
        )
    )

    print("\nEMPTY-MASK AUDIT")
    print(
        json.dumps(
            audit,
            indent=2
        )
    )

    print(
        "\nSaved to:",
        out
    )


if __name__ == "__main__":
    main()
