from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from .utils.config import load_config
from .data.manifest import load_manifest
from .data.dataset import load_mask
from .metrics_revision import (
    binarize,
    segmentation_metrics,
    boundary_metrics,
)


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--config",
        required=True,
    )

    p.add_argument(
        "--predictions",
        required=True,
    )

    p.add_argument(
        "--project_root",
        required=True,
    )

    p.add_argument(
        "--out_dir",
        required=True,
    )

    return p.parse_args()


def mean_or_nan(values):
    arr = np.asarray(
        values,
        dtype=np.float64,
    )

    if len(arr) == 0 or np.all(np.isnan(arr)):
        return np.nan

    return float(
        np.nanmean(arr)
    )


def summarise(df, subset_name):
    metrics = [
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
        "subset": subset_name,
        "n": int(len(df)),
    }

    for metric in metrics:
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

    pred_path = Path(
        args.predictions
    ).expanduser().resolve()

    out_dir = Path(
        args.out_dir
    ).expanduser().resolve()

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Frozen test manifest
    # --------------------------------------------------------
    manifest = load_manifest(
        root / cfg["data"]["manifest"],
        root,
    )

    records = manifest["test"]

    image_size = tuple(
        cfg["data"]["image_size"]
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

    # --------------------------------------------------------
    # Prediction file
    # --------------------------------------------------------
    data = np.load(
        pred_path,
        allow_pickle=False,
    )

    if "probabilities" not in data:
        raise ValueError(
            "Prediction file must contain key: probabilities"
        )

    probabilities = np.asarray(
        data["probabilities"],
        dtype=np.float32,
    )

    # Accept [N,H,W,1] or [N,H,W].
    if (
        probabilities.ndim == 4
        and probabilities.shape[-1] == 1
    ):
        probabilities = probabilities[..., 0]

    # --------------------------------------------------------
    # Verify test-sample identity AND order
    # --------------------------------------------------------
    if "sample_ids" not in data:
        raise ValueError(
            "Prediction file is missing sample_ids. "
            "Regenerate/export predictions using the frozen protocol."
        )

    received_ids = [
        str(x)
        for x in data["sample_ids"]
    ]

    expected_ids = [
        Path(rec["image"]).name
        for rec in records
    ]

    if len(received_ids) != len(expected_ids):
        raise ValueError(
            "sample_ids count does not match frozen test manifest."
        )

    if received_ids != expected_ids:
        mismatches = [
            (i, exp, got)
            for i, (exp, got) in enumerate(
                zip(expected_ids, received_ids)
            )
            if exp != got
        ]

        first = mismatches[:5]

        raise ValueError(
            "Prediction order does not match the frozen test manifest.\n"
            f"First mismatches: {first}"
        )

    print("Sample identity/order: VERIFIED")

    expected_shape = (
        len(records),
        image_size[0],
        image_size[1],
    )

    if probabilities.shape != expected_shape:
        raise ValueError(
            "\nPrediction shape mismatch.\n"
            f"Expected: {expected_shape}\n"
            f"Received: {probabilities.shape}\n"
        )

    if not np.all(
        np.isfinite(probabilities)
    ):
        raise ValueError(
            "Predictions contain NaN or Inf."
        )

    if (
        probabilities.min() < 0.0
        or probabilities.max() > 1.0
    ):
        raise ValueError(
            "Predictions must be probabilities in [0,1]."
        )

    print("=" * 70)
    print("FRAMEWORK-INDEPENDENT SCORING")
    print("=" * 70)
    print("Dataset:", cfg["dataset_name"])
    print("Prediction file:", pred_path)
    print("Test samples:", len(records))
    print("Prediction shape:", probabilities.shape)
    print("Threshold:", threshold)
    print(
        "Probability range:",
        float(probabilities.min()),
        "to",
        float(probabilities.max()),
    )

    # --------------------------------------------------------
    # Score every image in frozen manifest order
    # --------------------------------------------------------
    rows = []

    for idx, rec in enumerate(
        records,
        start=1,
    ):
        gt = load_mask(
            tf.constant(rec["mask"]),
            image_size,
        ).numpy().squeeze()

        gt = (
            gt > 0.5
        ).astype(np.uint8)

        prob = probabilities[
            idx - 1
        ]

        pred = binarize(
            prob,
            threshold,
        )

        row = {
            "index": idx,
            "image": rec["image"],
            "mask": rec["mask"],
        }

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

        row["mean_probability"] = float(
            prob.mean()
        )

        rows.append(row)

        if (
            idx % 25 == 0
            or idx == len(records)
        ):
            print(
                f"Processed {idx}/{len(records)}",
                flush=True,
            )

    df = pd.DataFrame(
        rows
    )

    df.to_csv(
        out_dir / "per_image_metrics.csv",
        index=False,
    )

    positive_df = df[
        df["gt_positive"] == True
    ].copy()

    negative_df = df[
        df["gt_positive"] == False
    ].copy()

    summary_df = pd.DataFrame([
        summarise(
            df,
            "all_cases",
        ),
        summarise(
            positive_df,
            "lesion_positive",
        ),
    ])

    summary_df.to_csv(
        out_dir / "summary_metrics.csv",
        index=False,
    )

    correct_empty = int(
        (
            (df["gt_positive"] == False)
            & (df["pred_positive"] == False)
        ).sum()
    )

    false_positive_empty_gt = int(
        (
            (df["gt_positive"] == False)
            & (df["pred_positive"] == True)
        ).sum()
    )

    missed_lesions = int(
        (
            (df["gt_positive"] == True)
            & (df["pred_positive"] == False)
        ).sum()
    )

    audit = {
        "dataset": cfg["dataset_name"],
        "prediction_file": str(pred_path),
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
        "prediction_shape": list(
            probabilities.shape
        ),
        "probability_min": float(
            probabilities.min()
        ),
        "probability_max": float(
            probabilities.max()
        ),
        "boundary_policy": {
            "gt_empty":
                "excluded_from_HD95_ASD",
            "gt_positive_pred_empty":
                "image_diagonal_penalty",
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
        out_dir / "evaluation_audit.json",
        "w",
    ) as f:
        json.dump(
            audit,
            f,
            indent=2,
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
            indent=2,
        )
    )

    print("\nSCORING SUCCESSFUL")
    print("Saved to:", out_dir)


if __name__ == "__main__":
    main()
