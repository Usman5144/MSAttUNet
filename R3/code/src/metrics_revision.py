from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist


EPS = 1e-8


def binarize(prob: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (prob >= threshold).astype(np.uint8)


def segmentation_metrics(gt: np.ndarray, pred: np.ndarray) -> dict:
    """
    Per-image binary segmentation metrics.

    Empty-mask convention:
      GT empty + prediction empty:
          Dice = 1, IoU = 1
      GT empty + prediction non-empty:
          Dice = 0, IoU = 0
      GT non-empty + prediction empty:
          Dice = 0, IoU = 0

    Precision/recall/F1 are primarily intended for lesion-positive
    cases. Undefined denominators are returned as NaN.
    """
    gt = (gt > 0).astype(np.uint8)
    pred = (pred > 0).astype(np.uint8)

    gt_positive = bool(gt.any())
    pred_positive = bool(pred.any())

    tp = int(np.logical_and(gt == 1, pred == 1).sum())
    fp = int(np.logical_and(gt == 0, pred == 1).sum())
    fn = int(np.logical_and(gt == 1, pred == 0).sum())
    tn = int(np.logical_and(gt == 0, pred == 0).sum())

    if not gt_positive and not pred_positive:
        dice = 1.0
        iou = 1.0

    elif not gt_positive or not pred_positive:
        dice = 0.0
        iou = 0.0

    else:
        dice = (2.0 * tp) / (2.0 * tp + fp + fn + EPS)
        iou = tp / (tp + fp + fn + EPS)

    precision = (
        tp / (tp + fp + EPS)
        if (tp + fp) > 0
        else np.nan
    )

    recall = (
        tp / (tp + fn + EPS)
        if (tp + fn) > 0
        else np.nan
    )

    if np.isfinite(precision) and np.isfinite(recall):
        if precision + recall > 0:
            f1 = (
                2.0 * precision * recall /
                (precision + recall + EPS)
            )
        else:
            f1 = 0.0
    else:
        f1 = np.nan

    specificity = (
        tn / (tn + fp + EPS)
        if (tn + fp) > 0
        else np.nan
    )

    accuracy = (
        (tp + tn) /
        (tp + tn + fp + fn + EPS)
    )

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision) if np.isfinite(precision) else np.nan,
        "recall": float(recall) if np.isfinite(recall) else np.nan,
        "f1": float(f1) if np.isfinite(f1) else np.nan,
        "specificity": float(specificity) if np.isfinite(specificity) else np.nan,
        "accuracy": float(accuracy),
        "gt_positive": gt_positive,
        "pred_positive": pred_positive,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _surface_points(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)

    eroded = ndimage.binary_erosion(
        mask,
        border_value=0
    )

    surface = np.logical_xor(
        mask,
        eroded
    )

    return np.argwhere(surface)


def boundary_metrics(
    gt: np.ndarray,
    pred: np.ndarray,
    percentile: int = 95,
) -> dict:
    """
    Boundary metrics for lesion-positive GT cases.

    GT empty:
        HD95/ASD = NaN because there is no lesion boundary.

    GT positive + prediction empty:
        assign image-diagonal penalty.

    GT positive + prediction positive:
        calculate symmetric surface distances.
    """
    gt = (gt > 0).astype(np.uint8)
    pred = (pred > 0).astype(np.uint8)

    h, w = gt.shape[:2]

    if not gt.any():
        return {
            f"hd{percentile}": np.nan,
            "asd": np.nan,
        }

    if not pred.any():
        penalty = float(
            np.sqrt(h * h + w * w)
        )

        return {
            f"hd{percentile}": penalty,
            "asd": penalty,
        }

    gt_pts = _surface_points(gt)
    pred_pts = _surface_points(pred)

    if len(gt_pts) == 0 or len(pred_pts) == 0:
        penalty = float(
            np.sqrt(h * h + w * w)
        )

        return {
            f"hd{percentile}": penalty,
            "asd": penalty,
        }

    distances = cdist(
        gt_pts,
        pred_pts
    )

    d_gt_to_pred = distances.min(axis=1)
    d_pred_to_gt = distances.min(axis=0)

    symmetric = np.concatenate([
        d_gt_to_pred,
        d_pred_to_gt,
    ])

    return {
        f"hd{percentile}": float(
            np.percentile(
                symmetric,
                percentile
            )
        ),
        "asd": float(
            symmetric.mean()
        ),
    }
