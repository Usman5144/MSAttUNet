from __future__ import annotations
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def binarize(prob: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (prob > threshold).astype(np.uint8)


def pixel_metrics(gt: np.ndarray, pred: np.ndarray) -> dict:
    gt = gt.astype(np.uint8)
    pred = pred.astype(np.uint8)
    tp = np.logical_and(gt == 1, pred == 1).sum()
    fp = np.logical_and(gt == 0, pred == 1).sum()
    fn = np.logical_and(gt == 1, pred == 0).sum()
    tn = np.logical_and(gt == 0, pred == 0).sum()
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)
    f1 = (2 * precision * recall) / (precision + recall + 1e-8)
    return dict(dice=float(dice), iou=float(iou), precision=float(precision), recall=float(recall), specificity=float(specificity), f1=float(f1))


def _surface_points(mask: np.ndarray) -> np.ndarray:
    eroded = ndimage.binary_erosion(mask)
    surface = np.logical_xor(mask, eroded)
    return np.argwhere(surface)


def surface_distance_metrics(gt: np.ndarray, pred: np.ndarray, percentile: int = 95) -> dict:
    gt_pts = _surface_points(gt.astype(bool))
    pr_pts = _surface_points(pred.astype(bool))
    if len(gt_pts) == 0 or len(pr_pts) == 0:
        return {f'hd{percentile}': np.nan, 'asd': np.nan}
    dist = cdist(gt_pts, pr_pts)
    d_gt = dist.min(axis=1)
    d_pr = dist.min(axis=0)
    all_d = np.concatenate([d_gt, d_pr])
    return {f'hd{percentile}': float(np.percentile(all_d, percentile)), 'asd': float(all_d.mean())}


def instance_metrics(gt: np.ndarray, pred: np.ndarray, iou_thr: float = 0.5) -> dict:
    gt_lab, n_gt = ndimage.label(gt)
    pr_lab, n_pr = ndimage.label(pred)
    if n_gt == 0 and n_pr == 0:
        return dict(inst_precision=1.0, inst_recall=1.0, inst_f1=1.0)
    if n_gt == 0:
        return dict(inst_precision=0.0, inst_recall=1.0, inst_f1=0.0)
    if n_pr == 0:
        return dict(inst_precision=1.0, inst_recall=0.0, inst_f1=0.0)
    iou_mat = np.zeros((n_gt, n_pr), dtype=np.float32)
    for i in range(1, n_gt + 1):
        g = gt_lab == i
        for j in range(1, n_pr + 1):
            p = pr_lab == j
            inter = np.logical_and(g, p).sum()
            union = np.logical_or(g, p).sum()
            iou_mat[i - 1, j - 1] = inter / (union + 1e-8)
    cost = 1.0 - iou_mat
    r, c = linear_sum_assignment(cost)
    tp = sum(iou_mat[i, j] >= iou_thr for i, j in zip(r, c))
    fp = n_pr - tp
    fn = n_gt - tp
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = (2 * prec * rec) / (prec + rec + 1e-8)
    return dict(inst_precision=float(prec), inst_recall=float(rec), inst_f1=float(f1))
