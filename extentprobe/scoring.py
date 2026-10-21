"""Scoring that matches MedCLIPSeg's `utils/eval.py` convention exactly.

Their convention, read off the source and reproduced here so our conditions are
comparable to their published numbers:

  * the prediction is resized to the ground-truth resolution with
    nearest-neighbour interpolation (predictions are produced at 224x224),
  * both masks are thresholded at 127/255,
  * `DSC = NSD = 1.0` when ground truth and prediction are *both* empty,
  * `DSC = NSD = 0.0` when the ground truth is empty and the prediction is not,
  * NSD uses a 2-pixel tolerance,
  * the split score is the unweighted mean over images.

The surface-distance code is theirs (`utils/SurfaceDice.py`), imported rather
than reimplemented.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from extentprobe.mcs import mcs_path

NSD_TOLERANCE = 2.0


def _surface_dice(gt: np.ndarray, pred: np.ndarray, tolerance: float) -> float:
    with mcs_path():
        from SurfaceDice import (compute_surface_distances,
                                 compute_surface_dice_at_tolerance)
        sd = compute_surface_distances(gt[..., None], pred[..., None], [1, 1, 1])
        return float(compute_surface_dice_at_tolerance(sd, tolerance))


def dice(gt: np.ndarray, pred: np.ndarray) -> float:
    inter = float(np.logical_and(gt, pred).sum())
    denom = float(gt.sum() + pred.sum())
    return 1.0 if denom == 0 else 2.0 * inter / denom


@dataclass
class Scores:
    dsc: float
    nsd: float
    n_gt: int
    n_pred: int


def score_pair(gt_mask: np.ndarray, pred_prob: np.ndarray,
               threshold: float = 0.5, tolerance: float = NSD_TOLERANCE) -> Scores:
    """Score one image. `gt_mask` is at native resolution, `pred_prob` at 224x224."""
    gt = gt_mask.astype(bool)
    pred = (pred_prob > threshold).astype(np.uint8)
    if pred.shape != gt.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    pred = pred.astype(bool)

    if not gt.any() and not pred.any():
        return Scores(1.0, 1.0, 0, 0)
    if not gt.any() and pred.any():
        return Scores(0.0, 0.0, 0, int(pred.sum()))
    if gt.any() and not pred.any():
        return Scores(0.0, 0.0, int(gt.sum()), 0)

    return Scores(dice(gt, pred), _surface_dice(gt, pred, tolerance),
                  int(gt.sum()), int(pred.sum()))


def boundary_f(gt_mask: np.ndarray, pred_mask: np.ndarray, tolerance: int = 2,
               band: int | None = None) -> float:
    """Boundary F-score at a pixel tolerance, optionally restricted to a band
    around the ground-truth boundary."""
    gt = gt_mask.astype(np.uint8)
    pred = pred_mask.astype(np.uint8)
    if not gt.any() and not pred.any():
        return 1.0
    if not gt.any() or not pred.any():
        return 0.0

    k = np.ones((3, 3), np.uint8)
    gt_b = (cv2.dilate(gt, k) - cv2.erode(gt, k)) > 0
    pr_b = (cv2.dilate(pred, k) - cv2.erode(pred, k)) > 0
    if band is not None:
        near = cv2.distanceTransform(1 - gt_b.astype(np.uint8), cv2.DIST_L2, 3) <= band
        gt_b &= near
        pr_b &= near
    if not gt_b.any() or not pr_b.any():
        return 0.0

    d_to_gt = cv2.distanceTransform(1 - gt_b.astype(np.uint8), cv2.DIST_L2, 3)
    d_to_pr = cv2.distanceTransform(1 - pr_b.astype(np.uint8), cv2.DIST_L2, 3)
    precision = float((d_to_gt[pr_b] <= tolerance).mean())
    recall = float((d_to_pr[gt_b] <= tolerance).mean())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
