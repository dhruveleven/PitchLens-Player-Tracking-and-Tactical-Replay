"""Small detection metrics used to compare models with different class lists."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ImageResult:
    """Boxes are (N, 4) arrays of x1, y1, x2, y2 in pixels."""

    pred_boxes: np.ndarray
    pred_conf: np.ndarray
    true_boxes: np.ndarray


@dataclass(frozen=True)
class Score:
    ap50: float
    precision: float
    recall: float
    n_true: int


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in `a` against every box in `b`."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)


def match_image(result: ImageResult, iou_threshold: float) -> np.ndarray:
    """True/false positive flag per prediction, matched greedily by confidence."""
    hits = np.zeros(len(result.pred_boxes), dtype=bool)
    if len(result.pred_boxes) == 0 or len(result.true_boxes) == 0:
        return hits
    ious = iou_matrix(result.pred_boxes, result.true_boxes)
    for i in np.argsort(-result.pred_conf, kind="stable"):
        j = int(ious[i].argmax())
        if ious[i, j] >= iou_threshold:
            hits[i] = True
            ious[:, j] = -1.0
    return hits


def score(results: list[ImageResult], conf: float = 0.25, iou_threshold: float = 0.5) -> Score:
    """AP50 over all confidences, plus precision and recall at `conf`."""
    n_true = sum(len(r.true_boxes) for r in results)
    confs = np.concatenate([r.pred_conf for r in results]) if results else np.empty(0)
    hits = (
        np.concatenate([match_image(r, iou_threshold) for r in results])
        if results
        else np.empty(0, dtype=bool)
    )
    if n_true == 0:
        return Score(float("nan"), float("nan"), float("nan"), 0)
    if len(confs) == 0:
        return Score(0.0, 0.0, 0.0, n_true)

    order = np.argsort(-confs, kind="stable")
    true_pos = np.cumsum(hits[order])
    recall = true_pos / n_true
    precision = true_pos / np.arange(1, len(order) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap50 = float(np.sum(np.diff(recall, prepend=0.0) * envelope))

    kept = confs >= conf
    tp = int(hits[kept].sum())
    return Score(ap50, tp / max(int(kept.sum()), 1), tp / n_true, n_true)
