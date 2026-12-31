"""Binary segmentation metrics (Dice, IoU, Precision, Recall) and BCE+Dice loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, kw_only=True)
class SegmentationMetrics:
    """Summary metrics for binary foreground segmentation."""

    dice: float
    iou: float
    precision: float
    recall: float


def compute_binary_counts_python(
    pred_mask: list[int],
    target_mask: list[int],
) -> tuple[int, int, int]:
    """Count (tp, fp, fn) for flat binary {0, 1} prediction and target lists."""
    if len(pred_mask) != len(target_mask):
        raise ValueError(f"Length mismatch: {len(pred_mask)} != {len(target_mask)}")
    tp = 0
    fp = 0
    fn = 0
    for pred, target in zip(pred_mask, target_mask):
        p_pos = bool(pred)
        t_pos = bool(target)
        if p_pos and t_pos:
            tp += 1
        elif p_pos and not t_pos:
            fp += 1
        elif not p_pos and t_pos:
            fn += 1
    return tp, fp, fn


def metrics_from_counts(tp: int, fp: int, fn: int) -> SegmentationMetrics:
    """Compute Dice, IoU, Precision, and Recall from confusion counts with empty-set convention."""
    if tp < 0 or fp < 0 or fn < 0:
        raise ValueError("Confusion counts must be non-negative")
    dice_denom = 2 * tp + fp + fn
    iou_denom = tp + fp + fn
    prec_denom = tp + fp
    rec_denom = tp + fn

    dice = 1.0 if dice_denom == 0 else (2.0 * tp) / float(dice_denom)
    iou = 1.0 if iou_denom == 0 else float(tp) / float(iou_denom)
    precision = 1.0 if prec_denom == 0 else float(tp) / float(prec_denom)
    recall = 1.0 if rec_denom == 0 else float(tp) / float(rec_denom)
    return SegmentationMetrics(dice=dice, iou=iou, precision=precision, recall=recall)


def soft_dice_loss(logits: Any, targets: Any, *, eps: float = 1e-6) -> Any:
    """Compute per-sample Soft Dice loss averaged across the batch."""
    import torch

    probs = torch.sigmoid(logits.float())
    targets_f = targets.float()
    dims = (1, 2, 3)
    intersection = (probs * targets_f).sum(dim=dims)
    union = probs.sum(dim=dims) + targets_f.sum(dim=dims)
    dice_score = (2.0 * intersection + eps) / (union + eps)
    return (1.0 - dice_score).mean()


def compute_bce_dice_loss(
    logits: Any,
    targets: Any,
    *,
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
) -> Any:
    """Weighted sum of pixel-wise BCEWithLogits and region-level Soft Dice loss."""
    import torch.nn.functional as F

    loss = 0.0
    if bce_weight > 0.0:
        loss = loss + bce_weight * F.binary_cross_entropy_with_logits(logits.float(), targets.float())
    if dice_weight > 0.0:
        loss = loss + dice_weight * soft_dice_loss(logits, targets)
    return loss


def compute_batch_sample_metrics(
    logits: Any,
    targets: Any,
    *,
    threshold: float = 0.5,
) -> list[SegmentationMetrics]:
    """Compute per-image SegmentationMetrics for a batch of (B, 1, H, W) predictions."""
    import torch

    probs = torch.sigmoid(logits.detach().float())
    preds = probs >= threshold
    trues = targets.detach() >= 0.5
    results: list[SegmentationMetrics] = []
    for idx in range(preds.shape[0]):
        p = preds[idx]
        t = trues[idx]
        tp = int((p & t).sum().item())
        fp = int((p & (~t)).sum().item())
        fn = int(((~p) & t).sum().item())
        results.append(metrics_from_counts(tp, fp, fn))
    return results


def average_metrics(items: list[SegmentationMetrics]) -> SegmentationMetrics:
    """Average a non-empty list of per-sample SegmentationMetrics."""
    if not items:
        raise ValueError("Cannot average an empty metrics list")
    n = float(len(items))
    return SegmentationMetrics(
        dice=sum(m.dice for m in items) / n,
        iou=sum(m.iou for m in items) / n,
        precision=sum(m.precision for m in items) / n,
        recall=sum(m.recall for m in items) / n,
    )
