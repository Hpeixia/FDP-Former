from __future__ import annotations

from typing import Any

import torch


def mask_iou(pred_mask: torch.Tensor, target_mask: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    pred = pred_mask.float()
    target = target_mask.float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - intersection
    return (intersection + eps) / (union + eps)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), device=boxes1.device)

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    top_left = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (bottom_right - top_left).clamp(min=0)
    intersection = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - intersection
    return intersection / union.clamp(min=1.0e-6)


def pairwise_mask_iou(pred_masks: torch.Tensor, target_masks: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    if pred_masks.numel() == 0 or target_masks.numel() == 0:
        return torch.zeros((pred_masks.shape[0], target_masks.shape[0]), device=pred_masks.device)
    pred_flat = pred_masks.float().flatten(1)
    target_flat = target_masks.float().flatten(1)
    intersection = torch.einsum("qc,nc->qn", pred_flat, target_flat)
    pred_area = pred_flat.sum(dim=1, keepdim=True)
    target_area = target_flat.sum(dim=1, keepdim=True).transpose(0, 1)
    union = pred_area + target_area - intersection
    return intersection / union.clamp(min=eps)


def evaluate_outputs(
    model: Any,
    outputs: dict[str, torch.Tensor],
    batch: dict[str, Any],
    mask_threshold: float,
    center_threshold: float,
) -> dict[str, float]:
    seg_pred = (torch.sigmoid(outputs["seg_logits"]) >= mask_threshold).float()
    seg_iou_per_sample = mask_iou(seg_pred, batch["seg_masks"])
    seg_score = seg_iou_per_sample.mean().item()

    fake_labels = batch.get("image_labels")
    fake_mask_iou = 0.0
    if isinstance(fake_labels, torch.Tensor):
        fake_selector = fake_labels.view(-1) > 0.5
        if fake_selector.any():
            fake_mask_iou = float(seg_iou_per_sample[fake_selector].mean().item())

    image_pred = (torch.sigmoid(outputs["image_logits"]) >= 0.5).float()
    image_acc = (image_pred == batch["image_labels"]).float().mean().item()

    decoded = model.decode(outputs, score_threshold=center_threshold, mask_threshold=mask_threshold)
    recalls = []
    instance_ious = []
    instance_recalls = []
    for prediction, target_boxes in zip(decoded, batch["boxes"]):
        if target_boxes.numel() == 0:
            continue
        if prediction["boxes"].numel() == 0:
            recalls.append(0.0)
            continue
        overlaps = box_iou(prediction["boxes"], target_boxes)
        matched = overlaps.max(dim=0).values >= 0.5
        recalls.append(float(matched.float().mean().item()))

    for prediction, target_masks in zip(decoded, batch.get("instance_masks", [])):
        if target_masks.numel() == 0:
            continue
        if prediction["masks"].numel() == 0:
            instance_ious.append(0.0)
            instance_recalls.append(0.0)
            continue
        overlaps = pairwise_mask_iou(prediction["masks"], target_masks)
        best_overlaps = overlaps.max(dim=0).values
        instance_ious.append(float(best_overlaps.mean().item()))
        instance_recalls.append(float((best_overlaps >= 0.5).float().mean().item()))

    box_recall = float(sum(recalls) / len(recalls)) if recalls else 0.0
    instance_mask_iou = float(sum(instance_ious) / len(instance_ious)) if instance_ious else 0.0
    instance_recall = float(sum(instance_recalls) / len(instance_recalls)) if instance_recalls else 0.0

    return {
        "mask_iou": seg_score,
        "fake_mask_iou": fake_mask_iou,
        "image_acc": image_acc,
        "box_recall": box_recall,
        "instance_mask_iou": instance_mask_iou,
        "instance_recall": instance_recall,
    }
