from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def stabilize_logits(logits: torch.Tensor, clamp_value: float = 20.0) -> torch.Tensor:
    clamped = logits.clamp(min=-clamp_value, max=clamp_value)
    return torch.where(torch.isfinite(logits), clamped, torch.zeros_like(logits))


def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    logits = stabilize_logits(logits)
    probs = torch.sigmoid(logits)
    ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_factor = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_factor * torch.pow(1.0 - p_t, gamma) * ce_loss
    return loss.mean()


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    logits = stabilize_logits(logits)
    probs = torch.sigmoid(logits)
    dims = tuple(range(1, probs.ndim))
    intersection = (probs * targets).sum(dim=dims)
    denominator = probs.sum(dim=dims) + targets.sum(dim=dims)
    loss = 1.0 - (2.0 * intersection + eps) / (denominator + eps)
    return loss.mean()


def dice_loss_per_mask(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    logits = stabilize_logits(logits)
    probs = torch.sigmoid(logits)
    intersection = (probs * targets).flatten(1).sum(dim=1)
    denominator = probs.flatten(1).sum(dim=1) + targets.flatten(1).sum(dim=1)
    return 1.0 - (2.0 * intersection + eps) / (denominator + eps)


def boundary_targets_from_mask(targets: torch.Tensor) -> torch.Tensor:
    dilated = F.max_pool2d(targets, kernel_size=3, stride=1, padding=1)
    eroded = -F.max_pool2d(-targets, kernel_size=3, stride=1, padding=1)
    boundary = (dilated - eroded).clamp(min=0.0, max=1.0)
    return boundary


def pairwise_mask_iou(pred_probs: torch.Tensor, target_masks: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    if pred_probs.numel() == 0 or target_masks.numel() == 0:
        return torch.zeros((pred_probs.shape[0], target_masks.shape[0]), device=pred_probs.device)
    pred_flat = pred_probs.flatten(1)
    target_flat = target_masks.flatten(1)
    intersection = torch.einsum("qc,nc->qn", pred_flat, target_flat)
    pred_area = pred_flat.sum(dim=1, keepdim=True)
    target_area = target_flat.sum(dim=1, keepdim=True).transpose(0, 1)
    union = pred_area + target_area - intersection
    return intersection / union.clamp(min=eps)


def match_queries_to_targets(
    pred_logits: torch.Tensor,
    target_masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_queries = pred_logits.shape[0]
    num_targets = target_masks.shape[0]
    if num_queries == 0 or num_targets == 0:
        empty = torch.zeros((0,), dtype=torch.long, device=pred_logits.device)
        return empty, empty

    iou_matrix = pairwise_mask_iou(torch.sigmoid(pred_logits).detach(), target_masks.float())
    target_priority = torch.argsort(iou_matrix.max(dim=0).values, descending=True)
    available_queries = torch.ones(num_queries, dtype=torch.bool, device=pred_logits.device)
    matched_queries: list[int] = []
    matched_targets: list[int] = []

    for target_index in target_priority.tolist():
        scores = iou_matrix[:, target_index].clone()
        scores = scores.masked_fill(~available_queries, -1.0)
        query_index = int(scores.argmax().item())
        if not available_queries[query_index]:
            continue
        available_queries[query_index] = False
        matched_queries.append(query_index)
        matched_targets.append(int(target_index))

    if not matched_queries:
        empty = torch.zeros((0,), dtype=torch.long, device=pred_logits.device)
        return empty, empty

    return (
        torch.tensor(matched_queries, dtype=torch.long, device=pred_logits.device),
        torch.tensor(matched_targets, dtype=torch.long, device=pred_logits.device),
    )


def build_instance_targets(
    batch_instance_masks: list[torch.Tensor],
    output_size: tuple[int, int],
    device: torch.device,
) -> list[torch.Tensor]:
    output_h, output_w = output_size
    resized_targets: list[torch.Tensor] = []
    for instance_masks in batch_instance_masks:
        if instance_masks.numel() == 0:
            resized_targets.append(torch.zeros((0, output_h, output_w), device=device))
            continue
        masks = instance_masks.to(device=device, dtype=torch.float32)
        if masks.shape[-2:] != (output_h, output_w):
            masks = F.interpolate(masks.unsqueeze(1), size=output_size, mode="nearest").squeeze(1)
        resized_targets.append(masks)
    return resized_targets


def instance_area_weights(
    target_masks: torch.Tensor,
    reference_area_ratio: float = 0.015,
    min_weight: float = 1.0,
    max_weight: float = 4.0,
) -> torch.Tensor:
    if target_masks.numel() == 0:
        return torch.zeros((0,), device=target_masks.device)
    area_ratio = target_masks.flatten(1).mean(dim=1)
    weights = torch.sqrt(reference_area_ratio / area_ratio.clamp(min=1.0e-4))
    return weights.clamp(min=min_weight, max=max_weight)


def draw_truncated_gaussian(
    heatmap: torch.Tensor,
    center_x: float,
    center_y: float,
    sigma_x: float,
    sigma_y: float,
) -> None:
    radius_x = max(int(3 * sigma_x), 1)
    radius_y = max(int(3 * sigma_y), 1)
    height, width = heatmap.shape

    x_min = max(int(center_x) - radius_x, 0)
    x_max = min(int(center_x) + radius_x + 1, width)
    y_min = max(int(center_y) - radius_y, 0)
    y_max = min(int(center_y) + radius_y + 1, height)

    if x_min >= x_max or y_min >= y_max:
        return

    ys = torch.arange(y_min, y_max, device=heatmap.device, dtype=torch.float32)
    xs = torch.arange(x_min, x_max, device=heatmap.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    gaussian = torch.exp(
        -(((xx - center_x) ** 2) / (2 * sigma_x**2 + 1.0e-6) + ((yy - center_y) ** 2) / (2 * sigma_y**2 + 1.0e-6))
    )
    heatmap[y_min:y_max, x_min:x_max] = torch.maximum(heatmap[y_min:y_max, x_min:x_max], gaussian)


def build_detection_targets(
    boxes_list: list[torch.Tensor],
    output_size: tuple[int, int],
    image_size: tuple[int, int],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    output_h, output_w = output_size
    image_h, image_w = image_size
    batch_size = len(boxes_list)

    heatmap = torch.zeros((batch_size, 1, output_h, output_w), device=device)
    size_target = torch.zeros((batch_size, 2, output_h, output_w), device=device)
    offset_target = torch.zeros((batch_size, 2, output_h, output_w), device=device)
    positive_mask = torch.zeros((batch_size, 1, output_h, output_w), device=device, dtype=torch.bool)

    scale_x = output_w / max(image_w, 1)
    scale_y = output_h / max(image_h, 1)

    for batch_index, boxes in enumerate(boxes_list):
        if boxes.numel() == 0:
            continue
        for box in boxes:
            x1, y1, x2, y2 = box.tolist()
            center_x = ((x1 + x2) / 2.0) * scale_x
            center_y = ((y1 + y2) / 2.0) * scale_y
            grid_x = min(max(int(center_x), 0), output_w - 1)
            grid_y = min(max(int(center_y), 0), output_h - 1)
            box_w = max((x2 - x1) * scale_x, 1.0)
            box_h = max((y2 - y1) * scale_y, 1.0)
            sigma_x = max(box_w / 6.0, 1.0)
            sigma_y = max(box_h / 6.0, 1.0)
            draw_truncated_gaussian(heatmap[batch_index, 0], center_x=center_x, center_y=center_y, sigma_x=sigma_x, sigma_y=sigma_y)
            size_target[batch_index, 0, grid_y, grid_x] = box_w
            size_target[batch_index, 1, grid_y, grid_x] = box_h
            offset_target[batch_index, 0, grid_y, grid_x] = center_x - grid_x
            offset_target[batch_index, 1, grid_y, grid_x] = center_y - grid_y
            positive_mask[batch_index, 0, grid_y, grid_x] = True

    return {
        "heatmap": heatmap,
        "size": size_target,
        "offset": offset_target,
        "positive_mask": positive_mask,
    }


def compute_losses(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, Any],
    weights: dict[str, float],
) -> tuple[torch.Tensor, dict[str, float]]:
    seg_logits = stabilize_logits(outputs["seg_logits"])
    seg_targets = batch["seg_masks"]
    image_logits = stabilize_logits(outputs["image_logits"])
    image_targets = batch["image_labels"]

    seg_bce = F.binary_cross_entropy_with_logits(seg_logits, seg_targets)
    seg_dice = dice_loss(seg_logits, seg_targets)
    image_cls = F.binary_cross_entropy_with_logits(image_logits, image_targets)
    boundary_loss = seg_logits.sum() * 0.0
    instance_bce = seg_logits.sum() * 0.0
    instance_dice = seg_logits.sum() * 0.0
    query_focal = seg_logits.sum() * 0.0
    if "boundary_logits" in outputs:
        boundary_targets = boundary_targets_from_mask(seg_targets)
        boundary_logits = stabilize_logits(outputs["boundary_logits"])
        boundary_loss = F.binary_cross_entropy_with_logits(boundary_logits, boundary_targets)

    if "instance_logits" in outputs and "query_logits" in outputs and "instance_masks" in batch:
        instance_targets = build_instance_targets(
            batch_instance_masks=batch["instance_masks"],
            output_size=outputs["instance_logits"].shape[-2:],
            device=outputs["instance_logits"].device,
        )
        batch_instance_bce = []
        batch_instance_dice = []
        batch_query_focal = []
        for sample_index, target_masks in enumerate(instance_targets):
            pred_masks = stabilize_logits(outputs["instance_logits"][sample_index])
            pred_queries = stabilize_logits(outputs["query_logits"][sample_index])
            query_targets = torch.zeros_like(pred_queries)

            if target_masks.numel() > 0:
                matched_queries, matched_targets = match_queries_to_targets(pred_masks, target_masks)
                if matched_queries.numel() > 0:
                    query_targets[matched_queries] = 1.0
                    matched_pred_masks = pred_masks[matched_queries]
                    matched_target_masks = target_masks[matched_targets]
                    size_weights = instance_area_weights(
                        matched_target_masks,
                        reference_area_ratio=float(weights.get("small_face_reference_area", 0.015)),
                        min_weight=float(weights.get("small_face_min_weight", 1.0)),
                        max_weight=float(weights.get("small_face_max_weight", 4.0)),
                    )
                    per_mask_bce = F.binary_cross_entropy_with_logits(
                        matched_pred_masks,
                        matched_target_masks,
                        reduction="none",
                    ).flatten(1).mean(dim=1)
                    per_mask_dice = dice_loss_per_mask(matched_pred_masks, matched_target_masks)
                    batch_instance_bce.append(
                        (per_mask_bce * size_weights).sum() / size_weights.sum().clamp(min=1.0e-6)
                    )
                    batch_instance_dice.append(
                        (per_mask_dice * size_weights).sum() / size_weights.sum().clamp(min=1.0e-6)
                    )

            batch_query_focal.append(
                sigmoid_focal_loss(
                    pred_queries.unsqueeze(0),
                    query_targets.unsqueeze(0),
                    alpha=float(weights.get("query_alpha", 0.25)),
                    gamma=float(weights.get("query_gamma", 2.0)),
                )
            )

        if batch_instance_bce:
            instance_bce = torch.stack(batch_instance_bce).mean()
            instance_dice = torch.stack(batch_instance_dice).mean()
        if batch_query_focal:
            query_focal = torch.stack(batch_query_focal).mean()

    det_targets = build_detection_targets(
        boxes_list=batch["boxes"],
        output_size=outputs["center_logits"].shape[-2:],
        image_size=batch["images"].shape[-2:],
        device=outputs["center_logits"].device,
    )

    det_heatmap = sigmoid_focal_loss(outputs["center_logits"], det_targets["heatmap"])

    positive_mask = det_targets["positive_mask"].expand_as(outputs["size_map"])
    if positive_mask.any():
        det_size = F.l1_loss(outputs["size_map"][positive_mask], det_targets["size"][positive_mask])
        det_offset = F.l1_loss(outputs["offset_map"][positive_mask], det_targets["offset"][positive_mask])
    else:
        det_size = outputs["size_map"].sum() * 0.0
        det_offset = outputs["offset_map"].sum() * 0.0

    total = (
        weights.get("seg_bce", 1.0) * seg_bce
        + weights.get("seg_dice", 1.0) * seg_dice
        + weights.get("det_heatmap", 1.0) * det_heatmap
        + weights.get("det_size", 0.2) * det_size
        + weights.get("det_offset", 0.1) * det_offset
        + weights.get("image_cls", 0.5) * image_cls
        + weights.get("boundary_bce", 0.0) * boundary_loss
        + weights.get("instance_bce", 0.0) * instance_bce
        + weights.get("instance_dice", 0.0) * instance_dice
        + weights.get("query_focal", 0.0) * query_focal
    )

    metrics = {
        "loss_total": float(total.detach().cpu()),
        "loss_seg_bce": float(seg_bce.detach().cpu()),
        "loss_seg_dice": float(seg_dice.detach().cpu()),
        "loss_det_heatmap": float(det_heatmap.detach().cpu()),
        "loss_det_size": float(det_size.detach().cpu()),
        "loss_det_offset": float(det_offset.detach().cpu()),
        "loss_image_cls": float(image_cls.detach().cpu()),
        "loss_boundary_bce": float(boundary_loss.detach().cpu()),
        "loss_instance_bce": float(instance_bce.detach().cpu()),
        "loss_instance_dice": float(instance_dice.detach().cpu()),
        "loss_query_focal": float(query_focal.detach().cpu()),
    }
    return total, metrics
