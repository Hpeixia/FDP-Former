from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageColor

ROOT = Path(__file__).resolve().parent
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from forgery_localization.config import load_config
from forgery_localization.model import build_model
from forgery_localization.utils import ensure_dir, load_checkpoint, resolve_device


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


MASK_COLORS = [
    "#ff1744",
    "#00e5ff",
    "#76ff03",
    "#ffea00",
    "#ff9100",
    "#7c4dff",
    "#f50057",
    "#00bfa5",
    "#c6ff00",
    "#40c4ff",
]


def overlay_mask(base: Image.Image, mask: np.ndarray, color: str = "#ff1744", alpha: int = 180) -> Image.Image:
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    overlay_pixels = overlay.load()
    rgb = ImageColor.getrgb(color)
    ys, xs = np.where(mask > 0)
    for y, x in zip(ys.tolist(), xs.tolist()):
        overlay_pixels[x, y] = (*rgb, alpha)
    return Image.alpha_composite(base.convert("RGBA"), overlay)


def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    intersection = inter_w * inter_h
    if intersection <= 0:
        return 0.0

    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.35) -> list[int]:
    if len(boxes) == 0:
        return []

    order = np.argsort(-scores)
    keep: list[int] = []
    while len(order) > 0:
        current = int(order[0])
        keep.append(current)
        remaining: list[int] = []
        for candidate in order[1:]:
            if box_iou(boxes[current], boxes[int(candidate)]) < iou_threshold:
                remaining.append(int(candidate))
        order = np.asarray(remaining, dtype=np.int64)
    return keep


def select_instance_masks(
    boxes: np.ndarray,
    scores: np.ndarray,
    masks: np.ndarray,
    min_area: int = 64,
) -> list[np.ndarray]:
    if len(masks) == 0:
        return []

    # Filter duplicate detections before overlaying per-instance masks.
    kept = nms_indices(boxes, scores, iou_threshold=0.35)
    selected: list[np.ndarray] = []
    for index in kept:
        mask = (masks[index] > 0).astype(np.uint8)
        if int(mask.sum()) < min_area:
            continue
        selected.append(mask)
    return selected


def overlay_instance_masks(base: Image.Image, masks: list[np.ndarray], alpha: int = 180) -> Image.Image:
    overlay = np.zeros((base.height, base.width, 4), dtype=np.uint8)
    claimed = np.zeros((base.height, base.width), dtype=bool)

    for index, mask in enumerate(masks):
        color = ImageColor.getrgb(MASK_COLORS[index % len(MASK_COLORS)])
        current = mask.astype(bool) & (~claimed)
        if not np.any(current):
            continue
        overlay[current, 0] = color[0]
        overlay[current, 1] = color[1]
        overlay[current, 2] = color[2]
        overlay[current, 3] = alpha
        claimed |= current

    return Image.alpha_composite(base.convert("RGBA"), Image.fromarray(overlay, mode="RGBA"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    model_config = config["model"]
    input_path = Path(args.input)
    output_dir = ensure_dir(args.output_dir or (ROOT / "outputs" / "inference"))

    image = Image.open(input_path).convert("RGB")
    target_h, target_w = config["datasets"]["val"]["image_size"]
    resized = image.resize((target_w, target_h), resample=Image.BILINEAR)

    device = resolve_device(config["runtime"].get("device", "auto"))
    model = build_model(model_config).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    # Decode returns both image-level scores and instance-level predictions.
    with torch.no_grad():
        batch = pil_to_tensor(resized).to(device)
        outputs = model(batch)
        predictions = model.decode(outputs)[0]
        seg_prob = torch.sigmoid(outputs["seg_logits"][0, 0]).cpu().numpy()

    visualization = resized.convert("RGBA")
    boxes = predictions["boxes"].cpu().numpy() if predictions["boxes"].numel() > 0 else np.zeros((0, 4), dtype=np.float32)
    scores = predictions["scores"].cpu().numpy() if predictions["scores"].numel() > 0 else np.zeros((0,), dtype=np.float32)
    instance_masks = (
        predictions["masks"].cpu().numpy()
        if predictions["masks"].numel() > 0
        else np.zeros((0, seg_prob.shape[0], seg_prob.shape[1]), dtype=np.float32)
    )
    selected_masks = select_instance_masks(boxes=boxes, scores=scores, masks=instance_masks)

    # Prefer instance masks when available, otherwise fall back to the global
    # segmentation logit for a coarse visualization.
    if selected_masks:
        visualization = overlay_instance_masks(visualization, selected_masks, alpha=180)
    else:
        mask = (seg_prob >= float(model_config.get("mask_threshold", 0.5))).astype(np.uint8)
        visualization = overlay_mask(visualization, mask, color=MASK_COLORS[0], alpha=180)

    output_image = output_dir / f"{input_path.stem}_overlay.png"
    visualization.save(output_image)

    prediction_json = {
        "input": str(input_path),
        "image_score": float(predictions["image_score"].item()),
        "boxes": predictions["boxes"].cpu().tolist(),
        "scores": predictions["scores"].cpu().tolist(),
        "num_instances": len(selected_masks),
        "mask_threshold": float(model_config.get("mask_threshold", 0.5)),
    }
    output_json = output_dir / f"{input_path.stem}_prediction.json"
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(prediction_json, handle, indent=2, ensure_ascii=False)

    print(f"Saved overlay to: {output_image}")
    print(f"Saved prediction JSON to: {output_json}")


if __name__ == "__main__":
    main()
