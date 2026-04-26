from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from forgery_localization.config import load_config
from forgery_localization.model import build_model
from forgery_localization.utils import ensure_dir, load_checkpoint, resolve_device


MASK_COLORS = [
    "#ff1744",
    "#00e5ff",
    "#76ff03",
    "#ffea00",
    "#ff9100",
    "#7c4dff",
]


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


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

    kept = nms_indices(boxes, scores, iou_threshold=0.35)
    selected: list[np.ndarray] = []
    for index in kept:
        mask = (masks[index] > 0).astype(np.uint8)
        if int(mask.sum()) < min_area:
            continue
        selected.append(mask)
    return selected


def overlay_mask(base: Image.Image, mask: np.ndarray, color: str = "#ff1744", alpha: int = 180) -> Image.Image:
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    overlay_pixels = overlay.load()
    rgb = ImageColor.getrgb(color)
    ys, xs = np.where(mask > 0)
    for y, x in zip(ys.tolist(), xs.tolist()):
        overlay_pixels[x, y] = (*rgb, alpha)
    return Image.alpha_composite(base.convert("RGBA"), overlay)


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


def annotate_title(image: Image.Image, title: str) -> Image.Image:
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    draw.rectangle((0, 0, annotated.width, 24), fill=(255, 255, 255))
    draw.text((8, 5), title, fill=(0, 0, 0), font=font)
    return annotated


def build_model_specs(spec_json: str | Path) -> dict[str, dict[str, object]]:
    spec_path = Path(spec_json)
    with spec_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    specs: dict[str, dict[str, object]] = {}
    for key, value in payload.items():
        specs[key] = {
            "label": value["label"],
            "config": Path(value["config"]),
            "checkpoint": Path(value["checkpoint"]),
        }
    return specs


def load_model_bundle(spec: dict[str, object], device: torch.device) -> dict[str, object]:
    config = load_config(spec["config"])
    model = build_model(config["model"]).to(device)
    load_checkpoint(spec["checkpoint"], model, map_location=device)
    model.eval()
    return {
        "label": spec["label"],
        "config": config,
        "model": model,
    }


def infer_single(model_bundle: dict[str, object], image: Image.Image, device: torch.device) -> tuple[Image.Image, dict[str, object]]:
    config = model_bundle["config"]
    model = model_bundle["model"]
    model_config = config["model"]
    target_h, target_w = config["datasets"]["val"]["image_size"]
    resized = image.resize((target_w, target_h), resample=Image.BILINEAR)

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

    if selected_masks:
        visualization = overlay_instance_masks(visualization, selected_masks, alpha=180)
    else:
        mask = (seg_prob >= float(model_config.get("mask_threshold", 0.5))).astype(np.uint8)
        visualization = overlay_mask(visualization, mask, color=MASK_COLORS[0], alpha=180)

    payload = {
        "image_score": float(predictions["image_score"].item()),
        "boxes": predictions["boxes"].cpu().tolist(),
        "scores": predictions["scores"].cpu().tolist(),
        "num_instances": len(selected_masks),
        "mask_threshold": float(model_config.get("mask_threshold", 0.5)),
    }
    return visualization.convert("RGB"), payload


def build_contact_sheet(images: list[Image.Image]) -> Image.Image:
    if not images:
        raise ValueError("No images were provided.")
    tile_w, tile_h = images[0].size
    sheet = Image.new("RGB", (tile_w * len(images), tile_h), (255, 255, 255))
    for index, image in enumerate(images):
        sheet.paste(image, (index * tile_w, 0))
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build multi-model qualitative comparison sheets."
    )
    parser.add_argument(
        "--spec_json",
        required=True,
        help="JSON file describing model labels, config paths, and checkpoint paths.",
    )
    parser.add_argument(
        "--input-dir",
        default=str(ROOT / "data" / "test_images"),
        help="Directory containing input images.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "outputs" / "test_compare_visuals"),
        help="Directory for exported figures.",
    )
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = ensure_dir(args.output_dir)
    device = resolve_device("auto")
    model_specs = build_model_specs(args.spec_json)

    image_paths = sorted(input_dir.glob("*.jpg"))[: args.limit]
    summary: list[dict[str, object]] = []

    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        image_dir = ensure_dir(output_dir / image_path.stem)
        image.copy().save(image_dir / "original.png")

        per_image_summary: dict[str, object] = {
            "image_name": image_path.name,
            "models": {},
        }
        panel_images = [annotate_title(image.copy(), "Original")]

        for model_key, spec in model_specs.items():
            bundle = load_model_bundle(spec, device)
            overlay, payload = infer_single(bundle, image, device)
            labeled_overlay = annotate_title(overlay, str(bundle["label"]))
            labeled_overlay.save(image_dir / f"{model_key}_overlay.png")
            with (image_dir / f"{model_key}_prediction.json").open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
            per_image_summary["models"][model_key] = payload
            panel_images.append(labeled_overlay)
            del bundle["model"]
            if device.type == "cuda":
                torch.cuda.empty_cache()

        sheet = build_contact_sheet(panel_images)
        sheet.save(image_dir / "comparison_sheet.png")
        summary.append(per_image_summary)

    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(f"Saved {len(image_paths)} image folders to: {output_dir}")


if __name__ == "__main__":
    main()
