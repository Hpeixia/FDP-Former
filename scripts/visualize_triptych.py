from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from forgery_localization.config import load_config
from forgery_localization.data import segmentation_to_mask
from forgery_localization.model import build_model
from forgery_localization.utils import ensure_dir, load_checkpoint, resolve_device


PALETTE = [
    "#00e5ff",
    "#ff1744",
    "#76ff03",
    "#ffea00",
    "#7c4dff",
    "#ff9100",
]
UNMATCHED_PRED_COLOR = "#ff6d00"


@dataclass
class SampleRecord:
    image_id: int
    file_name: str
    image_path: Path
    annotations: list[dict[str, Any]]
    fake_annotations: list[dict[str, Any]]
    largest_area_ratio: float
    mean_area_ratio: float
    total_faces: int
    fake_faces: int
    real_faces: int


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    mask_image = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L")
    resized = mask_image.resize((width, height), resample=Image.NEAREST)
    return (np.asarray(resized, dtype=np.uint8) > 0).astype(np.uint8)


def average_hash(image: Image.Image, hash_size: int = 8) -> np.ndarray:
    grayscale = image.convert("L").resize((hash_size, hash_size), resample=Image.BILINEAR)
    array = np.asarray(grayscale, dtype=np.float32)
    return (array >= array.mean()).astype(np.uint8).reshape(-1)


def hamming_distance(hash_a: np.ndarray, hash_b: np.ndarray) -> int:
    return int(np.count_nonzero(hash_a != hash_b))


def binary_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    intersection = np.logical_and(a, b).sum()
    return float(intersection / union)


def match_masks(gt_masks: list[np.ndarray], pred_masks: list[np.ndarray], min_iou: float = 0.05) -> tuple[list[int | None], np.ndarray]:
    if not gt_masks or not pred_masks:
        return [None] * len(pred_masks), np.zeros((len(gt_masks), len(pred_masks)), dtype=np.float32)

    iou_matrix = np.zeros((len(gt_masks), len(pred_masks)), dtype=np.float32)
    for gt_index, gt_mask in enumerate(gt_masks):
        for pred_index, pred_mask in enumerate(pred_masks):
            iou_matrix[gt_index, pred_index] = binary_iou(gt_mask, pred_mask)

    assignments: list[int | None] = [None] * len(pred_masks)
    used_gt: set[int] = set()
    used_pred: set[int] = set()

    while True:
        best_value = min_iou
        best_pair: tuple[int, int] | None = None
        for gt_index in range(iou_matrix.shape[0]):
            if gt_index in used_gt:
                continue
            for pred_index in range(iou_matrix.shape[1]):
                if pred_index in used_pred:
                    continue
                value = float(iou_matrix[gt_index, pred_index])
                if value > best_value:
                    best_value = value
                    best_pair = (gt_index, pred_index)
        if best_pair is None:
            break
        gt_index, pred_index = best_pair
        assignments[pred_index] = gt_index
        used_gt.add(gt_index)
        used_pred.add(pred_index)

    return assignments, iou_matrix


def extract_gt_masks(annotations: list[dict[str, Any]], image_size: tuple[int, int]) -> list[np.ndarray]:
    masks: list[np.ndarray] = []
    for annotation in annotations:
        if int(annotation.get("category_id", 1)) != 1:
            continue
        segmentation = annotation.get("segmentation")
        if segmentation is None:
            continue
        mask = segmentation_to_mask(segmentation, image_size)
        if int(mask.sum()) > 0:
            masks.append(mask.astype(np.uint8))
    masks.sort(key=lambda item: int(item.sum()), reverse=True)
    return masks


def load_samples(annotation_path: Path, image_root: Path) -> list[SampleRecord]:
    with annotation_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    images = {item["id"]: item for item in payload.get("images", [])}
    grouped_annotations: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in payload.get("annotations", []):
        grouped_annotations[annotation["image_id"]].append(annotation)

    samples: list[SampleRecord] = []
    for image_id, image_info in images.items():
        annotations = grouped_annotations.get(image_id, [])
        if not annotations:
            continue

        fake_annotations = [annotation for annotation in annotations if int(annotation.get("category_id", 1)) == 1]
        real_annotations = [annotation for annotation in annotations if int(annotation.get("category_id", -1)) == 0]

        width = float(image_info["width"])
        height = float(image_info["height"])
        image_area = max(width * height, 1.0)
        areas = []
        for annotation in fake_annotations:
            bbox = annotation.get("bbox")
            if bbox is None:
                continue
            areas.append(float(bbox[2]) * float(bbox[3]))

        if not areas:
            continue

        file_name = str(image_info["file_name"])
        image_path = image_root / file_name
        samples.append(
            SampleRecord(
                image_id=int(image_id),
                file_name=file_name,
                image_path=image_path,
                annotations=annotations,
                fake_annotations=fake_annotations,
                largest_area_ratio=max(areas) / image_area,
                mean_area_ratio=(sum(areas) / len(areas)) / image_area,
                total_faces=len(annotations),
                fake_faces=len(fake_annotations),
                real_faces=len(real_annotations),
            )
        )

    samples.sort(
        key=lambda item: (
            item.total_faces,
            item.fake_faces,
            item.largest_area_ratio,
            item.mean_area_ratio,
        ),
        reverse=True,
    )
    return samples


def infer_masks(
    model: torch.nn.Module,
    image: Image.Image,
    input_size: tuple[int, int],
    device: torch.device,
) -> tuple[list[np.ndarray], float]:
    target_h, target_w = input_size
    resized = image.resize((target_w, target_h), resample=Image.BILINEAR)
    with torch.no_grad():
        batch = pil_to_tensor(resized).to(device)
        outputs = model(batch)
        prediction = model.decode(outputs)[0]

    if prediction["masks"].numel() == 0:
        return [], float(prediction["image_score"].item())

    predicted_masks = prediction["masks"].detach().cpu().numpy().astype(np.uint8)
    original_size = image.size
    restored_masks = [resize_mask(mask, original_size) for mask in predicted_masks]
    restored_masks = [mask for mask in restored_masks if int(mask.sum()) > 0]
    return restored_masks, float(prediction["image_score"].item())


def erode_mask(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    eroded = mask.astype(bool).copy()
    if eroded.sum() == 0 or iterations <= 0:
        return eroded.astype(np.uint8)
    for _ in range(iterations):
        next_eroded = np.zeros_like(eroded, dtype=bool)
        next_eroded[1:-1, 1:-1] = (
            eroded[1:-1, 1:-1]
            & eroded[:-2, 1:-1]
            & eroded[2:, 1:-1]
            & eroded[1:-1, :-2]
            & eroded[1:-1, 2:]
        )
        eroded = next_eroded
        if eroded.sum() == 0:
            break
    return eroded.astype(np.uint8)


def contour_mask(mask: np.ndarray, width: int = 1) -> np.ndarray:
    mask = mask.astype(bool)
    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    eroded = erode_mask(mask.astype(np.uint8), iterations=max(width, 1)).astype(bool)
    contour = mask & (~eroded)
    return contour.astype(np.uint8)


def overlay_masks(
    image: Image.Image,
    masks: list[np.ndarray],
    colors: list[str],
    alpha: int = 150,
    contour_alpha: int = 255,
    contour_width: int = 1,
) -> Image.Image:
    base = image.convert("RGBA")
    overlay = np.zeros((image.height, image.width, 4), dtype=np.uint8)

    for mask, color in zip(masks, colors):
        if int(mask.sum()) == 0:
            continue
        rgb = ImageColor.getrgb(color)
        region = mask.astype(bool)
        overlay[region, 0] = rgb[0]
        overlay[region, 1] = rgb[1]
        overlay[region, 2] = rgb[2]
        overlay[region, 3] = alpha

        contour = contour_mask(mask, width=contour_width).astype(bool)
        overlay[contour, 0] = rgb[0]
        overlay[contour, 1] = rgb[1]
        overlay[contour, 2] = rgb[2]
        overlay[contour, 3] = contour_alpha

    return Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA"))


def build_color_list(count: int, single_color: str | None = None) -> list[str]:
    if count <= 0:
        return []
    if single_color:
        return [single_color] * count
    return [PALETTE[index % len(PALETTE)] for index in range(count)]


def colorize_masks(masks: list[np.ndarray], colors: list[str], size: tuple[int, int]) -> Image.Image:
    width, height = size
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for mask, color in zip(masks, colors):
        rgb = ImageColor.getrgb(color)
        region = mask.astype(bool)
        canvas[region, 0] = rgb[0]
        canvas[region, 1] = rgb[1]
        canvas[region, 2] = rgb[2]
    return Image.fromarray(canvas, mode="RGB")


def add_title(image: Image.Image, title: str, font: ImageFont.ImageFont) -> Image.Image:
    band_height = 34
    panel = Image.new("RGB", (image.width, image.height + band_height), "white")
    panel.paste(image.convert("RGB"), (0, band_height))
    draw = ImageDraw.Draw(panel)
    bbox = draw.textbbox((0, 0), title, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    draw.text(((image.width - text_w) / 2, (band_height - text_h) / 2 - 1), title, fill="black", font=font)
    return ImageOps.expand(panel, border=1, fill="#d0d0d0")


def scale_image(image: Image.Image, scale: float) -> Image.Image:
    if abs(scale - 1.0) < 1.0e-6:
        return image
    new_width = max(1, int(round(image.width * scale)))
    new_height = max(1, int(round(image.height * scale)))
    return image.resize((new_width, new_height), resample=Image.LANCZOS)


def build_triptych(source: Image.Image, gt_overlay: Image.Image, pred_overlay: Image.Image, font: ImageFont.ImageFont) -> Image.Image:
    panels = [
        add_title(source, "Input", font),
        add_title(gt_overlay, "Ground Truth", font),
        add_title(pred_overlay, "Prediction", font),
    ]
    gap = 18
    width = sum(panel.width for panel in panels) + gap * (len(panels) - 1)
    height = max(panel.height for panel in panels)
    canvas = Image.new("RGB", (width, height), "white")
    offset_x = 0
    for panel in panels:
        canvas.paste(panel, (offset_x, 0))
        offset_x += panel.width + gap
    return canvas


def build_grid(rows: list[tuple[str, Image.Image]], font: ImageFont.ImageFont, columns: int = 1) -> Image.Image:
    columns = max(1, columns)
    row_gap = 30
    col_gap = 24
    label_height = 28
    cell_width = max(image.width for _, image in rows)
    cell_height = max(image.height for _, image in rows) + label_height
    num_rows = (len(rows) + columns - 1) // columns
    width = cell_width * columns + col_gap * (columns - 1)
    height = cell_height * num_rows + row_gap * max(0, num_rows - 1)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    for index, (stem, image) in enumerate(rows):
        row_index = index // columns
        col_index = index % columns
        offset_x = col_index * (cell_width + col_gap)
        offset_y = row_index * (cell_height + row_gap)
        label = f"{stem}"
        bbox = draw.textbbox((0, 0), label, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        draw.text(
            (offset_x + (cell_width - text_w) / 2, offset_y + (label_height - text_h) / 2 - 1),
            label,
            fill="black",
            font=font,
        )
        image_x = offset_x + (cell_width - image.width) // 2
        canvas.paste(image, (image_x, offset_y + label_height))
    return canvas


def save_outputs(
    output_dir: Path,
    stem: str,
    source: Image.Image,
    gt_masks: list[np.ndarray],
    pred_masks: list[np.ndarray],
    gt_colors: list[str],
    pred_colors: list[str],
    triptych: Image.Image,
    score_payload: dict[str, Any],
) -> None:
    source.save(output_dir / f"{stem}_source.png")
    colorize_masks(gt_masks, gt_colors, source.size).save(output_dir / f"{stem}_gt_mask_color.png")
    colorize_masks(pred_masks, pred_colors, source.size).save(output_dir / f"{stem}_pred_mask_color.png")

    union_gt = np.zeros((source.height, source.width), dtype=np.uint8)
    for mask in gt_masks:
        union_gt = np.maximum(union_gt, mask.astype(np.uint8))
    union_pred = np.zeros((source.height, source.width), dtype=np.uint8)
    for mask in pred_masks:
        union_pred = np.maximum(union_pred, mask.astype(np.uint8))

    Image.fromarray(union_gt * 255, mode="L").save(output_dir / f"{stem}_gt_mask_raw.png")
    Image.fromarray(union_pred * 255, mode="L").save(output_dir / f"{stem}_pred_mask_raw.png")

    gt_overlay = overlay_masks(source, gt_masks, gt_colors)
    pred_overlay = overlay_masks(source, pred_masks, pred_colors)
    gt_overlay.save(output_dir / f"{stem}_gt_overlay.png")
    pred_overlay.save(output_dir / f"{stem}_pred_overlay.png")
    triptych.save(output_dir / f"{stem}_triptych.png")

    with (output_dir / f"{stem}_selection.json").open("w", encoding="utf-8") as handle:
        json.dump(score_payload, handle, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build triptych-style qualitative comparison figures."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--image_root",
        default=str(ROOT / "data" / "images"),
        help="Root directory of input images.",
    )
    parser.add_argument(
        "--annotation_path",
        default=str(ROOT / "data" / "annotations.json"),
        help="Path to an annotation JSON file.",
    )
    parser.add_argument(
        "--output_dir",
        default=str(ROOT / "outputs" / "triptych_visuals"),
        help="Directory for exported figures.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num_samples", type=int, default=4)
    parser.add_argument("--candidate_limit", type=int, default=24)
    parser.add_argument("--min_fake_faces", type=int, default=2)
    parser.add_argument("--min_total_faces", type=int, default=2)
    parser.add_argument("--selection_mode", choices=["balanced", "crowd"], default="balanced")
    parser.add_argument("--single_color", default=None)
    parser.add_argument("--grid_columns", type=int, default=1)
    parser.add_argument("--panel_scale", type=float, default=1.0)
    args = parser.parse_args()

    config = load_config(args.config)
    input_size = tuple(config["datasets"]["val"]["image_size"])
    device = resolve_device(args.device)

    model = build_model(config["model"]).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    image_root = Path(args.image_root)
    annotation_path = Path(args.annotation_path)
    output_dir = ensure_dir(args.output_dir)
    font = ImageFont.load_default()

    samples = load_samples(annotation_path=annotation_path, image_root=image_root)
    filtered = [
        sample
        for sample in samples
        if sample.fake_faces >= args.min_fake_faces and sample.total_faces >= args.min_total_faces
    ][: args.candidate_limit]

    scored_rows: list[dict[str, Any]] = []
    for sample in filtered:
        image = Image.open(sample.image_path).convert("RGB")
        gt_masks = extract_gt_masks(sample.annotations, image.size[::-1])
        pred_masks, image_score = infer_masks(model=model, image=image, input_size=input_size, device=device)
        assignments, iou_matrix = match_masks(gt_masks, pred_masks, min_iou=0.08)
        union_gt = np.zeros((image.height, image.width), dtype=np.uint8)
        for mask in gt_masks:
            union_gt = np.maximum(union_gt, mask.astype(np.uint8))
        union_pred = np.zeros((image.height, image.width), dtype=np.uint8)
        for mask in pred_masks:
            union_pred = np.maximum(union_pred, mask.astype(np.uint8))

        matched_ious = []
        for pred_index, gt_index in enumerate(assignments):
            if gt_index is None:
                continue
            matched_ious.append(float(iou_matrix[gt_index, pred_index]))
        mean_match_iou = float(sum(matched_ious) / len(matched_ious)) if matched_ious else 0.0
        union_iou = binary_iou(union_gt, union_pred)
        if args.selection_mode == "crowd":
            crowd_term = 0.30 * min(sample.total_faces / 10.0, 1.0)
            fake_term = 0.20 * min(sample.fake_faces / 6.0, 1.0)
            size_term = 0.10 * min(sample.largest_area_ratio / 0.015, 1.0)
            quality_term = 0.20 * mean_match_iou + 0.20 * union_iou
            score = crowd_term + fake_term + size_term + quality_term
        else:
            score = 0.5 * mean_match_iou + 0.35 * union_iou + 0.15 * min(sample.largest_area_ratio / 0.12, 1.0)

        scored_rows.append(
            {
                "sample": sample,
                "image": image,
                "gt_masks": gt_masks,
                "pred_masks": pred_masks,
                "assignments": assignments,
                "mean_match_iou": mean_match_iou,
                "union_iou": union_iou,
                "image_score": image_score,
                "score": score,
                "ahash": average_hash(image),
            }
        )

    scored_rows.sort(key=lambda item: item["score"], reverse=True)

    selected: list[dict[str, Any]] = []
    for row in scored_rows:
        if len(selected) >= args.num_samples:
            break
        if any(hamming_distance(row["ahash"], chosen["ahash"]) <= 5 for chosen in selected):
            continue
        selected.append(row)

    if len(selected) < args.num_samples:
        for row in scored_rows:
            if len(selected) >= args.num_samples:
                break
            if row in selected:
                continue
            selected.append(row)

    figure_rows: list[tuple[str, Image.Image]] = []
    selections_json: list[dict[str, Any]] = []

    for row in selected:
        sample: SampleRecord = row["sample"]
        source = row["image"]
        gt_masks: list[np.ndarray] = row["gt_masks"]
        pred_masks: list[np.ndarray] = row["pred_masks"]
        assignments: list[int | None] = row["assignments"]

        gt_colors = build_color_list(len(gt_masks), single_color=args.single_color)
        if args.single_color:
            pred_colors = build_color_list(len(pred_masks), single_color=args.single_color)
        else:
            pred_colors = [
                gt_colors[gt_index] if gt_index is not None and gt_index < len(gt_colors) else UNMATCHED_PRED_COLOR
                for gt_index in assignments
            ]

        gt_overlay = overlay_masks(source, gt_masks, gt_colors)
        pred_overlay = overlay_masks(source, pred_masks, pred_colors)
        triptych = build_triptych(source, gt_overlay, pred_overlay, font)
        triptych = scale_image(triptych, args.panel_scale)
        figure_rows.append((Path(sample.file_name).stem, triptych))

        payload = {
            "file_name": sample.file_name,
            "largest_area_ratio": sample.largest_area_ratio,
            "mean_area_ratio": sample.mean_area_ratio,
            "total_faces": sample.total_faces,
            "fake_faces": sample.fake_faces,
            "real_faces": sample.real_faces,
            "mean_match_iou": row["mean_match_iou"],
            "union_iou": row["union_iou"],
            "image_score": row["image_score"],
            "selection_score": row["score"],
        }
        selections_json.append(payload)
        save_outputs(
            output_dir=output_dir,
            stem=Path(sample.file_name).stem,
            source=source,
            gt_masks=gt_masks,
            pred_masks=pred_masks,
            gt_colors=gt_colors,
            pred_colors=pred_colors,
            triptych=triptych,
            score_payload=payload,
        )

    grid = build_grid(figure_rows, font, columns=args.grid_columns)
    grid.save(output_dir / "paper_triptych_grid.png")

    with (output_dir / "selection_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(selections_json, handle, indent=2, ensure_ascii=False)

    print(f"Saved paper visualizations to: {output_dir}")
    print(f"Selected samples: {[item['file_name'] for item in selections_json]}")


if __name__ == "__main__":
    main()
