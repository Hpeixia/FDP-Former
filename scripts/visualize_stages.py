from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from forgery_localization.config import load_config
from forgery_localization.data import segmentation_to_mask
from forgery_localization.model import build_model, upsample_and_concat
from forgery_localization.utils import ensure_dir, load_checkpoint, resolve_device


FEATURE_PALETTE = [
    (0.0, (8, 16, 32)),
    (0.45, (0, 228, 255)),
    (1.0, (255, 232, 0)),
]
PAPER_HEATMAP_PALETTE = [
    (0.0, (68, 1, 84)),
    (0.20, (71, 44, 122)),
    (0.42, (59, 81, 139)),
    (0.64, (33, 145, 140)),
    (0.82, (94, 201, 98)),
    (1.0, (253, 231, 37)),
]
BOUNDARY_PALETTE = [
    (0.0, (8, 16, 32)),
    (0.5, (255, 120, 0)),
    (1.0, (255, 0, 120)),
]
TITLE_FONT_SIZE = 74
PANEL_LABELS = "abcdefghijklmnopqrstuvwxyz"


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def resize_binary_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    mask_image = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L")
    resized = mask_image.resize((width, height), resample=Image.NEAREST)
    return (np.asarray(resized, dtype=np.uint8) > 0).astype(np.uint8)


def normalize_map(array: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    values = np.nan_to_num(values, copy=False)
    values = np.maximum(values, 0.0)
    if float(values.max()) <= 0.0:
        return np.zeros_like(values, dtype=np.uint8)
    upper = float(np.percentile(values, percentile))
    if upper <= 1.0e-8:
        upper = float(values.max())
    scaled = np.clip(values / max(upper, 1.0e-8), 0.0, 1.0)
    return np.asarray(np.round(scaled * 255.0), dtype=np.uint8)


def enhance_contrast(gray: np.ndarray, low_percentile: float = 8.0, high_percentile: float = 99.3, gamma: float = 0.78) -> np.ndarray:
    values = np.asarray(gray, dtype=np.float32)
    low = float(np.percentile(values, low_percentile))
    high = float(np.percentile(values, high_percentile))
    if high <= low + 1.0e-8:
        scaled = np.clip(values / 255.0, 0.0, 1.0)
    else:
        scaled = np.clip((values - low) / (high - low), 0.0, 1.0)
    scaled = np.power(scaled, gamma)
    return np.asarray(np.round(scaled * 255.0), dtype=np.uint8)


def colorize_heatmap(gray: np.ndarray, low_percentile: float = 5.0, high_percentile: float = 99.2, gamma: float = 0.85) -> Image.Image:
    enhanced = enhance_contrast(gray, low_percentile=low_percentile, high_percentile=high_percentile, gamma=gamma)
    return Image.fromarray(interpolate_palette(enhanced, PAPER_HEATMAP_PALETTE), mode="RGB")


def feature_map_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.ndim == 3:
        feature = tensor.detach().float().abs().mean(dim=0).cpu().numpy()
    elif tensor.ndim == 2:
        feature = tensor.detach().float().cpu().numpy()
    else:
        raise ValueError(f"Unsupported tensor shape for visualization: {tuple(tensor.shape)}")
    return normalize_map(feature)


def probability_map_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    if tensor.ndim == 4:
        tensor = tensor[0, 0]
    elif tensor.ndim == 3:
        tensor = tensor[0]
    prob = tensor.detach().float().cpu().numpy()
    prob = np.clip(prob, 0.0, 1.0)
    return np.asarray(np.round(prob * 255.0), dtype=np.uint8)


def interpolate_palette(gray: np.ndarray, palette: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    values = np.asarray(gray, dtype=np.float32) / 255.0
    output = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.float32)
    for index in range(len(palette) - 1):
        left_pos, left_color = palette[index]
        right_pos, right_color = palette[index + 1]
        mask = (values >= left_pos) & (values <= right_pos)
        if not np.any(mask):
            continue
        denom = max(right_pos - left_pos, 1.0e-8)
        alpha = (values[mask] - left_pos) / denom
        left = np.asarray(left_color, dtype=np.float32)
        right = np.asarray(right_color, dtype=np.float32)
        output[mask] = left[None, :] * (1.0 - alpha[:, None]) + right[None, :] * alpha[:, None]

    output[values <= palette[0][0]] = np.asarray(palette[0][1], dtype=np.float32)
    output[values >= palette[-1][0]] = np.asarray(palette[-1][1], dtype=np.float32)
    return np.asarray(np.round(output), dtype=np.uint8)


def overlay_heatmap(
    base: Image.Image,
    gray_map: np.ndarray,
    palette: list[tuple[float, tuple[int, int, int]]],
    alpha_scale: float = 0.78,
) -> Image.Image:
    heat_rgb = interpolate_palette(gray_map, palette)
    alpha = np.asarray(np.round(gray_map.astype(np.float32) * alpha_scale), dtype=np.uint8)
    rgba = np.zeros((gray_map.shape[0], gray_map.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = heat_rgb
    rgba[..., 3] = alpha
    base_rgba = base.convert("RGBA")
    return Image.alpha_composite(base_rgba, Image.fromarray(rgba, mode="RGBA")).convert("RGB")


def overlay_binary_mask(base: Image.Image, mask: np.ndarray, color: tuple[int, int, int], alpha: int = 160) -> Image.Image:
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    region = mask.astype(bool)
    overlay[region, 0] = color[0]
    overlay[region, 1] = color[1]
    overlay[region, 2] = color[2]
    overlay[region, 3] = alpha
    return Image.alpha_composite(base.convert("RGBA"), Image.fromarray(overlay, mode="RGBA")).convert("RGB")


def overlay_error_map(base: Image.Image, gt_mask: np.ndarray, pred_mask: np.ndarray) -> Image.Image:
    gt = gt_mask.astype(bool)
    pred = pred_mask.astype(bool)
    true_positive = gt & pred
    false_positive = (~gt) & pred
    false_negative = gt & (~pred)

    overlay = np.zeros((gt.shape[0], gt.shape[1], 4), dtype=np.uint8)
    overlay[true_positive, 0] = 57
    overlay[true_positive, 1] = 255
    overlay[true_positive, 2] = 20
    overlay[true_positive, 3] = 150

    overlay[false_positive, 0] = 255
    overlay[false_positive, 1] = 196
    overlay[false_positive, 2] = 0
    overlay[false_positive, 3] = 170

    overlay[false_negative, 0] = 255
    overlay[false_negative, 1] = 68
    overlay[false_negative, 2] = 68
    overlay[false_negative, 3] = 175
    return Image.alpha_composite(base.convert("RGBA"), Image.fromarray(overlay, mode="RGBA")).convert("RGB")


def resize_probability_map(gray: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    image = Image.fromarray(gray.astype(np.uint8), mode="L")
    resized = image.resize((width, height), resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def load_title_font(size: int = TITLE_FONT_SIZE) -> ImageFont.ImageFont:
    font_candidates = [
        Path("C:/Windows/Fonts/timesbd.ttf"),
        Path("C:/Windows/Fonts/times.ttf"),
        Path("C:/Windows/Fonts/cambria.ttc"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ]
    for font_path in font_candidates:
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def format_panel_title(index: int, title: str) -> str:
    if index < len(PANEL_LABELS):
        return f"({PANEL_LABELS[index]}) {title}"
    return f"({index + 1}) {title}"


def add_title(image: Image.Image, title: str, font: ImageFont.ImageFont) -> Image.Image:
    band_height = max(int(font.size * 1.7), 36)
    panel = Image.new("RGB", (image.width, image.height + band_height), "white")
    panel.paste(image.convert("RGB"), (0, band_height))
    draw = ImageDraw.Draw(panel)
    bbox = draw.textbbox((0, 0), title, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    draw.text(((image.width - text_w) / 2, (band_height - text_h) / 2 - 1), title, fill="black", font=font)
    return panel


def build_grid(panels: list[tuple[str, Image.Image]], columns: int = 4) -> Image.Image:
    font = load_title_font()
    padded = [add_title(image, format_panel_title(index, title), font) for index, (title, image) in enumerate(panels)]
    cell_w = max(image.width for image in padded)
    cell_h = max(image.height for image in padded)
    rows = (len(padded) + columns - 1) // columns
    gap_x = 18
    gap_y = 20
    canvas = Image.new(
        "RGB",
        (columns * cell_w + gap_x * max(columns - 1, 0), rows * cell_h + gap_y * max(rows - 1, 0)),
        "white",
    )
    for index, panel in enumerate(padded):
        row = index // columns
        col = index % columns
        x = col * (cell_w + gap_x)
        y = row * (cell_h + gap_y)
        paste_x = x + (cell_w - panel.width) // 2
        paste_y = y + (cell_h - panel.height) // 2
        canvas.paste(panel, (paste_x, paste_y))
    return canvas


def draw_prediction_annotations(
    base: Image.Image,
    mask: np.ndarray,
    boxes: list[list[float]],
    network_size: tuple[int, int],
) -> Image.Image:
    annotated = overlay_binary_mask(base, mask, color=(57, 255, 20), alpha=165)
    draw = ImageDraw.Draw(annotated)
    box_font = load_title_font(size=52)
    x_scale = base.width / max(network_size[0], 1)
    y_scale = base.height / max(network_size[1], 1)
    for raw_box in boxes:
        x1, y1, x2, y2 = raw_box
        scaled_box = [
            x1 * x_scale,
            y1 * y_scale,
            x2 * x_scale,
            y2 * y_scale,
        ]
        draw.rectangle(scaled_box, outline=(57, 255, 20), width=7)
        label = "Fake"
        label_bbox = draw.textbbox((0, 0), label, font=box_font)
        label_w = label_bbox[2] - label_bbox[0]
        label_h = label_bbox[3] - label_bbox[1]
        label_x = scaled_box[0]
        label_y = max(0, scaled_box[1] - label_h - 18)
        draw.rounded_rectangle(
            (label_x, label_y, label_x + label_w + 24, label_y + label_h + 16),
            radius=12,
            fill=(57, 255, 20),
        )
        draw.text((label_x + 12, label_y + 4), label, fill="black", font=box_font)
    return annotated


def extract_union_gt_mask(annotation_path: Path, file_name: str, image_size: tuple[int, int]) -> np.ndarray:
    with annotation_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    target_image_id: int | None = None
    for image_info in payload.get("images", []):
        if str(image_info.get("file_name")) == file_name:
            target_image_id = int(image_info["id"])
            break

    if target_image_id is None:
        raise ValueError(f"Image {file_name} not found in {annotation_path}")

    height, width = image_size
    union_mask = np.zeros((height, width), dtype=np.uint8)
    for annotation in payload.get("annotations", []):
        if int(annotation.get("image_id", -1)) != target_image_id:
            continue
        if int(annotation.get("category_id", 1)) != 1:
            continue
        segmentation = annotation.get("segmentation")
        if segmentation is None:
            continue
        mask = segmentation_to_mask(segmentation, (height, width))
        union_mask = np.maximum(union_mask, mask.astype(np.uint8))
    return union_mask


def build_outputs(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    if not hasattr(model, "detail_stem") or not hasattr(model, "quarter_context"):
        raise TypeError("This script expects the FDP-Former detail model.")

    pyramids = model.fpn(model.backbone(image_tensor))
    prior = model.high_pass(image_tensor)
    detail_half, detail_quarter = model.detail_stem(image_tensor)
    fpn_context = upsample_and_concat(pyramids)

    prior_quarter = model.prior_proj(
        F.interpolate(prior, size=pyramids[0].shape[-2:], mode="bilinear", align_corners=False)
    )
    quarter_fused = upsample_and_concat(pyramids + [prior_quarter, detail_quarter])
    quarter_context = model.quarter_context(quarter_fused)

    half_size = detail_half.shape[-2:]
    prior_half = model.prior_proj(F.interpolate(prior, size=half_size, mode="bilinear", align_corners=False))
    half_context = F.interpolate(quarter_context, size=half_size, mode="bilinear", align_corners=False)
    half_fused = torch.cat([half_context, detail_half, prior_half], dim=1)
    mask_features = model.mask_feature(half_fused)
    seg_logits, instance_logits, query_logits = model.query_head(mask_features, output_size=image_tensor.shape[-2:])

    boundary_logits = model.boundary_head(mask_features)
    boundary_logits = F.interpolate(boundary_logits, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False)

    det_features = model.det_input_proj(half_fused)
    outputs = model.prediction_heads(det_features=det_features, image_features=pyramids[-1])
    outputs["seg_logits"] = seg_logits
    outputs["instance_logits"] = instance_logits
    outputs["query_logits"] = query_logits
    outputs["boundary_logits"] = boundary_logits

    stages = {
        "prior": prior,
        "detail_half": detail_half,
        "detail_quarter": detail_quarter,
        "fpn_context": fpn_context,
        "quarter_context": quarter_context,
        "mask_features": mask_features,
        "center_prob": torch.sigmoid(outputs["center_logits"]),
        "boundary_prob": torch.sigmoid(boundary_logits),
        "seg_prob": torch.sigmoid(seg_logits),
        "instance_prob": torch.sigmoid(instance_logits),
        "query_prob": torch.sigmoid(query_logits),
    }
    return outputs, stages


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export FDP-Former stage visualizations."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a local experiment config file.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to a local checkpoint file.",
    )
    parser.add_argument(
        "--image_path",
        required=True,
        help="Path to an input image.",
    )
    parser.add_argument(
        "--annotation_path",
        required=True,
        help="Path to an annotation JSON file.",
    )
    parser.add_argument(
        "--image_root",
        default=None,
        help="Optional root directory used to derive the annotation key from --image_path.",
    )
    parser.add_argument(
        "--file_name",
        default=None,
        help="Optional annotation key. If omitted, it is derived from --image_root or the image filename.",
    )
    parser.add_argument(
        "--output_dir",
        default=str(ROOT / "outputs" / "stage_visuals"),
        help="Directory for exported figures.",
    )
    parser.add_argument("--device", default="cuda", help="Device name, e.g. cuda or cpu.")
    args = parser.parse_args()

    config = load_config(args.config)
    model_config = dict(config["model"])
    model_config["pretrained_backbone"] = False
    device = resolve_device(args.device)

    image_path = Path(args.image_path)
    annotation_path = Path(args.annotation_path)
    output_dir = ensure_dir(args.output_dir)

    if args.file_name:
        annotation_file_name = str(args.file_name).replace("\\", "/")
    elif args.image_root:
        annotation_file_name = str(image_path.relative_to(Path(args.image_root))).replace("\\", "/")
    else:
        annotation_file_name = image_path.name

    source = Image.open(image_path).convert("RGB")
    original_width, original_height = source.size
    target_h, target_w = config["datasets"]["val"]["image_size"]
    network_input = source.resize((target_w, target_h), resample=Image.BILINEAR)
    input_tensor = pil_to_tensor(network_input).to(device)

    model = build_model(model_config).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    with torch.no_grad():
        outputs, stages = build_outputs(model, input_tensor)
        prediction = model.decode(outputs)[0]

    gt_mask = extract_union_gt_mask(
        annotation_path=annotation_path,
        file_name=annotation_file_name,
        image_size=(original_height, original_width),
    )

    pred_masks: list[np.ndarray] = []
    if prediction["masks"].numel() > 0:
        for mask in prediction["masks"].detach().cpu().numpy():
            restored = resize_binary_mask(mask.astype(np.uint8), (original_width, original_height))
            if int(restored.sum()) > 0:
                pred_masks.append(restored)

    if pred_masks:
        pred_mask = np.zeros((original_height, original_width), dtype=np.uint8)
        for mask in pred_masks:
            pred_mask = np.maximum(pred_mask, mask)
    else:
        seg_prob = probability_map_to_uint8(stages["seg_prob"])
        seg_prob_image = Image.fromarray(seg_prob, mode="L").resize((original_width, original_height), resample=Image.BILINEAR)
        pred_mask = (np.asarray(seg_prob_image, dtype=np.uint8) >= int(round(float(model.mask_threshold) * 255.0))).astype(np.uint8)

    stage_images: list[tuple[str, Image.Image]] = []
    raw_panels: list[tuple[str, Image.Image]] = []
    source.save(output_dir / "01_source_original.png")
    network_input.save(output_dir / "02_network_input_512.png")
    stage_images.append(("Original Image", source))
    stage_images.append(("Network Input", network_input.resize((original_width, original_height), resample=Image.BILINEAR)))

    feature_specs = [
        ("High-Frequency Prior", "03_high_frequency_prior_overlay.png", stages["prior"], FEATURE_PALETTE),
        ("Detail Branch (1/2)", "04_detail_half_overlay.png", stages["detail_half"], FEATURE_PALETTE),
        ("Detail Branch (1/4)", "05_detail_quarter_overlay.png", stages["detail_quarter"], FEATURE_PALETTE),
        ("Swin-T + FPN", "06_swin_fpn_context_overlay.png", stages["fpn_context"], FEATURE_PALETTE),
        ("Quarter Fusion Context", "07_quarter_context_overlay.png", stages["quarter_context"], FEATURE_PALETTE),
        ("Half Fusion Features", "08_half_fusion_overlay.png", stages["mask_features"], FEATURE_PALETTE),
    ]

    for title, file_name, feature, palette in feature_specs:
        gray = feature_map_to_uint8(feature)
        gray_image = Image.fromarray(gray, mode="L").resize((original_width, original_height), resample=Image.BILINEAR)
        gray_array = np.asarray(gray_image, dtype=np.uint8)
        overlay = overlay_heatmap(source, gray_array, palette=palette)
        raw_path = output_dir / file_name.replace("_overlay", "_raw")
        if file_name == "03_high_frequency_prior_overlay.png":
            colorized_raw = colorize_heatmap(gray_array, low_percentile=10.0, high_percentile=99.6, gamma=0.72)
            colorized_raw.save(raw_path)
            colorized_raw.save(output_dir / "03_high_frequency_prior_raw_yellow_blue.png")
        else:
            colorized_raw = colorize_heatmap(gray_array)
            colorized_raw.save(raw_path)
        overlay.save(output_dir / file_name)
        stage_images.append((title, overlay))
        raw_panels.append((title, colorized_raw))

    center_map = probability_map_to_uint8(stages["center_prob"])
    center_image = Image.fromarray(center_map, mode="L").resize((original_width, original_height), resample=Image.BILINEAR)
    center_array = np.asarray(center_image, dtype=np.uint8)
    center_overlay = overlay_heatmap(source, center_array, palette=BOUNDARY_PALETTE, alpha_scale=0.88)
    center_raw = colorize_heatmap(center_array, low_percentile=2.0, high_percentile=99.4, gamma=0.82)
    center_raw.save(output_dir / "09_detection_center_raw.png")
    center_overlay.save(output_dir / "09_detection_center_overlay.png")
    stage_images.append(("Detection Center Map", center_overlay))
    raw_panels.append(("Detection Center Map", center_raw))

    boundary_map = probability_map_to_uint8(stages["boundary_prob"])
    boundary_image = Image.fromarray(boundary_map, mode="L").resize((original_width, original_height), resample=Image.BILINEAR)
    boundary_array = np.asarray(boundary_image, dtype=np.uint8)
    boundary_overlay = overlay_heatmap(source, boundary_array, palette=BOUNDARY_PALETTE, alpha_scale=0.90)
    boundary_raw = colorize_heatmap(boundary_array, low_percentile=2.0, high_percentile=99.5, gamma=0.82)
    boundary_raw.save(output_dir / "10_boundary_raw.png")
    boundary_overlay.save(output_dir / "10_boundary_overlay.png")
    stage_images.append(("Boundary Map", boundary_overlay))
    raw_panels.append(("Boundary Map", boundary_raw))

    gt_overlay = overlay_binary_mask(source, gt_mask, color=(0, 229, 255), alpha=165)
    pred_boxes = prediction["boxes"].detach().cpu().tolist() if prediction["boxes"].numel() > 0 else []
    pred_overlay = draw_prediction_annotations(
        source,
        pred_mask,
        pred_boxes,
        network_size=(target_w, target_h),
    )
    gt_raw = Image.fromarray(interpolate_palette(gt_mask.astype(np.uint8) * 255, PAPER_HEATMAP_PALETTE), mode="RGB")
    gt_raw.save(output_dir / "11_gt_mask_raw.png")
    gt_overlay.save(output_dir / "11_gt_overlay.png")
    pred_raw = Image.fromarray(interpolate_palette(pred_mask.astype(np.uint8) * 255, PAPER_HEATMAP_PALETTE), mode="RGB")
    pred_raw.save(output_dir / "12_pred_mask_raw.png")
    pred_overlay.save(output_dir / "12_pred_overlay.png")
    stage_images.append(("Ground Truth", gt_overlay))
    stage_images.append(("Prediction", pred_overlay))
    raw_panels.append(("Ground Truth Mask", gt_raw))
    raw_panels.append(("Prediction Mask", pred_raw))

    grid = build_grid(stage_images, columns=4)
    grid.save(output_dir / "fdpformer_stage_grid.png")
    raw_grid = build_grid(raw_panels, columns=4)
    raw_grid.save(output_dir / "fdpformer_raw_heatmap_grid.png")

    error_overlay = overlay_error_map(source, gt_mask=gt_mask, pred_mask=pred_mask)
    error_overlay.save(output_dir / "13_prediction_error_overlay.png")

    query_maps = stages["instance_prob"][0].detach().cpu()
    query_scores = stages["query_prob"][0].detach().cpu()
    topk = min(6, int(query_maps.shape[0]))
    query_order = torch.argsort(query_scores, descending=True)[:topk].tolist()
    query_raw_panels: list[tuple[str, Image.Image]] = []
    query_overlay_panels: list[tuple[str, Image.Image]] = []
    query_summary: list[dict[str, float | int]] = []
    for rank, query_index in enumerate(query_order, start=1):
        query_map = query_maps[query_index].numpy()
        query_gray = np.asarray(np.round(np.clip(query_map, 0.0, 1.0) * 255.0), dtype=np.uint8)
        query_gray = resize_probability_map(query_gray, (original_width, original_height))
        query_raw = colorize_heatmap(query_gray, low_percentile=2.0, high_percentile=99.5, gamma=0.82)
        query_overlay = overlay_heatmap(source, query_gray, palette=PAPER_HEATMAP_PALETTE, alpha_scale=0.72)
        title = f"Query {query_index:02d} | {float(query_scores[query_index]):.3f}"
        query_raw.save(output_dir / f"query_{rank:02d}_raw.png")
        query_overlay.save(output_dir / f"query_{rank:02d}_overlay.png")
        query_raw_panels.append((title, query_raw))
        query_overlay_panels.append((title, query_overlay))
        query_summary.append(
            {
                "rank": rank,
                "query_index": int(query_index),
                "query_score": float(query_scores[query_index]),
            }
        )

    if query_raw_panels:
        build_grid(query_raw_panels, columns=3).save(output_dir / "query_mask_raw_grid.png")
        build_grid(query_overlay_panels, columns=3).save(output_dir / "query_mask_overlay_grid.png")

    summary = {
        "model_name": model_config["name"],
        "checkpoint": str(Path(args.checkpoint)),
        "image_path": str(image_path),
        "annotation_path": str(annotation_path),
        "output_dir": str(output_dir),
        "image_score": float(prediction["image_score"].item()),
        "num_pred_instances": int(prediction["masks"].shape[0]) if prediction["masks"].ndim == 3 else 0,
        "boxes": pred_boxes,
        "scores": prediction["scores"].detach().cpu().tolist(),
        "top_queries": query_summary,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(f"Saved FDP-Former stage visuals to: {output_dir}")


if __name__ == "__main__":
    main()
