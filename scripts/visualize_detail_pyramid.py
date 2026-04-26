from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from forgery_localization.config import load_config
from forgery_localization.model import build_model
from forgery_localization.utils import ensure_dir, load_checkpoint, resolve_device


PAPER_HEATMAP_PALETTE = [
    (0.0, (68, 1, 84)),
    (0.20, (71, 44, 122)),
    (0.42, (59, 81, 139)),
    (0.64, (33, 145, 140)),
    (0.82, (94, 201, 98)),
    (1.0, (253, 231, 37)),
]
TITLE_FONT_SIZE = 54


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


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


def feature_map_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.ndim != 3:
        raise ValueError(f"Unsupported tensor shape for visualization: {tuple(tensor.shape)}")
    feature = tensor.detach().float().abs().mean(dim=0).cpu().numpy()
    return normalize_map(feature)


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


def colorize_heatmap(gray: np.ndarray) -> Image.Image:
    return Image.fromarray(interpolate_palette(gray, PAPER_HEATMAP_PALETTE), mode="RGB")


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


def add_title(image: Image.Image, title: str, font: ImageFont.ImageFont) -> Image.Image:
    band_height = max(int(font.size * 1.65), 38)
    panel = Image.new("RGB", (image.width, image.height + band_height), "white")
    panel.paste(image.convert("RGB"), (0, band_height))
    draw = ImageDraw.Draw(panel)
    bbox = draw.textbbox((0, 0), title, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    draw.text(((image.width - text_w) / 2, (band_height - text_h) / 2 - 2), title, fill="black", font=font)
    return panel


def build_row(panels: list[tuple[str, Image.Image]]) -> Image.Image:
    font = load_title_font()
    titled = [add_title(image, title, font) for title, image in panels]
    cell_w = max(panel.width for panel in titled)
    cell_h = max(panel.height for panel in titled)
    gap = 22
    canvas = Image.new(
        "RGB",
        (len(titled) * cell_w + gap * max(len(titled) - 1, 0), cell_h),
        "white",
    )
    for index, panel in enumerate(titled):
        x = index * (cell_w + gap) + (cell_w - panel.width) // 2
        y = (cell_h - panel.height) // 2
        canvas.paste(panel, (x, y))
    return canvas


def extract_detail_maps(model: torch.nn.Module, image_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not hasattr(model, "detail_stem"):
        raise TypeError("This script expects the FDP-Former detail model with detail_stem.")
    with torch.no_grad():
        detail_half, detail_quarter = model.detail_stem(image_tensor)
    return detail_half, detail_quarter


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export FDP-Former detail-pyramid visualizations."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to an experiment config file.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to a checkpoint file.",
    )
    parser.add_argument(
        "--image_path",
        required=True,
        help="Path to an input image.",
    )
    parser.add_argument(
        "--output_dir",
        default=str(ROOT / "outputs" / "detail_pyramid_visuals"),
        help="Directory for exported figures.",
    )
    parser.add_argument("--device", default="cuda", help="Device name, e.g. cuda or cpu.")
    args = parser.parse_args()

    config = load_config(args.config)
    model_config = dict(config["model"])
    model_config["pretrained_backbone"] = False
    device = resolve_device(args.device)

    image_path = Path(args.image_path)
    output_dir = ensure_dir(args.output_dir)

    source = Image.open(image_path).convert("RGB")
    original_size = source.size
    target_h, target_w = config["datasets"]["val"]["image_size"]
    network_input = source.resize((target_w, target_h), resample=Image.BILINEAR)
    input_tensor = pil_to_tensor(network_input).to(device)

    model = build_model(model_config).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    detail_half, detail_quarter = extract_detail_maps(model, input_tensor)

    detail_half_gray = feature_map_to_uint8(detail_half)
    detail_quarter_gray = feature_map_to_uint8(detail_quarter)

    detail_half_rgb = colorize_heatmap(detail_half_gray).resize(original_size, resample=Image.BILINEAR)
    detail_quarter_rgb = colorize_heatmap(detail_quarter_gray).resize(original_size, resample=Image.BILINEAR)
    input_vis = network_input.resize(original_size, resample=Image.BILINEAR)

    input_vis.save(output_dir / "01_input.png")
    detail_half_rgb.save(output_dir / "02_detail_half.png")
    detail_quarter_rgb.save(output_dir / "03_detail_quarter.png")

    summary = build_row(
        [
            ("Input Image", input_vis),
            ("Detail Pyramid (1/2)", detail_half_rgb),
            ("Detail Pyramid (1/4)", detail_quarter_rgb),
        ]
    )
    summary.save(output_dir / "detail_pyramid_triptych.png")

    print(f"Saved detail pyramid visuals to: {output_dir}")


if __name__ == "__main__":
    main()
