from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

try:
    from pycocotools import mask as coco_mask
except Exception:  # pragma: no cover - optional dependency
    coco_mask = None


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_rgb(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def load_mask(path: str | Path) -> Image.Image:
    return Image.open(path).convert("L")


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    if array.ndim == 2:
        array = np.expand_dims(array, axis=-1)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def mask_to_tensor(mask: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)


def instance_masks_to_tensor(masks: list[np.ndarray], image_size: tuple[int, int]) -> torch.Tensor:
    height, width = image_size
    if not masks:
        return torch.zeros((0, height, width), dtype=torch.float32)
    stacked = np.stack([mask.astype(np.float32) for mask in masks], axis=0)
    return torch.from_numpy(stacked)


def resize_boxes(boxes: np.ndarray, old_size: tuple[int, int], new_size: tuple[int, int]) -> np.ndarray:
    old_h, old_w = old_size
    new_h, new_w = new_size
    if boxes.size == 0:
        return boxes.astype(np.float32)
    scaled = boxes.astype(np.float32).copy()
    scaled[:, [0, 2]] *= new_w / max(old_w, 1)
    scaled[:, [1, 3]] *= new_h / max(old_h, 1)
    return scaled


def horizontal_flip_boxes(boxes: np.ndarray, width: int) -> np.ndarray:
    if boxes.size == 0:
        return boxes.astype(np.float32)
    flipped = boxes.astype(np.float32).copy()
    flipped[:, 0] = width - boxes[:, 2]
    flipped[:, 2] = width - boxes[:, 0]
    return flipped


def xywh_to_xyxy(box: list[float] | tuple[float, float, float, float]) -> np.ndarray:
    x, y, w, h = box
    return np.asarray([x, y, x + w, y + h], dtype=np.float32)


def segmentation_to_mask(segmentation: Any, image_size: tuple[int, int]) -> np.ndarray:
    height, width = image_size
    mask = np.zeros((height, width), dtype=np.uint8)

    if segmentation is None:
        return mask

    if isinstance(segmentation, list):
        canvas = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(canvas)
        for polygon in segmentation:
            if not polygon or len(polygon) < 6:
                continue
            points = [(polygon[index], polygon[index + 1]) for index in range(0, len(polygon), 2)]
            draw.polygon(points, outline=1, fill=1)
        return np.asarray(canvas, dtype=np.uint8)

    if isinstance(segmentation, dict):
        counts = segmentation.get("counts")
        if coco_mask is not None:
            decoded = coco_mask.decode(segmentation)
            if decoded.ndim == 3:
                decoded = decoded[..., 0]
            return decoded.astype(np.uint8)
        if isinstance(counts, list):
            flat = np.zeros(height * width, dtype=np.uint8)
            index = 0
            value = 0
            for run_length in counts:
                if run_length > 0:
                    flat[index : index + run_length] = value
                index += run_length
                value = 1 - value
            return flat.reshape((width, height)).T.astype(np.uint8)
        raise ValueError(
            "Compressed COCO RLE requires pycocotools. Install pycocotools or export polygon masks."
        )

    raise TypeError(f"Unsupported segmentation type: {type(segmentation)!r}")


def box_mask_from_box(box: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    height, width = image_size
    x1, y1, x2, y2 = box.astype(np.int32).tolist()
    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height))
    mask = np.zeros((height, width), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 1
    return mask


def union_box_from_mask(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    x1 = float(xs.min())
    y1 = float(ys.min())
    x2 = float(xs.max() + 1)
    y2 = float(ys.max() + 1)
    return np.asarray([[x1, y1, x2, y2]], dtype=np.float32)


def apply_transforms(
    image: Image.Image,
    union_mask: np.ndarray,
    boxes: np.ndarray,
    instance_masks: list[np.ndarray],
    image_size: tuple[int, int],
    horizontal_flip: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    original_h, original_w = union_mask.shape
    target_h, target_w = image_size

    image = image.resize((target_w, target_h), resample=Image.BILINEAR)
    mask_image = Image.fromarray((union_mask * 255).astype(np.uint8), mode="L")
    mask_image = mask_image.resize((target_w, target_h), resample=Image.NEAREST)
    resized_mask = (np.asarray(mask_image, dtype=np.uint8) > 0).astype(np.float32)
    resized_instance_masks: list[np.ndarray] = []
    for instance_mask in instance_masks:
        instance_image = Image.fromarray((instance_mask * 255).astype(np.uint8), mode="L")
        instance_image = instance_image.resize((target_w, target_h), resample=Image.NEAREST)
        resized_instance_masks.append((np.asarray(instance_image, dtype=np.uint8) > 0).astype(np.float32))

    resized_boxes = resize_boxes(boxes, (original_h, original_w), (target_h, target_w))

    if horizontal_flip > 0.0 and random.random() < horizontal_flip:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
        resized_mask = np.fliplr(resized_mask).copy()
        resized_instance_masks = [np.fliplr(instance_mask).copy() for instance_mask in resized_instance_masks]
        resized_boxes = horizontal_flip_boxes(resized_boxes, target_w)

    return (
        image_to_tensor(image),
        mask_to_tensor(resized_mask),
        torch.from_numpy(resized_boxes),
        instance_masks_to_tensor(resized_instance_masks, (target_h, target_w)),
    )


GENERIC_SCENE_DATASET_KEY = "scene_forgery_coco"
LEGACY_SCENE_DATASET_KEY = "open" + "forensics" + "_coco"


class SceneForgeryCocoDataset(Dataset):
    def __init__(
        self,
        image_root: str,
        annotation_path: str,
        image_size: tuple[int, int],
        category_ids: list[int] | None = None,
        horizontal_flip: float = 0.0,
    ) -> None:
        self.image_root = Path(image_root)
        self.annotation_path = Path(annotation_path)
        self.image_size = image_size
        self.category_ids = set(category_ids or [])
        self.horizontal_flip = horizontal_flip
        self.samples = self._load_samples()

    def _load_samples(self) -> list[dict[str, Any]]:
        with self.annotation_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        images = {item["id"]: item for item in payload.get("images", [])}
        grouped_annotations: dict[int, list[dict[str, Any]]] = {image_id: [] for image_id in images}

        for annotation in payload.get("annotations", []):
            image_id = annotation["image_id"]
            if self.category_ids and annotation.get("category_id") not in self.category_ids:
                continue
            grouped_annotations.setdefault(image_id, []).append(annotation)

        return [
            {
                "image_id": image_id,
                "file_name": image_info["file_name"],
                "annotations": grouped_annotations.get(image_id, []),
            }
            for image_id, image_info in images.items()
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        image_path = self.image_root / sample["file_name"]
        image = load_rgb(image_path)
        width, height = image.size

        union_mask = np.zeros((height, width), dtype=np.uint8)
        boxes: list[np.ndarray] = []
        instance_masks: list[np.ndarray] = []

        for annotation in sample["annotations"]:
            if annotation.get("segmentation") is not None:
                instance_mask = segmentation_to_mask(annotation["segmentation"], (height, width))
            elif annotation.get("bbox") is not None:
                instance_box = xywh_to_xyxy(annotation["bbox"])
                instance_mask = box_mask_from_box(instance_box, (height, width))
            else:
                continue

            if instance_mask.sum() == 0:
                continue

            union_mask = np.maximum(union_mask, instance_mask)
            instance_masks.append(instance_mask)

            if annotation.get("bbox") is not None:
                boxes.append(xywh_to_xyxy(annotation["bbox"]))
            else:
                boxes.extend(union_box_from_mask(instance_mask))

        box_array = np.stack(boxes, axis=0).astype(np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
        image_tensor, mask_tensor, box_tensor, instance_mask_tensor = apply_transforms(
            image=image,
            union_mask=union_mask,
            boxes=box_array,
            instance_masks=instance_masks,
            image_size=self.image_size,
            horizontal_flip=self.horizontal_flip,
        )

        return {
            "image": image_tensor,
            "seg_mask": mask_tensor,
            "boxes": box_tensor,
            "instance_masks": instance_mask_tensor,
            "image_label": torch.tensor([1.0 if box_tensor.shape[0] > 0 else 0.0], dtype=torch.float32),
            "meta": {
                "image_id": sample["image_id"],
                "image_path": str(image_path),
                "original_size": (height, width),
            },
        }


class MaskManifestDataset(Dataset):
    def __init__(
        self,
        manifest_path: str,
        image_size: tuple[int, int],
        horizontal_flip: float = 0.0,
        fake_value_mode: str = "nonzero_is_fake",
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.image_size = image_size
        self.horizontal_flip = horizontal_flip
        self.fake_value_mode = fake_value_mode
        self.records = self._load_manifest()

    def _load_manifest(self) -> list[dict[str, str]]:
        records: list[dict[str, str]] = []
        suffix = self.manifest_path.suffix.lower()
        if suffix == ".jsonl":
            with self.manifest_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    records.append(json.loads(line))
            return records

        if suffix == ".csv":
            with self.manifest_path.open("r", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                records.extend(reader)
            return records

        raise ValueError("Manifest must be .jsonl or .csv")

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path)
        if candidate.is_absolute():
            return candidate
        return (self.manifest_path.parent / candidate).resolve()

    def _mask_to_binary(self, mask: np.ndarray) -> np.ndarray:
        if self.fake_value_mode == "zero_is_fake":
            return (mask == 0).astype(np.uint8)
        if self.fake_value_mode == "255_is_fake":
            return (mask == 255).astype(np.uint8)
        if self.fake_value_mode == "nonzero_is_fake":
            return (mask > 0).astype(np.uint8)
        raise ValueError(f"Unsupported fake_value_mode: {self.fake_value_mode}")

    def _build_meta(self, index: int, record: dict[str, Any], image_path: Path, mask_path: Path | None, mask_shape: tuple[int, ...]) -> dict[str, Any]:
        meta = {
            "image_id": index,
            "image_path": str(image_path),
            "mask_path": None if mask_path is None else str(mask_path),
            "original_size": mask_shape,
        }
        for key, value in record.items():
            if key in {"image_path", "mask_path", "image_label"}:
                continue
            meta[key] = value
        return meta

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        image_path = self._resolve_path(record["image_path"])
        raw_mask_path = record.get("mask_path")
        mask_path = self._resolve_path(raw_mask_path) if raw_mask_path else None

        image = load_rgb(image_path)
        if mask_path is not None and mask_path.exists():
            mask = np.asarray(load_mask(mask_path), dtype=np.uint8)
            binary_mask = self._mask_to_binary(mask)
        else:
            mask = np.zeros((image.size[1], image.size[0]), dtype=np.uint8)
            binary_mask = np.zeros_like(mask, dtype=np.uint8)
        boxes = union_box_from_mask(binary_mask)
        image_label_value = float(record.get("image_label", 1.0 if box_tensor_shape_from_boxes(boxes) > 0 else 0.0))
        instance_masks = [binary_mask] if binary_mask.sum() > 0 else []

        image_tensor, mask_tensor, box_tensor, instance_mask_tensor = apply_transforms(
            image=image,
            union_mask=binary_mask,
            boxes=boxes,
            instance_masks=instance_masks,
            image_size=self.image_size,
            horizontal_flip=self.horizontal_flip,
        )

        return {
            "image": image_tensor,
            "seg_mask": mask_tensor,
            "boxes": box_tensor,
            "instance_masks": instance_mask_tensor,
            "image_label": torch.tensor([image_label_value], dtype=torch.float32),
            "meta": self._build_meta(
                index=index,
                record=record,
                image_path=image_path,
                mask_path=mask_path,
                mask_shape=mask.shape,
            ),
        }


def box_tensor_shape_from_boxes(boxes: np.ndarray) -> int:
    if boxes.ndim == 2:
        return boxes.shape[0]
    return 0


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "images": torch.stack([sample["image"] for sample in batch], dim=0),
        "seg_masks": torch.stack([sample["seg_mask"] for sample in batch], dim=0),
        "boxes": [sample["boxes"] for sample in batch],
        "instance_masks": [sample["instance_masks"] for sample in batch],
        "image_labels": torch.stack([sample["image_label"] for sample in batch], dim=0),
        "metas": [sample["meta"] for sample in batch],
    }


def build_dataset(dataset_config: dict[str, Any]) -> Dataset:
    image_size = tuple(dataset_config["image_size"])
    dataset_type = dataset_config["type"]

    if dataset_type in {GENERIC_SCENE_DATASET_KEY, LEGACY_SCENE_DATASET_KEY}:
        return SceneForgeryCocoDataset(
            image_root=dataset_config["image_root"],
            annotation_path=dataset_config["annotation_path"],
            image_size=image_size,
            category_ids=dataset_config.get("category_ids"),
            horizontal_flip=float(dataset_config.get("horizontal_flip", 0.0)),
        )

    if dataset_type == "mask_manifest":
        return MaskManifestDataset(
            manifest_path=dataset_config["manifest_path"],
            image_size=image_size,
            horizontal_flip=float(dataset_config.get("horizontal_flip", 0.0)),
            fake_value_mode=dataset_config.get("fake_value_mode", "nonzero_is_fake"),
        )

    raise ValueError(f"Unsupported dataset type: {dataset_type}")


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    persistent_workers: bool = False,
    prefetch_factor: int | None = None,
) -> DataLoader:
    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": collate_batch,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        if prefetch_factor is not None and prefetch_factor > 0:
            loader_kwargs["prefetch_factor"] = prefetch_factor

    return DataLoader(
        **loader_kwargs,
    )
