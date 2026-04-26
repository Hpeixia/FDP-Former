from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from torch.utils.data import ConcatDataset, Dataset, Subset

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from forgery_localization.config import load_config
from forgery_localization.data import build_dataloader, build_dataset
from forgery_localization.model import build_model, upsample_and_concat
from forgery_localization.utils import ensure_dir, load_checkpoint, resolve_device, set_seed, to_device

REAL_COLOR = "#7b2cbf"
FAKE_COLOR = "#f4c430"
FIG_BG = "#ffffff"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export per-model t-SNE visualizations."
    )
    parser.add_argument(
        "--output_dir",
        default=str(ROOT / "outputs" / "tsne_visuals"),
        help="Directory for exported figures.",
    )
    parser.add_argument(
        "--spec_json",
        required=True,
        help="JSON file describing model labels, config paths, and checkpoint paths.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--target_per_class", type=int, default=1000)
    parser.add_argument("--perplexity", type=float, default=36.0)
    return parser.parse_args()


def load_model_specs(spec_json: str | Path) -> list[dict[str, object]]:
    spec_path = Path(spec_json)
    with spec_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    specs: list[dict[str, object]] = []
    for key, value in payload.items():
        specs.append(
            {
                "name": key,
                "title": value["label"],
                "config_path": Path(value["config"]),
                "checkpoint_path": Path(value["checkpoint"]),
            }
        )
    return specs


def dataset_labels(dataset: Dataset) -> list[int]:
    samples = getattr(dataset, "samples", None)
    if samples is None:
        raise AttributeError("Dataset must expose a 'samples' collection for label extraction.")
    labels: list[int] = []
    for sample in samples:
        labels.append(1 if len(sample.get("annotations", [])) > 0 else 0)
    return labels


def build_balanced_subset_indices(
    train_dataset: Dataset,
    val_dataset: Dataset,
    target_per_class: int,
    seed: int,
) -> tuple[ConcatDataset, list[int], list[int], dict[str, int]]:
    merged = ConcatDataset([train_dataset, val_dataset])
    train_labels = dataset_labels(train_dataset)
    val_labels = dataset_labels(val_dataset)
    labels = train_labels + val_labels
    real_indices = [idx for idx, label in enumerate(labels) if label == 0]
    fake_indices = [idx for idx, label in enumerate(labels) if label == 1]

    rng = np.random.default_rng(seed)
    max_per_class = min(target_per_class, len(real_indices), len(fake_indices))
    if max_per_class <= 0:
        raise RuntimeError("Balanced subset construction failed because one class is empty.")

    selected_real = rng.choice(real_indices, size=max_per_class, replace=False).tolist()
    selected_fake = rng.choice(fake_indices, size=max_per_class, replace=False).tolist()
    selected_indices = selected_real + selected_fake
    rng.shuffle(selected_indices)
    selected_labels = [labels[index] for index in selected_indices]

    summary = {
        "requested_per_class": int(target_per_class),
        "available_real": int(len(real_indices)),
        "available_fake": int(len(fake_indices)),
        "used_real": int(max_per_class),
        "used_fake": int(max_per_class),
        "total_used": int(len(selected_indices)),
    }
    return merged, selected_indices, selected_labels, summary


def pool_feature_map(tensor: torch.Tensor) -> torch.Tensor:
    return F.adaptive_avg_pool2d(tensor, output_size=1).flatten(1)


def collect_raw_input_embeddings(
    subset_dataset: Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    dataloader = build_dataloader(
        dataset=subset_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=False,
        prefetch_factor=None,
    )
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in dataloader:
            batch = to_device(batch, device)
            pooled = F.adaptive_avg_pool2d(batch["images"], output_size=(16, 16)).flatten(1)
            chunks.append(pooled.detach().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def extract_features_for_model(model: torch.nn.Module, images: torch.Tensor, model_name: str) -> torch.Tensor:
    if model_name == "face_xray":
        features, residual = model.backbone(images)
        pyramids = model.fpn(features)
        edge = model.edge_proj(F.interpolate(residual, size=pyramids[0].shape[-2:], mode="bilinear", align_corners=False))
        fused = upsample_and_concat(pyramids + [edge])
        return pool_feature_map(fused)

    if model_name == "blendmask":
        pyramids = model.fpn(model.backbone(images))
        fused = upsample_and_concat(pyramids)
        return pool_feature_map(fused)

    if model_name == "mask2former":
        pyramids = model.fpn(model.backbone(images))
        fused = upsample_and_concat(pyramids)
        mask_features = model.mask_feature(fused)
        return pool_feature_map(mask_features)

    if model_name == "fdp_former":
        pyramids = model.fpn(model.backbone(images))
        prior = model.high_pass(images)
        prior_p2 = model.prior_proj(F.interpolate(prior, size=pyramids[0].shape[-2:], mode="bilinear", align_corners=False))
        fused = upsample_and_concat(pyramids + [prior_p2])
        mask_features = model.mask_feature(fused)
        return pool_feature_map(mask_features)

    if model_name == "mask_rcnn":
        image_list = [image for image in images]
        transformed, _ = model.detector.transform(image_list, None)
        backbone_features = model.detector.backbone(transformed.tensors)
        if isinstance(backbone_features, torch.Tensor):
            return pool_feature_map(backbone_features)
        ordered = [pool_feature_map(backbone_features[key]) for key in sorted(backbone_features.keys())]
        return torch.cat(ordered, dim=1)

    raise ValueError(f"Unsupported model for feature extraction: {model_name}")


def collect_embeddings(
    spec: dict[str, object],
    subset_dataset: Dataset,
    labels: list[int],
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    config = load_config(spec["config_path"])
    model_config = dict(config["model"])
    model_config["pretrained_backbone"] = False
    model = build_model(model_config).to(device)
    load_checkpoint(spec["checkpoint_path"], model, map_location=device)
    model.eval()

    dataloader = build_dataloader(
        dataset=subset_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=False,
        prefetch_factor=None,
    )

    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in dataloader:
            batch = to_device(batch, device)
            features = extract_features_for_model(model, batch["images"], str(spec["name"]))
            chunks.append(features.detach().cpu().numpy())

    embeddings = np.concatenate(chunks, axis=0)
    if embeddings.shape[0] != len(labels):
        raise RuntimeError(f"Feature count mismatch for {spec['title']}: {embeddings.shape[0]} vs {len(labels)}")
    return embeddings


def compute_tsne(embeddings: np.ndarray, seed: int, perplexity: float) -> np.ndarray:
    scaled = StandardScaler().fit_transform(embeddings)
    perplexity = min(perplexity, max(5.0, float((scaled.shape[0] - 1) // 3)))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=seed,
        max_iter=1500,
        metric="euclidean",
    )
    return tsne.fit_transform(scaled)


def compute_pca(embeddings: np.ndarray) -> np.ndarray:
    scaled = StandardScaler().fit_transform(embeddings)
    return PCA(n_components=2, random_state=42).fit_transform(scaled)


def render_embedding(output_path: Path, coordinates: np.ndarray, labels: Iterable[int], title: str) -> None:
    labels_array = np.asarray(list(labels), dtype=np.int64)
    real_coords = coordinates[labels_array == 0]
    fake_coords = coordinates[labels_array == 1]

    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=260, facecolor=FIG_BG)
    ax.set_facecolor(FIG_BG)

    ax.scatter(
        real_coords[:, 0],
        real_coords[:, 1],
        s=72,
        c=REAL_COLOR,
        alpha=0.95,
        edgecolors="none",
        zorder=3,
    )
    ax.scatter(
        fake_coords[:, 0],
        fake_coords[:, 1],
        s=72,
        c=FAKE_COLOR,
        alpha=0.92,
        edgecolors="none",
        zorder=3,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.margins(0.08)
    plt.tight_layout(pad=1.0)
    fig.savefig(output_path, bbox_inches="tight", facecolor=FIG_BG)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = ensure_dir(args.output_dir)
    device = resolve_device(args.device)
    model_specs = load_model_specs(args.spec_json)

    base_config = load_config(model_specs[0]["config_path"])
    train_dataset = build_dataset(base_config["datasets"]["train"])
    val_dataset = build_dataset(base_config["datasets"]["val"])
    if not hasattr(train_dataset, "samples") or not hasattr(val_dataset, "samples"):
        raise TypeError("This script expects datasets that expose a 'samples' attribute for both train and validation splits.")

    merged_dataset, selected_indices, selected_labels, subset_summary = build_balanced_subset_indices(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        target_per_class=args.target_per_class,
        seed=args.seed,
    )
    subset_dataset = Subset(merged_dataset, selected_indices)

    all_results: dict[str, dict[str, object]] = {
        "subset_summary": subset_summary,
        "models": {},
    }

    (output_dir / "selected_indices.json").write_text(
        json.dumps({"indices": selected_indices, "labels": selected_labels}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    raw_embeddings = collect_raw_input_embeddings(
        subset_dataset=subset_dataset,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    raw_pca_coordinates = compute_pca(raw_embeddings)
    raw_tsne_coordinates = compute_tsne(raw_embeddings, seed=args.seed, perplexity=args.perplexity)
    np.save(output_dir / "original_input_embeddings.npy", raw_embeddings)
    np.save(output_dir / "original_input_pca.npy", raw_pca_coordinates)
    np.save(output_dir / "original_input_tsne.npy", raw_tsne_coordinates)
    render_embedding(
        output_path=output_dir / "original_input_pca.png",
        coordinates=raw_pca_coordinates,
        labels=selected_labels,
        title="Original Distribution",
    )
    render_embedding(
        output_path=output_dir / "original_input_tsne.png",
        coordinates=raw_tsne_coordinates,
        labels=selected_labels,
        title="Original Distribution",
    )
    all_results["models"]["original_input"] = {
        "title": "Original Distribution",
        "pca_figure_path": str(output_dir / "original_input_pca.png"),
        "figure_path": str(output_dir / "original_input_tsne.png"),
        "embedding_path": str(output_dir / "original_input_embeddings.npy"),
        "pca_path": str(output_dir / "original_input_pca.npy"),
        "tsne_path": str(output_dir / "original_input_tsne.npy"),
    }

    for spec in model_specs:
        print(f"Extracting features for {spec['title']} ...")
        embeddings = collect_embeddings(
            spec=spec,
            subset_dataset=subset_dataset,
            labels=selected_labels,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        pca_coordinates = compute_pca(embeddings)
        coordinates = compute_tsne(embeddings, seed=args.seed, perplexity=args.perplexity)

        np.save(output_dir / f"{spec['name']}_embeddings.npy", embeddings)
        np.save(output_dir / f"{spec['name']}_pca.npy", pca_coordinates)
        np.save(output_dir / f"{spec['name']}_tsne.npy", coordinates)
        render_embedding(
            output_path=output_dir / f"{spec['name']}_pca.png",
            coordinates=pca_coordinates,
            labels=selected_labels,
            title=f"{spec['title']} (Before Clustering)",
        )
        render_embedding(
            output_path=output_dir / f"{spec['name']}_tsne.png",
            coordinates=coordinates,
            labels=selected_labels,
            title=str(spec["title"]),
        )

        all_results["models"][str(spec["name"])] = {
            "title": str(spec["title"]),
            "pca_figure_path": str(output_dir / f"{spec['name']}_pca.png"),
            "figure_path": str(output_dir / f"{spec['name']}_tsne.png"),
            "embedding_path": str(output_dir / f"{spec['name']}_embeddings.npy"),
            "pca_path": str(output_dir / f"{spec['name']}_pca.npy"),
            "tsne_path": str(output_dir / f"{spec['name']}_tsne.npy"),
        }

    (output_dir / "summary.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved per-model t-SNE visualizations to: {output_dir}")


if __name__ == "__main__":
    main()
