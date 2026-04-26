from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from forgery_localization.config import load_config
from forgery_localization.data import build_dataloader, build_dataset
from forgery_localization.engine import evaluate, train_one_epoch
from forgery_localization.model import build_model
from forgery_localization.utils import (
    append_jsonl,
    ensure_dir,
    format_metrics,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    set_seed,
)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    scheduler_config: dict,
) -> torch.optim.lr_scheduler.LRScheduler:
    # Keep scheduler construction explicit so release users can swap policies easily.
    scheduler_name = scheduler_config.get("name", "cosine")
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=max(epochs, 1),
            eta_min=float(scheduler_config.get("min_lr", 1.0e-6)),
        )
    raise ValueError(f"Unsupported scheduler: {scheduler_name}")


def maybe_adjust_scheduler_after_resume(
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epochs: int,
    scheduler_config: dict,
) -> bool:
    if not bool(scheduler_config.get("override_t_max_on_resume", False)):
        return False

    if hasattr(scheduler, "T_max"):
        scheduler.T_max = max(int(epochs), 1)
    if hasattr(scheduler, "eta_min") and "min_lr" in scheduler_config:
        scheduler.eta_min = float(scheduler_config.get("min_lr", scheduler.eta_min))
    return True


def build_selection_score(
    val_metrics: dict[str, float],
    selection_config: dict | None = None,
) -> float:
    selection_config = selection_config or {}
    custom_weights = selection_config.get("weights")
    if isinstance(custom_weights, dict) and custom_weights:
        return float(
            sum(float(weight) * float(val_metrics.get(metric_name, 0.0)) for metric_name, weight in custom_weights.items())
        )

    # Prefer localization-heavy metrics when the model exposes instance predictions.
    if "instance_mask_iou" in val_metrics or "instance_recall" in val_metrics:
        return (
            0.45 * float(val_metrics.get("mask_iou", 0.0))
            + 0.25 * float(val_metrics.get("instance_mask_iou", 0.0))
            + 0.20 * float(val_metrics.get("box_recall", 0.0))
            + 0.10 * float(val_metrics.get("instance_recall", 0.0))
        )
    return float(val_metrics.get("mask_iou", 0.0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint to resume from.")
    args = parser.parse_args()

    config = load_config(args.config)
    runtime = config["runtime"]
    optimization = config["optimization"]
    project = config["project"]
    output_dir = ensure_dir(project["output_dir"])

    set_seed(int(runtime.get("seed", 42)))
    device = resolve_device(runtime.get("device", "auto"))
    use_amp = bool(runtime.get("amp", False))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = bool(runtime.get("cudnn_benchmark", True))

    train_dataset = build_dataset(config["datasets"]["train"])
    val_dataset = build_dataset(config["datasets"]["val"])

    train_batch_size = int(optimization["batch_size"])
    val_batch_size = int(optimization.get("val_batch_size", train_batch_size))
    train_num_workers = int(optimization.get("train_num_workers", optimization.get("num_workers", 0)))
    val_num_workers = int(optimization.get("val_num_workers", optimization.get("num_workers", 0)))
    persistent_workers = bool(optimization.get("persistent_workers", False))
    prefetch_factor_raw = optimization.get("prefetch_factor")
    prefetch_factor = None if prefetch_factor_raw is None else int(prefetch_factor_raw)

    # Train/val loaders are kept separate because visualization-oriented datasets
    # often use different augmentation or worker settings across splits.
    train_loader = build_dataloader(
        dataset=train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=train_num_workers,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )
    val_loader = build_dataloader(
        dataset=val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=val_num_workers,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )

    # The model factory resolves the concrete detector/segmenter from config["model"].
    model = build_model(config["model"], loss_config=config.get("loss", {})).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(optimization["learning_rate"]),
        weight_decay=float(optimization.get("weight_decay", 0.0)),
    )
    scheduler = build_scheduler(optimizer, int(optimization["epochs"]), config.get("scheduler", {}))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp and device.type == "cuda")
    selection_config = config.get("selection", {})
    initialization_config = config.get("initialization", {})

    best_score = float("-inf")
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
            if maybe_adjust_scheduler_after_resume(scheduler, int(optimization["epochs"]), config.get("scheduler", {})):
                print(f"Adjusted scheduler horizon to total epochs: {optimization['epochs']}")
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_score = float(checkpoint.get("best_score", best_score))
    else:
        initial_weights = initialization_config.get("weights")
        if initial_weights:
            load_checkpoint(initial_weights, model, map_location=device)
            print(f"Initialized model weights from: {initial_weights}")

    metrics_path = output_dir / "metrics.jsonl"
    last_path = output_dir / "last.pt"
    best_path = output_dir / "best.pt"
    loss_weights = config.get("loss", {})
    eval_mask_threshold = float(selection_config.get("mask_threshold", config["model"].get("mask_threshold", 0.5)))
    eval_center_threshold = float(selection_config.get("center_threshold", config["model"].get("center_threshold", 0.35)))

    for epoch in range(start_epoch, int(optimization["epochs"])):
        # One epoch alternates between optimization on the training split and
        # score-based checkpoint selection on the validation split.
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            loss_weights=loss_weights,
            grad_clip_norm=float(optimization.get("grad_clip_norm", 0.0)),
            use_amp=use_amp,
            scaler=scaler,
            log_interval=int(optimization.get("log_interval", 100)),
        )
        val_metrics = evaluate(
            model=model,
            dataloader=val_loader,
            device=device,
            loss_weights=loss_weights,
            mask_threshold=eval_mask_threshold,
            center_threshold=eval_center_threshold,
            use_amp=use_amp,
        )
        scheduler.step()

        payload = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "lr": optimizer.param_groups[0]["lr"],
        }
        score = build_selection_score(val_metrics, selection_config=selection_config)
        payload["selection_score"] = score
        append_jsonl(metrics_path, payload)
        save_checkpoint(last_path, model, optimizer, scheduler, epoch, best_score, config)
        if score >= best_score:
            best_score = score
            save_checkpoint(best_path, model, optimizer, scheduler, epoch, best_score, config)

        print(f"Epoch {epoch + 1}/{optimization['epochs']}")
        print(f"  train: {format_metrics(train_metrics)}")
        print(f"  val:   {format_metrics(val_metrics)}")
        print(f"  selection_score: {score:.4f}")

    print(f"Training finished. Best validation selection score: {best_score:.4f}")
    print(f"Artifacts saved to: {output_dir}")


if __name__ == "__main__":
    main()
