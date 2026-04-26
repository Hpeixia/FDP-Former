from __future__ import annotations

from collections import defaultdict

import torch

from forgery_localization.losses import compute_losses
from forgery_localization.metrics import evaluate_outputs
from forgery_localization.utils import to_device


def average_metrics(metric_history: list[dict[str, float]]) -> dict[str, float]:
    if not metric_history:
        return {}
    sums: dict[str, float] = defaultdict(float)
    for metrics in metric_history:
        for key, value in metrics.items():
            sums[key] += float(value)
    return {key: value / len(metric_history) for key, value in sums.items()}


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_weights: dict[str, float],
    grad_clip_norm: float | None,
    use_amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
    log_interval: int = 0,
) -> dict[str, float]:
    model.train()
    history: list[dict[str, float]] = []
    amp_enabled = use_amp and device.type == "cuda"

    total_batches = len(dataloader)
    for step, batch in enumerate(dataloader, start=1):
        batch = to_device(batch, device)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            if hasattr(model, "compute_training_output_and_loss"):
                outputs, loss, loss_metrics = model.compute_training_output_and_loss(batch)
            else:
                outputs = model(batch["images"])
                loss, loss_metrics = compute_losses(outputs, batch, loss_weights)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Encountered non-finite loss at step {step}: {loss_metrics}")

        optimizer.zero_grad(set_to_none=True)
        if amp_enabled and scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        history.append(loss_metrics)
        if log_interval > 0 and (step % log_interval == 0 or step == total_batches):
            current = average_metrics(history[-min(len(history), log_interval) :])
            summary = " | ".join(f"{key}: {value:.4f}" for key, value in current.items())
            print(f"    step {step}/{total_batches} - {summary}", flush=True)

    return average_metrics(history)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    loss_weights: dict[str, float],
    mask_threshold: float,
    center_threshold: float,
    use_amp: bool = False,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    history: list[dict[str, float]] = []
    amp_enabled = use_amp and device.type == "cuda"

    for batch_index, batch in enumerate(dataloader, start=1):
        batch = to_device(batch, device)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(batch["images"])
            if hasattr(model, "compute_training_output_and_loss"):
                loss_metrics = {}
            else:
                _, loss_metrics = compute_losses(outputs, batch, loss_weights)
        eval_metrics = evaluate_outputs(
            model=model,
            outputs=outputs,
            batch=batch,
            mask_threshold=mask_threshold,
            center_threshold=center_threshold,
        )
        history.append({**loss_metrics, **eval_metrics})
        if max_batches is not None and batch_index >= max_batches:
            break

    return average_metrics(history)
