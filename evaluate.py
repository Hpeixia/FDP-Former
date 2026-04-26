from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from forgery_localization.config import load_config
from forgery_localization.data import build_dataloader, build_dataset
from forgery_localization.engine import evaluate
from forgery_localization.model import build_model
from forgery_localization.utils import format_metrics, load_checkpoint, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path.")
    parser.add_argument("--max-batches", type=int, default=None, help="Optionally limit evaluation batches.")
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device(config["runtime"].get("device", "auto"))
    use_amp = bool(config["runtime"].get("amp", False))
    optimization = config["optimization"]
    batch_size = int(optimization.get("val_batch_size", optimization["batch_size"]))
    num_workers = int(optimization.get("val_num_workers", optimization.get("num_workers", 0)))
    persistent_workers = bool(optimization.get("persistent_workers", False))
    prefetch_factor_raw = optimization.get("prefetch_factor")
    prefetch_factor = None if prefetch_factor_raw is None else int(prefetch_factor_raw)

    # Evaluation uses the validation split definition from the same config file
    # so preprocessing stays aligned with training-time settings.
    dataset = build_dataset(config["datasets"]["val"])
    dataloader = build_dataloader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )

    model = build_model(config["model"]).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)

    # Thresholds are passed through the public decode/eval path instead of being
    # hard-coded inside the script.
    metrics = evaluate(
        model=model,
        dataloader=dataloader,
        device=device,
        loss_weights=config.get("loss", {}),
        mask_threshold=float(config["model"].get("mask_threshold", 0.5)),
        center_threshold=float(config["model"].get("center_threshold", 0.35)),
        use_amp=use_amp,
        max_batches=args.max_batches,
    )
    print(format_metrics(metrics))


if __name__ == "__main__":
    main()
