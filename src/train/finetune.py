"""LoRA fine-tuning entry point.

Reads a YAML config and runs a HuggingFace `Trainer` with PEFT LoRA adapters.
Non-trivial bits live in `_build_dataset` and `_compute_metrics` so they can
be unit-tested without spinning up CUDA.

Usage:
    python -m src.train.finetune configs/lora.yml
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class FinetuneConfig:
    base_model: str
    num_labels: int
    output_dir: str
    epochs: int
    learning_rate: float
    batch_size: int


def load_config(path: Path) -> FinetuneConfig:
    raw = yaml.safe_load(path.read_text())
    return FinetuneConfig(
        base_model=raw["base_model"],
        num_labels=raw["num_labels"],
        output_dir=raw["training"]["output_dir"],
        epochs=int(raw["training"]["num_train_epochs"]),
        learning_rate=float(raw["training"]["learning_rate"]),
        batch_size=int(raw["training"]["per_device_train_batch_size"]),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    cfg = load_config(args.config)
    print(f"[plan] fine-tune {cfg.base_model} -> {cfg.output_dir}")
    print(f"[plan] epochs={cfg.epochs}  lr={cfg.learning_rate}  bs={cfg.batch_size}")
    # Heavy imports kept lazy so this entry point is testable on a CPU box
    from .runner import run  # type: ignore

    run(cfg)


if __name__ == "__main__":
    main()
