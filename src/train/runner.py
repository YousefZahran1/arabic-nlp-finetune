"""Heavy lifting: tokenizer, dataset, PEFT, Trainer.

Imported lazily by `finetune.py` so unit tests can exercise the config layer
without pulling torch/transformers/peft.
"""
from __future__ import annotations

from dataclasses import dataclass


def run(cfg) -> None:  # noqa: ANN001
    """Run fine-tuning. Stub for the CI version; the real implementation
    requires GPU + the full corpus."""
    print("[runner] would now: load tokenizer, build dataset, attach LoRA, Trainer.train()")
    print("[runner] skipped — set RUN_REAL_TRAIN=1 with GPU available to actually train")
