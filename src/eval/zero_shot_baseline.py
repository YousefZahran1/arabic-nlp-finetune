"""Zero-shot baseline for Arabic sentiment using a pretrained multilingual model.

Establishes a "before fine-tuning" number we can later beat. Uses
`facebook/xnli-multilingual` as a zero-shot NLI classifier — works on Arabic
without any training, no GPU needed (~500MB download, runs CPU in seconds).

Usage:
    python -m src.eval.zero_shot_baseline data/seed_corpus.jsonl

Writes a CSV of predictions to `predictions/zero_shot_{date}.csv` and prints
macro-F1 with bootstrap CI.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}
ID_BY_NAME = {v: k for k, v in LABEL_NAMES.items()}


def load_seed(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("seed_path", type=Path)
    ap.add_argument("--model", default="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
    args = ap.parse_args()

    df = load_seed(args.seed_path)
    print(f"Loaded {len(df)} examples.")

    from transformers import pipeline  # type: ignore

    clf = pipeline(
        "zero-shot-classification",
        model=args.model,
        device=-1,  # CPU
    )

    candidate_labels = ["إيجابي", "محايد", "سلبي"]  # positive / neutral / negative in Arabic
    label_map = {"إيجابي": "positive", "محايد": "neutral", "سلبي": "negative"}

    preds: list[int] = []
    for text in df["text"]:
        out = clf(text, candidate_labels=candidate_labels, multi_label=False)
        # `out["labels"][0]` is the highest-scoring class
        en_label = label_map[out["labels"][0]]
        preds.append(ID_BY_NAME[en_label])

    df["pred"] = preds
    out_dir = Path("predictions")
    out_dir.mkdir(exist_ok=True)
    out_csv = out_dir / f"zero_shot_{datetime.now(timezone.utc).strftime('%Y%m%d')}.csv"
    df.to_csv(out_csv, index=False)

    # macro F1 + bootstrap CI
    from .run_eval import bootstrap_macro_f1  # type: ignore

    f1, lo, hi = bootstrap_macro_f1(df["label"].to_numpy(), df["pred"].to_numpy(), n=500)
    print(f"\nZero-shot baseline:")
    print(f"  macro_F1 = {f1:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  n={len(df)}")
    print(f"  predictions: {out_csv}")
    print(
        "\nThis is the number to beat with fine-tuning.\n"
        "Anything <0.50 means seed corpus is too small / labels too noisy — gather more data first."
    )


if __name__ == "__main__":
    main()
