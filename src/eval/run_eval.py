"""Eval with bootstrap confidence intervals on macro-F1.

Usage:
    python -m src.eval.run_eval data/test.parquet --predictions data/preds.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def bootstrap_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n: int = 1000, seed: int = 7) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    point = float(f1_score(y_true, y_pred, average="macro"))
    scores: list[float] = []
    idx = np.arange(len(y_true))
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        scores.append(f1_score(y_true[s], y_pred[s], average="macro"))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return point, float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("test_parquet", type=Path)
    ap.add_argument("--predictions", type=Path, required=True)
    args = ap.parse_args()

    test = pd.read_parquet(args.test_parquet)
    preds = pd.read_parquet(args.predictions)
    df = test.merge(preds, on="id", how="inner", suffixes=("", "_pred"))

    f1, lo, hi = bootstrap_macro_f1(df["label"].to_numpy(), df["pred"].to_numpy())
    print(f"macro_f1 = {f1:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  n={len(df)}")


if __name__ == "__main__":
    main()
