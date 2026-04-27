import numpy as np

from src.eval.run_eval import bootstrap_macro_f1


def test_perfect_predictions_give_f1_one():
    y = np.array([0, 1, 2, 1, 0, 2])
    p, lo, hi = bootstrap_macro_f1(y, y, n=200)
    assert abs(p - 1.0) < 1e-9
    assert lo <= p <= hi


def test_random_predictions_have_low_f1():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, size=1000)
    pred = rng.integers(0, 3, size=1000)
    p, lo, hi = bootstrap_macro_f1(y, pred, n=200)
    # Random labels on 3 classes: macro-F1 around 0.33
    assert 0.2 < p < 0.45
    assert lo < p < hi
