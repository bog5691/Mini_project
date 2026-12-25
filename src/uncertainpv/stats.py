"""Paired comparisons between experiments on identical splits (SPEC Section 10)."""

from __future__ import annotations

import numpy as np
from scipy import stats


def corrected_t_test(differences: np.ndarray, test_train_ratio: float) -> float:
    """Two-sided p-value of the Nadeau-Bengio corrected resampled t-test.

    The training sets of different folds overlap, so a normal paired t-test is too
    optimistic. The correction adds n_test / n_train to the variance factor.
    """
    n = len(differences)
    if np.all(differences == 0):
        return 1.0
    variance = np.var(differences, ddof=1) * (1 / n + test_train_ratio)
    t = np.mean(differences) / np.sqrt(variance)
    return float(2 * stats.t.sf(abs(t), df=n - 1))


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    """Two-sided exact McNemar p-value. Each cell must appear exactly once."""
    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    if only_a + only_b == 0:
        return 1.0
    return float(stats.binomtest(only_a, only_a + only_b, 0.5).pvalue)


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values, which allow for making several comparisons."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    scaled = p[order] * (len(p) - np.arange(len(p)))
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted
