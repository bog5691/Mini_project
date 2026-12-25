"""Evaluation metrics (SPEC Section 10)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    recall_score,
    roc_auc_score,
)

from uncertainpv.data import NUM_LEVELS

LEVELS = list(range(NUM_LEVELS))
DEFECTIVE_FROM = 2  # binary task: defective = level >= 2
ECE_BINS = 15


def qwk(true: np.ndarray, pred: np.ndarray) -> float:
    """Quadratic weighted kappa."""
    return float(cohen_kappa_score(true, pred, labels=LEVELS, weights="quadratic"))


def ordinal_mae(true: np.ndarray, pred: np.ndarray) -> float:
    """Mean absolute error in levels."""
    return float(np.mean(np.abs(true - pred)))


def nll(true: np.ndarray, probs: np.ndarray) -> float:
    """Mean negative log-likelihood of the true level (natural log)."""
    p_true = probs[np.arange(len(true)), true]
    return float(-np.log(np.clip(p_true, 1e-12, None)).mean())


def brier(true: np.ndarray, probs: np.ndarray) -> float:
    """Multiclass Brier score: squared error summed over the levels (0 to 2), mean over cells."""
    return float(np.mean(np.sum((probs - np.eye(NUM_LEVELS)[true]) ** 2, axis=1)))


def reliability_bins(true: np.ndarray, probs: np.ndarray) -> dict[str, np.ndarray]:
    """Cells, mean confidence and accuracy per equal-width bin (NaN if a bin is empty).

    Confidence is the highest class probability, so accuracy here is that of the most
    likely level. For CORAL that can differ from the graded level.
    """
    confidence, correct = probs.max(axis=1), probs.argmax(axis=1) == true
    index = np.clip(np.ceil(confidence * ECE_BINS).astype(int) - 1, 0, ECE_BINS - 1)
    count = np.bincount(index, minlength=ECE_BINS)
    with np.errstate(invalid="ignore"):
        return {
            "count": count,
            "confidence": np.bincount(index, confidence, ECE_BINS) / count,
            "accuracy": np.bincount(index, correct, ECE_BINS) / count,
        }


def ece(true: np.ndarray, probs: np.ndarray) -> float:
    """Expected calibration error."""
    bins = reliability_bins(true, probs)
    gaps = np.nan_to_num(np.abs(bins["accuracy"] - bins["confidence"]))
    return float(np.sum(bins["count"] * gaps) / len(true))


def ece_floor(probs: np.ndarray, trials: int = 200) -> float:
    """ECE that perfectly calibrated predictions would get by chance.

    With few cells per bin ECE is never 0. Here "correct" is drawn with exactly the
    stated confidence, so everything that remains is sampling noise.
    """
    rng = np.random.default_rng(0)
    confidence = probs.max(axis=1)
    index = np.clip(np.ceil(confidence * ECE_BINS).astype(int) - 1, 0, ECE_BINS - 1)
    errors = (rng.random((trials, len(confidence))) < confidence) - confidence
    per_bin = np.stack([errors[:, index == b].sum(axis=1) for b in range(ECE_BINS)])
    return float(np.abs(per_bin).sum(axis=0).mean() / len(confidence))


def grading_metrics(
    true: np.ndarray, pred: np.ndarray, defect_score: np.ndarray
) -> dict[str, float]:
    """All point-prediction metrics.

    defect_score is any score that rises with severity; it is used for the binary
    ROC-AUC: P(level >= 2), or for the `reg` head the raw output, which is not a
    probability.
    """
    recalls = recall_score(true, pred, labels=LEVELS, average=None, zero_division=0)
    true_bin, pred_bin = true >= DEFECTIVE_FROM, pred >= DEFECTIVE_FROM
    return {
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(
            f1_score(true, pred, labels=LEVELS, average="macro", zero_division=0)
        ),
        "qwk": qwk(true, pred),
        "mae": ordinal_mae(true, pred),
        "binary_accuracy": float(accuracy_score(true_bin, pred_bin)),
        "binary_f1": float(f1_score(true_bin, pred_bin, zero_division=0)),
        "binary_auc": float(roc_auc_score(true_bin, defect_score)),
        **{f"recall_level{k}": float(recalls[k]) for k in LEVELS},
    }
