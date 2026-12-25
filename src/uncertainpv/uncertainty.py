"""Single model, MC-Dropout and deep ensemble predictions, and uncertainty scores.

Everything is computed from the saved preds.npz files, without retraining.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from uncertainpv.calibrate import averaged_probs, fit_temperature
from uncertainpv.data import NUM_FOLDS
from uncertainpv.experiments import (
    ENSEMBLE_SIZE,
    STAGE_B_SEEDS,
    config_by_name,
    member_name,
    run_dir,
)
from uncertainpv.metrics import nll

METHODS = ["single", "mc_dropout", "ensemble"]


@dataclass(frozen=True)
class Predictions:
    """Averaged class probabilities for the cells of one part of one split."""

    ids: np.ndarray  # (N,)
    levels: np.ndarray  # (N,), true level
    probs: np.ndarray  # (N, 4)


def load_logits(
    name: str, method: str, seed: int, fold: int, part: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell ids, true levels and logits of shape (models or passes, N, outputs)."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}, expected one of {METHODS}")
    members = range(ENSEMBLE_SIZE) if method == "ensemble" else [0]
    key = f"{part}_mc_logits" if method == "mc_dropout" else f"{part}_logits"
    ids, levels, logits = None, None, []
    for member in members:
        path = run_dir(member_name(name, member), seed, fold) / "preds.npz"
        with np.load(path) as preds:
            if ids is None:
                ids, levels = preds[f"{part}_ids"], preds[f"{part}_level"]
            elif not np.array_equal(ids, preds[f"{part}_ids"]):
                raise ValueError(f"{path} was made with a different split")
            logits.append(preds[key])
    stacked = logits[0] if method == "mc_dropout" else np.stack(logits)
    return ids, levels, stacked


@lru_cache(maxsize=None)
def temperature(name: str, method: str, seed: int, fold: int) -> float:
    """Temperature of one run, fitted on its validation split only."""
    _, levels, logits = load_logits(name, method, seed, fold, "val")
    return fit_temperature(config_by_name(name).head, logits, levels)


def predictions(
    name: str, method: str, seed: int, fold: int, part: str, scaled: bool
) -> Predictions:
    """Probabilities of one run, with or without temperature scaling."""
    ids, levels, logits = load_logits(name, method, seed, fold, part)
    t = temperature(name, method, seed, fold) if scaled else 1.0
    return Predictions(ids, levels, averaged_probs(config_by_name(name).head, logits, t))


def probs_to_level(head: str, probs: np.ndarray) -> np.ndarray:
    """Predicted level from class probabilities, with the same rule as in training.

    CORAL: the number of thresholds with P(level > m) > 0.5. Others: most likely level.
    """
    if head == "coral":
        above = np.stack([probs[:, m:].sum(axis=1) for m in (1, 2, 3)], axis=1)
        return (above > 0.5).sum(axis=1)
    return probs.argmax(axis=1)


def entropy(probs: np.ndarray) -> np.ndarray:
    """Predictive entropy per cell in nats: 0 = certain, log(4) = 1.39 = no idea."""
    return -(probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=1)


def one_minus_max(probs: np.ndarray) -> np.ndarray:
    """Second uncertainty score: 1 - highest class probability."""
    return 1 - probs.max(axis=1)


def select_method(name: str) -> tuple[str, bool]:
    """Method and scaling with the lowest mean VALIDATION NLL, for use in later phases."""
    scores = {
        (method, scaled): np.mean(
            [
                nll(val.levels, val.probs)
                for seed in STAGE_B_SEEDS
                for fold in range(NUM_FOLDS)
                for val in [predictions(name, method, seed, fold, "val", scaled)]
            ]
        )
        for method in METHODS
        for scaled in (False, True)
    }
    return min(scores, key=scores.get)
