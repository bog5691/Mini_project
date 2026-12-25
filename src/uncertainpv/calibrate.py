"""Temperature scaling (SPEC Section 8; Guo et al., 2017)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from uncertainpv.metrics import nll
from uncertainpv.models import outputs_to_probs

T_MIN, T_MAX = 0.05, 20.0


def averaged_probs(head: str, logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Divide logits (M, N, K) by T, convert to probabilities, average over the M models.

    M is 1 for a single model, 20 for MC-Dropout and 5 for the ensemble. For CORAL the
    division happens before the sigmoid.
    """
    probs = outputs_to_probs(head, logits / temperature)
    if probs is None:
        raise ValueError(f"Head {head!r} has no class probabilities")
    return probs.mean(axis=0)


def fit_temperature(head: str, val_logits: np.ndarray, val_levels: np.ndarray) -> float:
    """The T > 0 with the lowest NLL of the averaged probabilities.

    Call this with VALIDATION data only, never with calibration or test data.
    """
    result = minimize_scalar(
        lambda log_t: nll(val_levels, averaged_probs(head, val_logits, np.exp(log_t))),
        bounds=(np.log(T_MIN), np.log(T_MAX)),
        method="bounded",
        options={"xatol": 1e-4},
    )
    return float(np.exp(result.x))
