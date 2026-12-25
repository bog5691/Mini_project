"""Turn the final ensemble into a deployment bundle for the app (SPEC Section 15).

bundle/
    model.pt            list of state dicts, one per ensemble member
    model_config.yaml   backbone, head, input size, normalisation, class names
    calibration.json    temperature, conformal thresholds, module rule cut-offs
    metrics.json        check on the held-out 10 % of the cells
    MODEL_CARD.md
    demo/               simulated modules made of held-out test cells
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from uncertainpv.calibrate import averaged_probs, fit_temperature
from uncertainpv.conformal import conformal_quantile, collected_mass, ordinal_order, ordinal_sets
from uncertainpv.modules_sim import (
    needs_review,
    severe_score,
    simulate_modules,
    tune_tau,
    tune_threshold,
    uncertain_share,
)

ALPHAS = (0.10, 0.05)
MAX_MISSED = (0.05, 0.10, 0.20)  # settings of rule R4
R2_MAX_MISSED = 0.05
VAL_MODULES = 2000  # simulated modules for tuning the cut-offs


def calibrate_bundle(
    head: str,
    val_logits: np.ndarray,
    val_levels: np.ndarray,
    calib_logits: np.ndarray,
    calib_levels: np.ndarray,
) -> dict:
    """All numbers the app needs besides the weights.

    Temperature and module cut-offs use the validation split, the conformal thresholds
    the calibration split. Logits have the shape (models, cells, outputs).
    """
    temperature = fit_temperature(head, val_logits, val_levels)
    val_probs = averaged_probs(head, val_logits, temperature)
    calib_probs = averaged_probs(head, calib_logits, temperature)

    before, _ = collected_mass(calib_probs, ordinal_order(calib_probs))
    scores = before[np.arange(len(calib_levels)), calib_levels]
    qhat = {f"{alpha:.2f}": conformal_quantile(scores, alpha) for alpha in ALPHAS}

    modules = simulate_modules(val_levels, VAL_MODULES, np.random.default_rng(0))
    truth = needs_review(val_levels, modules)
    suspicion = severe_score(val_probs, modules)
    return {
        "temperature": temperature,
        "qhat": qhat,
        "calib_size": len(calib_levels),
        "val_size": len(val_levels),
        "r2_tau": {
            alpha: tune_tau(
                uncertain_share(ordinal_sets(val_probs, q), modules), truth, R2_MAX_MISSED
            )
            for alpha, q in qhat.items()
        },
        "r4_threshold": {
            f"{missed:.2f}": tune_threshold(suspicion, truth, missed) for missed in MAX_MISSED
        },
    }


def write_bundle(
    out_dir: Path, weights: list[dict[str, torch.Tensor]], config: dict, calibration: dict
) -> None:
    """Write the three files that are needed for inference."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(weights, out_dir / "model.pt")
    (out_dir / "model_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (out_dir / "calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )
