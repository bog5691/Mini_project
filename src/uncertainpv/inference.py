"""Load a deployment bundle and grade cell images on the CPU."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from uncertainpv.calibrate import averaged_probs
from uncertainpv.conformal import ordinal_sets
from uncertainpv.data import resize_images
from uncertainpv.metrics import DEFECTIVE_FROM
from uncertainpv.models import build_model
from uncertainpv.uncertainty import entropy, probs_to_level

BATCH_SIZE = 32


@dataclass(frozen=True)
class CellResults:
    """Everything the app shows. Row i is the same cell in every array."""

    probs: np.ndarray  # (N, 4)
    grades: np.ndarray  # (N,), predicted level
    sets: np.ndarray  # (N, 4), True = level is in the prediction set

    @property
    def entropy(self) -> np.ndarray:
        return entropy(self.probs)

    @property
    def max_prob(self) -> np.ndarray:
        return self.probs.max(axis=1)

    @property
    def severe_prob(self) -> np.ndarray:
        return self.probs[:, DEFECTIVE_FROM:].sum(axis=1)

    @property
    def uncertain(self) -> np.ndarray:
        """More than one level in the prediction set."""
        return self.sets.sum(axis=1) > 1


@dataclass(frozen=True)
class Bundle:
    """A loaded ensemble with its calibration."""

    models: list[nn.Module]
    config: dict
    calibration: dict

    def to_input(self, cells: np.ndarray) -> torch.Tensor:
        """uint8 cells (N, H, W) to normalised network input (N, 1, size, size)."""
        resized = resize_images(cells, self.config["image_size"]).astype(np.float32) / 255.0
        return torch.from_numpy((resized - self.config["mean"]) / self.config["std"])[:, None]

    @torch.inference_mode()
    def logits(self, cells: np.ndarray) -> np.ndarray:
        """Raw outputs of every model, shape (models, N, outputs)."""
        batches = self.to_input(cells).float().split(BATCH_SIZE)
        return np.stack(
            [np.concatenate([model(b).numpy() for b in batches]) for model in self.models]
        )

    def probabilities(self, cells: np.ndarray) -> np.ndarray:
        """Temperature-scaled class probabilities, averaged over the ensemble."""
        temperature = self.calibration["temperature"]
        return averaged_probs(self.config["head"], self.logits(cells), temperature)

    def interpret(self, probs: np.ndarray, alpha: str) -> CellResults:
        """Grades and prediction sets. alpha is a key of `qhat`, such as "0.10"."""
        sets = ordinal_sets(probs, self.calibration["qhat"][alpha])
        return CellResults(probs, probs_to_level(self.config["head"], probs), sets)


def load_bundle(folder: Path) -> Bundle:
    """Read a bundle folder written by export.py."""
    config = yaml.safe_load((folder / "model_config.yaml").read_text(encoding="utf-8"))
    calibration = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    models = []
    for weights in torch.load(folder / "model.pt", map_location="cpu", weights_only=True):
        model = build_model(
            config["backbone"], config["head"], config["dropout"], pretrained=False
        )
        model.load_state_dict(weights)
        models.append(model.eval())
    return Bundle(models, config, calibration)
