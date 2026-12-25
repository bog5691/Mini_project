"""Backbones and heads (SPEC Section 6).

Heads:
    reg    1 output, predicts p directly (MSE). Gives no class probabilities.
    ce     4 logits, hard labels.
    ce_ls  4 logits, uniform label smoothing (the control for `soft`).
    soft   4 logits, Gaussian soft labels.
    coral  3 logits for "level > 0", "level > 1", "level > 2".
"""

from __future__ import annotations

import numpy as np
import timm
import torch
from scipy.special import expit, softmax
from torch import nn
from torch.nn import functional as F

from uncertainpv.data import NUM_LEVELS

HEAD_OUTPUTS = {"reg": 1, "ce": 4, "ce_ls": 4, "soft": 4, "coral": 3}


class CoralLayer(nn.Module):
    """One shared weight vector plus a separate bias for each threshold."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.weights = nn.Linear(in_features, 1, bias=False)
        # Start in decreasing order, so P(level > 0) >= P(level > 1) >= P(level > 2).
        self.biases = nn.Parameter(torch.tensor([1.0, 0.0, -1.0]))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.weights(features) + self.biases


def build_model(backbone: str, head: str, dropout: float, pretrained: bool) -> nn.Module:
    """Grayscale timm backbone with dropout before the output layer."""
    if head not in HEAD_OUTPUTS:
        raise ValueError(f"Unknown head {head!r}, expected one of {list(HEAD_OUTPUTS)}")
    model = timm.create_model(
        backbone,
        pretrained=pretrained,
        in_chans=1,
        num_classes=HEAD_OUTPUTS[head],
        drop_rate=dropout,
    )
    if head == "coral":
        in_features = model.get_classifier().in_features
        setattr(model, model.pretrained_cfg["classifier"], CoralLayer(in_features))
    return model


def forward_with_dropout(
    model: nn.Module, images: torch.Tensor, dropout: float, passes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normal outputs (N, K) and MC-Dropout outputs (passes, N, K).

    The only dropout in these models sits directly before the output layer, so the
    backbone runs once and only the last step is repeated. The model must be in eval
    mode, which keeps batch-norm fixed.
    """
    if model.training:
        raise ValueError("Call model.eval() first")
    features = model.forward_head(model.forward_features(images), pre_logits=True)
    output_layer = model.get_classifier()
    stochastic = [
        output_layer(F.dropout(features, p=dropout, training=True)) for _ in range(passes)
    ]
    return output_layer(features), torch.stack(stochastic)


def coral_cumulative_to_probs(cumulative: np.ndarray) -> np.ndarray:
    """P(level > 0), P(level > 1), P(level > 2) to four class probabilities.

    Negative values (thresholds out of order) are clipped to 0, then renormalised.
    """
    g1, g2, g3 = np.moveaxis(cumulative, -1, 0)
    probs = np.stack([1 - g1, g1 - g2, g2 - g3, g3], axis=-1).clip(min=0)
    return probs / probs.sum(axis=-1, keepdims=True)


def coral_clip_rate(logits: np.ndarray) -> float:
    """Share of cells whose thresholds are out of order, so clipping was needed."""
    return float(np.mean(np.any(np.diff(logits, axis=-1) > 0, axis=-1)))


def outputs_to_probs(head: str, outputs: np.ndarray) -> np.ndarray | None:
    """Class probabilities (N, 4), or None for `reg`, which has none."""
    outputs = outputs.astype(np.float64)
    if head == "reg":
        return None
    if head == "coral":
        return coral_cumulative_to_probs(expit(outputs))
    return softmax(outputs, axis=-1)


def outputs_to_level(head: str, outputs: np.ndarray) -> np.ndarray:
    """Predicted level for each cell."""
    if head == "reg":
        return reg_to_level(outputs)
    if head == "coral":
        return (outputs > 0).sum(axis=-1).astype(np.int64)  # sigmoid(z) > 0.5
    return outputs.argmax(axis=-1).astype(np.int64)


def reg_to_level(outputs: np.ndarray) -> np.ndarray:
    """Regression output (predicted p) to level: clip(round(3 * p), 0, 3)."""
    return np.clip(np.rint(3 * outputs[:, 0]), 0, NUM_LEVELS - 1).astype(np.int64)
