"""Training losses, one per head (SPEC Section 6)."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from uncertainpv.data import NUM_LEVELS

SOFT_LABEL_SIGMA = 0.7
LABEL_SMOOTHING = 0.1


def reg_loss(outputs: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """MSE between the single output and the expert probability p = level / 3."""
    target = levels.float() / (NUM_LEVELS - 1)
    return F.mse_loss(outputs[:, 0].float(), target)


def soft_targets(levels: torch.Tensor, sigma: float = SOFT_LABEL_SIGMA) -> torch.Tensor:
    """Gaussian-smoothed distribution over the levels around the true one."""
    grid = torch.arange(NUM_LEVELS, device=levels.device)
    distance = grid[None, :] - levels[:, None]
    weights = torch.exp(-(distance**2) / (2 * sigma**2))
    return weights / weights.sum(dim=1, keepdim=True)


def coral_targets(levels: torch.Tensor) -> torch.Tensor:
    """Level k to three 0/1 answers to "level > 0?", "level > 1?", "level > 2?"."""
    thresholds = torch.arange(NUM_LEVELS - 1, device=levels.device)
    return (levels[:, None] > thresholds[None, :]).float()


def coral_loss(outputs: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropies summed over the thresholds, averaged over the batch."""
    losses = F.binary_cross_entropy_with_logits(
        outputs.float(), coral_targets(levels), reduction="none"
    )
    return losses.sum(dim=1).mean()


def compute_loss(head: str, outputs: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """The training loss that belongs to a head."""
    if head == "reg":
        return reg_loss(outputs, levels)
    if head == "ce":
        return F.cross_entropy(outputs.float(), levels)
    if head == "ce_ls":
        return F.cross_entropy(outputs.float(), levels, label_smoothing=LABEL_SMOOTHING)
    if head == "soft":
        return F.cross_entropy(outputs.float(), soft_targets(levels))
    if head == "coral":
        return coral_loss(outputs, levels)
    raise ValueError(f"Unknown head {head!r}")
