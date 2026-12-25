"""Hand-checked metric values."""

import numpy as np
import pytest
import torch

from uncertainpv.losses import reg_loss
from uncertainpv.metrics import grading_metrics, ordinal_mae, qwk
from uncertainpv.models import reg_to_level


def test_perfect_predictions() -> None:
    true = np.array([0, 1, 2, 3])
    result = grading_metrics(true, true, true / 3)
    assert result.pop("mae") == 0
    assert all(value == pytest.approx(1) for value in result.values())


def test_mae_counts_levels() -> None:
    assert ordinal_mae(np.array([3]), np.array([1])) == 2  # SPEC example


def test_qwk_hand_computed() -> None:
    # Observed squared error 0+0+0+1 = 1. Expected: true {0,0,3,3} vs pred
    # {0,0,3,2} gives (0+0+9+4+0+0+9+4+9+9+0+1+9+9+0+1)/4 = 16. QWK = 1 - 1/16.
    assert qwk(np.array([0, 0, 3, 3]), np.array([0, 0, 3, 2])) == pytest.approx(15 / 16)


def test_binary_metrics_use_level_2_as_threshold() -> None:
    true, pred = np.array([0, 1, 2, 3]), np.array([0, 2, 2, 1])
    result = grading_metrics(true, pred, np.array([0.1, 0.6, 0.7, 0.4]))
    assert result["binary_accuracy"] == 0.5
    assert result["binary_auc"] == 0.75  # 3 of 4 (defective, sound) pairs in order


def test_reg_to_level_rounds_and_clips() -> None:
    outputs = np.array([[-0.4], [0.1], [0.33], [0.66], [1.0], [1.7]])
    assert reg_to_level(outputs).tolist() == [0, 0, 1, 2, 3, 3]


def test_reg_loss_targets_are_expert_probabilities() -> None:
    loss = reg_loss(torch.tensor([[0.0], [0.0]]), torch.tensor([0, 3]))
    assert loss.item() == pytest.approx(0.5)
