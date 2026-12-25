"""Heads, losses and probability conversion (SPEC Sections 6 and 16)."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from uncertainpv.losses import compute_loss, coral_targets, soft_targets
from uncertainpv.models import (
    HEAD_OUTPUTS,
    build_model,
    coral_clip_rate,
    coral_cumulative_to_probs,
    forward_with_dropout,
    outputs_to_level,
    outputs_to_probs,
)


def test_coral_worked_example() -> None:
    probs = coral_cumulative_to_probs(np.array([[0.9, 0.6, 0.2]]))
    np.testing.assert_allclose(probs, [[0.1, 0.3, 0.4, 0.2]])


def test_coral_probabilities_are_valid_even_out_of_order() -> None:
    logits = np.random.default_rng(0).normal(0, 3, (500, 3))
    probs = outputs_to_probs("coral", logits)
    assert (probs >= 0).all()
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    assert 0 < coral_clip_rate(logits) < 1
    assert coral_clip_rate(np.array([[2.0, 1.0, 0.0]])) == 0


def test_coral_targets_and_prediction() -> None:
    expected = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]
    assert coral_targets(torch.arange(4)).tolist() == expected
    logits = np.array([[-1, -2, -3], [1, -1, -2], [2, 1, -1], [3, 2, 1]])
    assert outputs_to_level("coral", logits).tolist() == [0, 1, 2, 3]


def test_coral_loss_sums_over_thresholds() -> None:
    loss = compute_loss("coral", torch.zeros(2, 3), torch.tensor([0, 2]))
    assert loss.item() == pytest.approx(3 * np.log(2))


def test_soft_target_worked_example() -> None:
    targets = soft_targets(torch.arange(4))
    np.testing.assert_allclose(targets.sum(dim=1), 1, atol=1e-6)
    np.testing.assert_allclose(targets[1], [0.21, 0.58, 0.21, 0.01], atol=0.01)


def test_label_smoothing_is_uniform_with_epsilon_01() -> None:
    logits, levels = torch.randn(5, 4), torch.tensor([0, 1, 2, 3, 1])
    target = 0.9 * F.one_hot(levels, 4) + 0.1 / 4
    expected = -(target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    assert compute_loss("ce_ls", logits, levels).item() == pytest.approx(expected.item())


@pytest.mark.parametrize("head", HEAD_OUTPUTS)
@pytest.mark.parametrize("backbone", ["resnet18", "efficientnet_b0", "mobilenetv3_small_100"])
def test_every_head_works_on_every_backbone(backbone: str, head: str) -> None:
    model = build_model(backbone, head, dropout=0.3, pretrained=False)
    images = torch.randn(4, 1, 64, 64)
    loss = compute_loss(head, model(images), torch.arange(4))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())

    model.eval()
    with torch.inference_mode():
        plain, stochastic = forward_with_dropout(model, images, 0.3, passes=6)
        torch.testing.assert_close(plain, model(images))
        _, no_dropout = forward_with_dropout(model, images, 0.0, passes=2)
    assert plain.shape == (4, HEAD_OUTPUTS[head])
    assert not torch.allclose(stochastic[0], stochastic[1])
    torch.testing.assert_close(no_dropout[0], plain)
